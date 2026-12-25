"""2.1. Проверка CSV, объединение котировок и расчёт месячного показателя риска."""
import hashlib
import re
import numpy as np
import pandas as pd
from lib.common import (CONFIG, RAW, PREPARED, stage_dir, save_csv, write_json,
                        write_text, save_figure, setup_style, markdown_table)
import matplotlib.pyplot as plt


def prepare():
    setup_style()
    out = stage_dir("2-1")
    PREPARED.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("candles*.csv"))
    if not files:
        raise FileNotFoundError(f"Нет исходных файлов в {RAW}")
    frames, manifest = [], []
    numeric = ["open", "close", "high", "low", "value", "volume"]
    for file in files:
        frame = pd.read_csv(file, sep=";", skiprows=2).dropna(how="all")
        required = numeric + ["begin", "end"]
        if not set(required).issubset(frame.columns):
            raise ValueError(f"Неверные столбцы: {file.name}")
        for col in numeric:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        frame["date"] = pd.to_datetime(frame["begin"], errors="raise").dt.normalize()
        frame["source_file"] = file.name
        year = int(re.search(r"20\d{2}", file.name).group())
        if not frame.date.dt.year.eq(year).all():
            raise ValueError(f"Год внутри {file.name} не соответствует имени")
        end = min(f"{year}-12-31", CONFIG["end_date"])
        manifest.append({"file": file.name, "rows": len(frame),
                         "first_date": frame.date.min().strftime("%Y-%m-%d"),
                         "last_date": frame.date.max().strftime("%Y-%m-%d"),
                         "bytes": file.stat().st_size,
                         "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                         "source_url": f"https://iss.moex.com/iss/engines/stock/markets/shares/securities/SBER/candles.csv?interval=24&from={year}-01-01&till={end}"})
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    raw_count = len(data)
    in_range = data.date.between(CONFIG["start_date"], CONFIG["end_date"])
    outside = int((~in_range).sum())
    data = data.loc[in_range].copy()
    # Совпадающие дубли допустимо убрать; конфликтующие значения требуют проверки источника.
    duplicates = data[data.date.duplicated(keep=False)]
    save_csv(duplicates, out / "2-1-dublikaty.csv")
    if len(duplicates) and (duplicates.groupby("date")[numeric].nunique() > 1).any().any():
        raise ValueError("Конфликтующие котировки одной даты: см. 2-1-dublikaty.csv")
    duplicates_removed = int(data.date.duplicated().sum())
    data = data.drop_duplicates("date").reset_index(drop=True)
    missing = int(data[numeric+["date"]].isna().sum().sum())
    valid = (np.isfinite(data[numeric]).all(axis=1) & data[numeric[:4]].gt(0).all(axis=1)
             & data[["value", "volume"]].ge(0).all(axis=1)
             & data["high"].ge(data[["open", "close", "low"]].max(axis=1))
             & data["low"].le(data[["open", "close", "high"]].min(axis=1)))
    save_csv(data.loc[~valid], out / "2-1-nekorrektnye-stroki.csv")
    if missing or not valid.all():
        raise ValueError("Обнаружены пропуски или неверные OHLCV; исправьте источник, см. результаты 2.1")
    data["gap_days"] = data.date.diff().dt.days
    data["weekend"] = data.date.dt.dayofweek >= 5
    data["log_return"] = np.log(data.close / data.close.shift(1))
    # Первая доходность не определена: цены последней сессии декабря 2012 года нет.
    returns = data.log_return.dropna()
    median = returns.median()
    mad = np.median(np.abs(returns-median))
    data["robust_z"] = .67448975*(data.log_return-median)/mad if mad > 0 else 0
    data["anomaly_candidate"] = data.robust_z.abs() > CONFIG["outlier_robust_z"]
    save_csv(data, PREPARED / "2-1-obedinennye-dnevnye-dannye.csv")
    save_csv(data.loc[data.anomaly_candidate], out / "2-1-anomalnye-dohodnosti.csv")
    save_csv(data.loc[data.gap_days > 7, ["date", "gap_days", "close", "log_return"]], out / "2-1-dlinnye-pereryvy.csv")
    save_csv(pd.DataFrame(manifest), out / "2-1-istochniki-i-kontrolnye-summy.csv")

    monthly_rows = []
    for period, group in data.groupby(data.date.dt.to_period("M")):
        r = group.log_return.dropna().to_numpy()
        if len(r) < 2: raise ValueError(f"Недостаточно доходностей в месяце {period}")
        monthly_rows.append({"month": period.to_timestamp(), "n_candles": len(group),
            "n_returns": len(r), "close": group.close.iloc[-1], "turnover_rub": group.value.sum(),
            "weekend_candles": int(group.weekend.sum()), "sum_squared_returns": float(np.sum(r*r)),
            "volatility": 100*np.sqrt(CONFIG["annualization"]*np.mean(r*r)),
            "volatility_std_252": 100*np.sqrt(CONFIG["annualization"])*np.std(r, ddof=1),
            "volatility_calendar_12": 100*np.sqrt(12*np.sum(r*r)),
            "limited_observations": len(r) < 10})
    monthly = pd.DataFrame(monthly_rows)
    expected = pd.date_range(CONFIG["start_date"][:7]+"-01", CONFIG["end_date"][:7]+"-01", freq="MS")
    absent = expected.difference(monthly.month)
    if len(absent): raise ValueError(f"В месячном ряду есть разрывы: {list(absent)}")
    # Чувствительность к выходным: сначала выбираем цены, затем заново считаем доходности.
    weekdays = data.loc[~data.weekend, ["date", "close"]].copy()
    weekdays["r"] = np.log(weekdays.close / weekdays.close.shift(1))
    weekday_vol = weekdays.groupby(weekdays.date.dt.to_period("M"))["r"].apply(
        lambda r: 100*np.sqrt(CONFIG["annualization"]*np.mean(r.dropna().to_numpy()**2)))
    monthly["volatility_weekdays_252"] = monthly.month.dt.to_period("M").map(weekday_vol)
    n_train = int(np.floor(len(monthly)*CONFIG["train_fraction"]))
    if n_train < 2*CONFIG["seasonal_period"]+CONFIG["validation_months"]:
        raise ValueError("Недостаточно месяцев для сезонной модели и внутренней проверки")
    monthly["sample"] = np.where(np.arange(len(monthly)) < n_train, "train", "test")
    monthly["period"] = np.arange(1, len(monthly)+1)
    save_csv(monthly, PREPARED / "2-1-mesyachnaya-volatilnost.csv")
    yearly = data.groupby(data.date.dt.year).agg(n_candles=("date", "size"),
                weekend_candles=("weekend", "sum"), first_date=("date", "min"),
                last_date=("date", "max"), turnover_rub=("value", "sum")).reset_index(names="year")
    save_csv(yearly, out / "2-1-godovaya-svodka.csv")
    descriptive = monthly.groupby("sample")["volatility"].describe().reset_index()
    save_csv(descriptive, out / "2-1-opisatelnaya-statistika.csv")
    audit = {"input_files": len(files), "raw_rows": raw_count, "daily_rows": len(data),
             "valid_returns": int(data.log_return.notna().sum()), "outside_requested_period": outside,
             "duplicates_removed": duplicates_removed, "missing_numeric_or_date": missing,
             "invalid_ohlcv": int((~valid).sum()), "months": len(monthly),
             "train_months": n_train, "test_months": len(monthly)-n_train,
             "first_date": str(data.date.min().date()), "last_date": str(data.date.max().date()),
             "test_start": str(monthly.month.iloc[n_train].date()),
             "flagged_return_outliers_retained": int(data.anomaly_candidate.sum()),
             "weekend_candles": int(data.weekend.sum()), "annualization": CONFIG["annualization"],
             "complete_calendar_months": True, "official_trading_calendar_verified": False}
    write_json(out / "2-1-proverka-dannyh.json", audit)

    fig, axes = plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained")
    axes[0].plot(data.date,data.close,lw=1.2)
    axes[0].set(title="SBER · цена закрытия и оборот торгов",ylabel="Цена, руб. за акцию")
    axes[1].bar(monthly.month,monthly.turnover_rub/1e9,width=23,color="#76AFB3")
    axes[1].set(ylabel="Оборот за месяц, млрд руб.",xlabel="Дата")
    save_figure(fig,out,"2-1-01-cena-i-oborot")
    fig, ax=plt.subplots(figsize=(12,4.8),layout="constrained")
    ax.plot(data.date,data.log_return*100,lw=.65,alpha=.8,label="Доходность")
    unusual=data.loc[data.anomaly_candidate]
    ax.scatter(unusual.date,unusual.log_return*100,s=14,color="#DE7545",label="Кандидаты в аномалии · сохранены",zorder=3)
    ax.set(title="Дневная логарифмическая доходность SBER",ylabel="Доходность, %",xlabel="Дата")
    ax.legend(loc="lower left")
    save_figure(fig,out,"2-1-02-dnevnye-dohodnosti")
    fig,ax=plt.subplots(figsize=(12,5),layout="constrained")
    ax.plot(monthly.month,monthly.volatility,lw=1.7)
    ax.axvspan(monthly.month.iloc[n_train],monthly.month.iloc[-1],alpha=.13,color="#DE7545",label="Тестовая часть · 20% месяцев")
    peak=monthly.loc[monthly.volatility.idxmax()]
    ax.annotate(f"{peak['month']:%m.%Y}: {peak.volatility:.1f}%",xy=(peak['month'],peak.volatility),
                xytext=(-95,-20),textcoords="offset points",fontsize=10)
    ax.set(title="Месячный показатель рыночного риска SBER",ylabel="Волатильность, % годовых · масштаб 252",xlabel="Месяц")
    ax.legend()
    save_figure(fig,out,"2-1-03-mesyachnaya-volatilnost")
    count_matrix=monthly.assign(year=monthly.month.dt.year,mon=monthly.month.dt.month).pivot(index="year",columns="mon",values="n_returns").reindex(columns=range(1,13))
    fig,ax=plt.subplots(figsize=(11,7),layout="constrained")
    im=ax.imshow(count_matrix,cmap="YlGnBu",aspect="auto",vmin=0,vmax=31)
    for i in range(len(count_matrix)):
        for j in range(12):
            v=count_matrix.iloc[i,j]
            ax.text(j,i,"—" if pd.isna(v) else str(int(v)),ha="center",va="center",color="white" if v>23 else "#243444",fontsize=9)
    ax.set(xticks=range(12),xticklabels=range(1,13),yticks=range(len(count_matrix)),yticklabels=count_matrix.index,
           title="Покрытие данных · количество доходностей в месяце",xlabel="Месяц",ylabel="Год")
    ax.grid(False)
    fig.colorbar(im,ax=ax,label="Количество наблюдений",shrink=.7)
    save_figure(fig,out,"2-1-04-polnota-po-mesyacam")
    fig,ax=plt.subplots(figsize=(12,5),layout="constrained")
    tail=monthly[monthly.month>="2024-01-01"]
    for col,label in [("volatility","Все дневные свечи · 252"),("volatility_weekdays_252","Только будние даты · 252"),("volatility_calendar_12","Календарная шкала · 12 месяцев")]:
        ax.plot(tail.month,tail[col],label=label,lw=1.6)
    ax.set(title="Чувствительность к календарю и годовой шкале",ylabel="Волатильность, % годовых",xlabel="Месяц")
    ax.legend()
    save_figure(fig,out,"2-1-05-chuvstvitelnost-k-kalendaryu")
    text=f"""# 2.1 Выбор и подготовка данных

Объект: обыкновенные акции SBER. Источник: предоставленные пользователем CSV из ISS Московской биржи.
В самих свечных CSV нет кода инструмента: принадлежность SBER принята по ссылкам загрузки, а не доказана содержимым файлов.
Файлы сохранены без изменения байтов; URL и SHA-256 находятся в таблице источников.

Объединено {len(files)} файлов, {len(data)} дневных свечей за {audit['first_date']} — {audit['last_date']}.
Получено {audit['valid_returns']} доходностей и {len(monthly)} месяцев (январь 2013 — сентябрь 2026).
Обучение: {n_train} месяцев; тест: {len(monthly)-n_train} месяцев с {audit['test_start']}.
Удалено совпадающих дублей: {duplicates_removed}; пропусков в числовых полях: {missing}.
Все OHLCV удовлетворяют проверкам положительных цен, неотрицательных оборотов и границ свечи.
Проверена непрерывность календарных месяцев. Полнота каждого торгового дня не подтверждена независимым биржевым календарём.

## Показатель

`r_d = ln(C_d / C_(d-1))`.
`Y_m = 100 * sqrt(252 / N_m * sum(r_d**2))`.
C — нескорректированная цена закрытия, r — логарифмическая доходность в долях,
N_m — число наблюдаемых доходностей в месяце. Y — годовая шкала ценовой волатильности, выраженная в процентах.
Это корень из среднего квадрата доходности, а не выборочное стандартное отклонение и не внутридневная реализованная волатильность.
Цена не скорректирована на дивиденды и корпоративные действия: показатель включает изменения цены при таких событиях.
Он не равен волатильности полной доходности акционера и не измеряет кредитный или операционный риск банка.

## Решения при обработке

- Первая доходность не определена, так как нет цены последней сессии декабря 2012 года. В январе 2013 используется на одну доходность меньше, чем свечей.
- Не заполняем календарные промежутки фиктивными ценами и не удаляем месяцы.
- {audit['flagged_return_outliers_retained']} доходностей отмечены робастным z-критерием (модуль больше {CONFIG['outlier_robust_z']}). Это кандидаты для проверки, а не доказанные ошибки. Все сохранены; автоматическое удаление занизило бы риск.
- В марте 2022 года шесть свечей. Между 25 февраля и 24 марта — длительный перерыв; доходность через него многодневная. Оценка месяца ограничена малым числом наблюдений и отсутствием торгов внутри перерыва.
- В исходных файлах {audit['weekend_candles']} свечей с субботней или воскресной датой. Их не считаем ошибками: с марта 2025 на MOEX действуют регулярные торги выходного дня.
- Коэффициент 252 фиксирует единую условную шкалу. При изменении количества сессий это не точная календарная годовая волатильность. В таблице и графике сохранены альтернативы: будние даты (с пересчётом доходностей) и календарная шкала sqrt(12 * sum(r²)). Основные модели используют один заранее выбранный ряд Y_m.
- Фактические кризисные изменения не сглаживаются на этапе подготовки. Все методы получают одинаковые данные.

## Описательная статистика

{markdown_table(descriptive)}

Различия средних и максимумов между обучением и тестом описывают смену наблюдаемого режима, но не доказывают причин событий.
Котировки показывают ценовой риск акции, а не вероятность дефолта Сбербанка.

## Первичные источники

- ISS MOEX: https://www.moex.com/a8531
- О возобновлении торгов 24.03.2022: https://www.moex.com/n45532?nt=101
- О запуске торгов выходного дня 01.03.2025: https://www.moex.com/n77931

Исходный архив не скачивается программой. Все расчёты выполняются локально по сохранённым CSV.
"""
    write_text(out/"2-1-vyvody.md",text)
    print(f"2.1: {len(data)} свечей → {len(monthly)} месяцев; train={n_train}, test={len(monthly)-n_train}")


if __name__ == "__main__":
    prepare()
