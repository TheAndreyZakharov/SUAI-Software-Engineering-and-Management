"""2.3. Честный ретроспективный прогноз, ошибки и шесть будущих месяцев."""
import hashlib
import json
import numpy as np
import pandas as pd
from lib.common import (CONFIG, PREPARED, monthly, stage_dir, save_csv, write_json,
                        write_text, save_figure, setup_style, metrics, markdown_table)
from lib.models import fit_forecast
import matplotlib.pyplot as plt


def forecast():
    setup_style()
    out = stage_dir("2-3")
    model_path = stage_dir("2-2")/"2-2-modeli-i-parametry.json"
    if not model_path.exists():
        raise FileNotFoundError("Сначала выполните пункт 2.2 или main.py")
    metadata = json.loads(model_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256((PREPARED/"2-1-mesyachnaya-volatilnost.csv").read_bytes()).hexdigest()
    if metadata["config"] != CONFIG or metadata["data_sha256"] != digest:
        raise ValueError("Данные или настройки изменились. Повторите 2.2 либо весь main.py")
    frame = monthly()
    y = frame.volatility.to_numpy()
    n_train = int((frame["sample"] == "train").sum())
    n_test = len(y)-n_train
    H = CONFIG["forecast_months"]
    future_dates = pd.date_range(frame.month.iloc[-1]+pd.offsets.MonthBegin(1), periods=H, freq="MS")
    fixed_rows, rolling_rows, future_rows, coefficient_rows = [], [], [], []
    for spec in metadata["models"]:
        fit = fit_forecast(y[:n_train],spec["kind"],spec["params"],n_test)
        for j, pred in enumerate(fit.forecast):
            fixed_rows.append({"model":spec["id"],"name":spec["name"],"origin":frame.month.iloc[n_train-1],
                "target":frame.month.iloc[n_train+j],"horizon":j+1,"actual":y[n_train+j],"forecast":pred})
        for origin in range(n_train,len(y)):
            horizons = [h for h in CONFIG["evaluation_horizons"] if origin+h <= len(y)]
            prediction = fit_forecast(y[:origin],spec["kind"],spec["params"],max(horizons)).forecast
            for h in horizons:
                rolling_rows.append({"model":spec["id"],"name":spec["name"],"origin":frame.month.iloc[origin-1],
                    "target":frame.month.iloc[origin+h-1],"horizon":h,"actual":y[origin+h-1],"forecast":prediction[h-1]})
        future_fit = fit_forecast(y,spec["kind"],spec["params"],H)
        coefficient_rows.append({"model":spec["id"],"name":spec["name"],**future_fit.coefficients})
        for h, date in enumerate(future_dates,1):
            future_rows.append({"model":spec["id"],"name":spec["name"],"origin":frame.month.iloc[-1],
                "target":date,"horizon":h,"forecast":future_fit.forecast[h-1],
                "selected_on_validation":spec["id"]==metadata["selected_on_validation"]})
    fixed, rolling, future = map(pd.DataFrame,[fixed_rows,rolling_rows,future_rows])
    for table in (fixed,rolling):
        table["error_actual_minus_forecast"] = table.actual-table.forecast
        table["absolute_error"] = table.error_actual_minus_forecast.abs()
        table["squared_error"] = table.error_actual_minus_forecast**2
        table["absolute_percentage_error"] = np.where(table.actual.abs()>1e-12,100*table.absolute_error/table.actual.abs(),np.nan)
        table["negative_prediction"] = table.forecast < 0
    save_csv(fixed,out/"2-3-test-iz-fiksirovannoy-tochki.csv")
    save_csv(rolling,out/"2-3-test-s-obnovleniem.csv")
    future["negative_prediction"] = future.forecast < 0
    save_csv(future,out/"2-3-prognoz-na-6-mesyacev.csv")
    save_csv(pd.DataFrame(coefficient_rows),out/"2-3-koefficienty-posle-polnogo-obucheniya.csv")
    score_rows=[]
    for (model,h),group in rolling.groupby(["model","horizon"],sort=False):
        score_rows.append({"model":model,"name":group.name.iloc[0],"protocol":"rolling","horizon":int(h),
                          **metrics(group.actual,group.forecast)})
    for model,group in fixed.groupby("model",sort=False):
        for h in sorted(set([3,6,n_test])):
            part=group.head(h)
            score_rows.append({"model":model,"name":group.name.iloc[0],"protocol":"fixed_origin","horizon":h,
                              **metrics(part.actual,part.forecast)})
    scores=pd.DataFrame(score_rows)
    save_csv(scores,out/"2-3-metriki-vseh-prognozov.csv")
    # Отдельные таблицы удобны для переноса в соответствующие подразделы отчёта.
    for spec in metadata["models"]:
        model=spec["id"]
        detail=pd.concat([fixed[fixed.model==model].assign(protocol="fixed_origin"),
                          rolling[rolling.model==model].assign(protocol="rolling"),
                          future[future.model==model].assign(protocol="future")],ignore_index=True)
        save_csv(detail,out/f"2-3-raschety-{model}.csv")
        fig,ax=plt.subplots(figsize=(12,5.3),layout="constrained")
        # Кризисный 2022 год показан целиком в 2.1; здесь оставляем читаемый масштаб теста.
        ax.plot(frame.month.tail(n_test+12),y[-n_test-12:],color="#243444",lw=1.5,label="Факт")
        f=fixed[fixed.model==model]
        r=rolling[(rolling.model==model)&(rolling.horizon==1)]
        new=future[future.model==model]
        ax.plot(f.target,f.forecast,ls=":",lw=1.8,color="#A18855",label="Из одной точки · весь тест")
        ax.plot(r.target,r.forecast,ls="--",lw=1.7,color="#167D8D",label="Обновляемый прогноз · h=1")
        ax.plot([frame.month.iloc[-1],*new.target],[y[-1],*new.forecast],ls="--",marker="o",ms=4,lw=2,color="#DE7545",label="Будущие 6 месяцев")
        ax.axvline(frame.month.iloc[n_train],color="#8291A1",ls="--",lw=1)
        ax.axvspan(future_dates[0],future_dates[-1],color="#DE7545",alpha=.07)
        ax.set(title=f"{model} · {spec['name']}",ylabel="Волатильность, % годовых",xlabel="Месяц")
        ax.legend(ncol=2,loc="best")
        save_figure(fig,out,f"2-3-prognoz-{model}")

    chosen=future[future.selected_on_validation].copy()
    q75,q90=np.quantile(y[:n_train],[.75,.9])
    chosen["change_from_last_pp"]=chosen.forecast-y[-1]
    chosen["training_percentile"]=[100*np.mean(y[:n_train]<=v) for v in chosen.forecast]
    chosen["relative_risk_zone"]=np.select([chosen.forecast<0,chosen.forecast>=q90,chosen.forecast>=q75],
              ["недопустимый отрицательный прогноз","выше 90-го процентиля обучения","между 75-м и 90-м процентилями"],
              default="ниже 75-го процентиля обучения")
    save_csv(chosen,out/"2-3-interpretaciya-vybrannogo-prognoza.csv")
    write_json(out/"2-3-protokol.json", {"selected_on_validation":metadata["selected_on_validation"],
        "train_months":n_train,"test_months":n_test,"future_months":H,"train_q75":float(q75),"train_q90":float(q90),
        "last_observed_volatility":float(y[-1]), "test_start":str(frame.month.iloc[n_train].date()),
        "forecast_start":str(future_dates[0].date()),"forecast_end":str(future_dates[-1].date())})
    chosen_metrics=scores[(scores.model==metadata["selected_on_validation"])&(scores.protocol=="rolling")]
    write_text(out/"2-3-vyvody.md",f"""# 2.3 Прогнозирование корпоративного рыночного риска

Обучение — первые {n_train} месяцев (80%), тест — последние {n_test} месяца (20%).
Параметры зафиксированы по внутренней проверке из пункта 2.2 и не подбираются заново по тестовым ошибкам.

## Два режима ретроспективного прогноза

1. Фиксированная точка: модель обучается один раз на первых {n_train} месяцах и прогнозирует весь тест.
   MA и WMA используют собственные прогнозы внутри будущего окна. Метрики приведены для первых 3, первых 6 и всех {n_test} месяцев.
   Горизонт {n_test} месяцев длиннее прикладных 3–6 месяцев, поэтому его ошибки нельзя напрямую сопоставлять с одношаговыми.
2. Последовательное обновление: после фактического окончания каждого месяца история расширяется.
   Из каждой доступной точки отдельно прогнозируются горизонты 1, 3 и 6 месяцев. Внутри одного многопериодного прогноза будущие факты недоступны.
   На горизонте 1 оцениваются {n_test} точки, на 3 — {n_test-2}, на 6 — {n_test-5}. Для одного горизонта все методы сравниваются на одинаковых датах.
   Ошибки соседних многопериодных прогнозов могут быть зависимы; результаты описательные, статистическая значимость различий не заявляется.

MAE и RMSE выражены в процентных пунктах годовой волатильности; MAPE — в процентах относительной ошибки.
R² на тесте сравнивает прогноз со средним фактического тестового ряда и может быть отрицательным. Это не показатель причинной связи.
Сглаженный полный ряд из 2.2 не используется вместо независимых тестовых прогнозов.
Отрицательные прогнозы математических моделей сохранены и отмечены: для волатильности они не имеют предметного смысла, обрезание скрыло бы недостаток метода.

## Итоговый прогноз

Метод, заранее выбранный на внутренней проверке: **{metadata['selected_on_validation']}**.
После оценки точности его состояния пересчитаны по всем {len(y)} месяцам. Параметры сглаживания сохранены.
Прогнозный период: {future_dates[0]:%m.%Y} — {future_dates[-1]:%m.%Y}.
Последнее наблюдение: {y[-1]:.4f}% годовых. Условные исторические ориентиры обучения: Q75={q75:.4f}%, Q90={q90:.4f}%.

{markdown_table(chosen[['target','forecast','change_from_last_pp','relative_risk_zone']])}

Зоны отражают положение относительно исторического распределения обучения и не являются регуляторными нормативами или вероятностями убытка.
Рост прогноза относительно последнего факта означает ожидаемое увеличение амплитуды изменений цены, но не её направление.
При высоком уровне уместно рассмотреть сценарии более сильных ценовых колебаний и лимиты рыночного риска; решение требует данных о конкретном портфеле.
Точечные прогнозы не дают вероятности кризиса и не являются прогнозами дефолта банка. Интервалы неопределённости данной работой не оценивались.

Метрики выбранного метода при обновлении истории:

{markdown_table(chosen_metrics[['horizon','n','MAE','RMSE','MAPE','R2']])}
""")
    print(f"2.3: {len(rolling)} проверочных прогнозов с обновлением; {len(future)} будущих значений")


if __name__ == "__main__":
    forecast()
