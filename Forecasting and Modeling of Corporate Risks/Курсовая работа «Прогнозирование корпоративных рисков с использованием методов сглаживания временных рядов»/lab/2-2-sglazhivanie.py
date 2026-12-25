"""2.2. Сглаживание, подбор параметров без тестовых данных, диагностика сезонности."""
import hashlib
import json
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf
from lib.common import (CONFIG, PREPARED, monthly, stage_dir, save_csv, write_json,
                        write_text, save_figure, setup_style, markdown_table)
from lib.models import specs, parameter_grid, validation_score, fit_forecast, centered_ma
import matplotlib.pyplot as plt


def smooth():
    setup_style()
    out = stage_dir("2-2")
    frame = monthly()
    y = frame.volatility.to_numpy()
    train = frame[frame["sample"] == "train"]
    y_train = train.volatility.to_numpy()
    n_train = len(train)
    grid_rows, selected = [], []
    for spec in specs(CONFIG["ma_windows"]):
        candidates = []
        for params in parameter_grid(spec, CONFIG["seasonal_period"]):
            score, negatives = validation_score(y_train, spec, params, CONFIG["validation_months"], CONFIG["evaluation_horizons"])
            row = {"model": spec["id"], "name": spec["name"], "params": json.dumps(params, ensure_ascii=False),
                   "validation_RMSE": score, "negative_predictions": negatives, **params}
            grid_rows.append(row)
            candidates.append((score, negatives, params))
        # Не скрываем отрицательные прогнозы; при подборе предпочитаем допустимые варианты.
        admissible = [c for c in candidates if c[1] == 0]
        score, negatives, params = min(admissible or candidates, key=lambda c: c[0])
        selected.append({**spec, "params": params, "validation_RMSE": score,
                         "validation_negative_predictions": negatives,
                         "experimental": spec["id"] == "HW"})
    save_csv(pd.DataFrame(grid_rows), out/"2-2-podbor-parametrov.csv")
    selected_table = pd.DataFrame([{"model": s["id"], "name": s["name"],
                "params": json.dumps(s["params"], ensure_ascii=False), "validation_RMSE": s["validation_RMSE"],
                "experimental": s["experimental"]} for s in selected]).sort_values("validation_RMSE")
    save_csv(selected_table, out/"2-2-vybrannye-parametry.csv")
    candidates = [s for s in selected if s["id"] not in ("HW", "NAIVE") and s["validation_negative_predictions"] == 0]
    recommended = min(candidates, key=lambda s:s["validation_RMSE"])["id"]
    fingerprint = hashlib.sha256((PREPARED/"2-1-mesyachnaya-volatilnost.csv").read_bytes()).hexdigest()
    write_json(out/"2-2-modeli-i-parametry.json", {"config": CONFIG, "data_sha256": fingerprint,
               "selected_on_validation": recommended, "models": selected})

    all_smooth, train_states = [], []
    coeffs = []
    for spec in selected:
        full_fit = fit_forecast(y, spec["kind"], spec["params"])
        fitted = full_fit.states.copy()
        fitted.insert(0,"month",frame.month)
        fitted.insert(1,"model",spec["id"])
        all_smooth.append(fitted)
        train_fit = fit_forecast(y_train, spec["kind"], spec["params"])
        states = train_fit.states.copy()
        states.insert(0,"month",train.month)
        states.insert(1,"model",spec["id"])
        train_states.append(states)
        for sample, result in [("train", train_fit), ("full_descriptive", full_fit)]:
            coeffs.append({"model": spec["id"], "sample": sample, **result.coefficients})
    smooth_table = pd.concat(all_smooth,ignore_index=True)
    save_csv(smooth_table,out/"2-2-sglazhennye-ryady-i-sostoyaniya.csv")
    save_csv(pd.concat(train_states,ignore_index=True),out/"2-2-sostoyaniya-na-obuchenii.csv")
    save_csv(pd.DataFrame(coeffs),out/"2-2-koefficienty-modeley.csv")
    centered = pd.DataFrame({"month":frame.month,"actual":y})
    for m in CONFIG["ma_windows"]:
        centered[f"MA{m}_centered"] = centered_ma(y,m)
    save_csv(centered,out/"2-2-centrirovannye-srednie.csv")

    groups = [("2-2-01-prirost-i-trend","Средний прирост и линейный тренд",["SAP","LINEAR"]),
              ("2-2-02-skolzyashchie-srednie","Скользящие средние · разные окна",["MA3","MA4","MA5","MA7","WMA3"]),
              ("2-2-03-eksponencialnye-modeli","Экспоненциальное сглаживание",["SES","HOLT","HW"])]
    for filename,title,ids in groups:
        fig,ax=plt.subplots(figsize=(12,5.4),layout="constrained")
        ax.plot(frame.month,y,color="#A8B3BF",lw=1.3,alpha=.85,label="Факт")
        for model in ids:
            sub=smooth_table[smooth_table.model==model]
            ax.plot(sub.month,sub.smoothed,lw=1.7,label=model)
        ax.set(title=title,ylabel="Волатильность, % годовых",xlabel="Месяц")
        ax.legend(ncol=3)
        save_figure(fig,out,filename)
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained")
    for ax,m in zip(axes,[3,4]):
        tail=centered.tail(48)
        causal=smooth_table[smooth_table.model==f"MA{m}"].tail(48)
        ax.plot(tail.month,tail.actual,color="#A8B3BF",label="Факт")
        ax.plot(tail.month,tail[f"MA{m}_centered"],label="Центрированное")
        ax.plot(causal.month,causal.smoothed,ls="--",label="По последним наблюдениям")
        ax.set(title=f"Окно {m} · положение среднего во времени",ylabel="Волатильность, % годовых")
        ax.legend(ncol=3)
    axes[-1].set_xlabel("Месяц")
    save_figure(fig,out,"2-2-04-centrirovanie-nechetnoe-i-chetnoe")
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    grid=pd.DataFrame(grid_rows)
    ses=grid[grid.model=="SES"].sort_values("alpha")
    axes[0].plot(ses.alpha,ses.validation_RMSE,marker="o")
    axes[0].set(title="Выбор параметра α",xlabel="α",ylabel="Внутренняя проверка · RMSE, п.п.")
    ma=grid[grid.model.isin(["MA3","MA4","MA5","MA7"])].sort_values("window")
    axes[1].plot(ma.window,ma.validation_RMSE,marker="o",color="#DE7545")
    axes[1].set(title="Выбор длины окна",xlabel="Окно, месяцев",xticks=CONFIG["ma_windows"],ylabel="Внутренняя проверка · RMSE, п.п.")
    save_figure(fig,out,"2-2-05-chuvstvitelnost-parametrov")

    # Диагностика использует исключительно обучающий ряд.
    stl = STL(y_train,period=CONFIG["seasonal_period"],robust=True).fit()
    denom = np.var(stl.resid+stl.seasonal)
    strength = max(0.0,1-np.var(stl.resid)/denom) if denom>0 else 0.0
    correlations = acf(y_train,nlags=24,fft=False)
    diag = {"seasonality_strength_STL": float(strength), "acf_lag1":float(correlations[1]),
            "acf_lag12": float(correlations[12]), "period": CONFIG["seasonal_period"],
            "sample": "train_only", "interpretation":"Описательная диагностика, не доказательство устойчивой сезонности"}
    write_json(out/"2-2-diagnostika-sezonnosti.json",diag)
    save_csv(pd.DataFrame({"month":train.month,"actual":y_train,"trend":stl.trend,
                          "seasonal":stl.seasonal,"residual":stl.resid}),out/"2-2-komponenty-STL.csv")
    save_csv(pd.DataFrame({"lag":range(25),"ACF":correlations}),out/"2-2-avtokorrelyaciya.csv")
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True,layout="constrained")
    for ax,values,title in zip(axes,[stl.trend,stl.seasonal,stl.resid],["Тренд","Сезонная компонента","Остаток"]):
        ax.plot(train.month,values,lw=1.4)
        ax.set(ylabel="п.п.",title=title)
    fig.suptitle("Разложение STL · только обучающая часть",fontsize=17,fontweight="bold")
    axes[-1].set_xlabel("Месяц")
    save_figure(fig,out,"2-2-06-razlozhenie-ryada")
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    boxes=[train.loc[train.month.dt.month==m,"volatility"].to_numpy() for m in range(1,13)]
    axes[0].boxplot(boxes,tick_labels=range(1,13),patch_artist=True,
                    boxprops={"facecolor":"#C5E2E4"},medianprops={"color":"#167D8D"})
    axes[0].set(title="Календарные месяцы · обучение",xlabel="Месяц",ylabel="Волатильность, % годовых")
    axes[1].stem(range(1,25),correlations[1:],basefmt=" ")
    axes[1].axhline(0,color="#8291A1",lw=.8)
    axes[1].set(title="Автокорреляция · обучение",xlabel="Лаг, месяцев",ylabel="ACF",xticks=[1,3,6,12,18,24])
    save_figure(fig,out,"2-2-07-sezonnost-i-avtokorrelyaciya")
    write_text(out/"2-2-vyvody.md",f"""# 2.2 Реализация методов сглаживания

Реализованы САП, MA(3), MA(4), MA(5), MA(7), WMA(3), линейный тренд, простое экспоненциальное сглаживание, Хольт и аддитивная модель Хольта—Уинтерса.
Дополнительно рассчитан наивный прогноз как контрольный ориентир.

WMA(3) назначает окну от старого к новому веса 1, 2, 3. Для MA(4) центрированное среднее использует веса [1,2,2,2,1]/8, привязанные к центральному из пяти месяцев.
Центрированные значения предназначены только для описательного сглаживания. В прогнозе используются последние известные наблюдения; края центрированных рядов оставлены пустыми.
САП строит линию между первым и последним значениями, линейный тренд оценивается методом наименьших квадратов.
Для SES начальный уровень равен первому наблюдению. Для Хольта исходный тренд равен разности первых двух значений.
Хольт—Уинтерс инициализируется по первым двум годам: средний уровень второго года, разность средних годов / 12 и средние сезонные отклонения.
Первые 23 значения сглаженного ряда HW не определены; это начальный участок модели, а не пропуски исходных котировок.

## Подбор параметров

Основная обучающая часть — {n_train} месяцев. Её последние {CONFIG['validation_months']} месяцев служат внутренней проверкой.
В каждой точке используются только предшествующие наблюдения. Критерий — корень из среднего MSE на горизонтах 1, 3 и 6 месяцев с равным весом каждого горизонта.
Проверены α = 0.1…0.9 для SES; α, β ∈ {{0.1,0.3,0.5,0.7,0.9}} для Хольта;
для HW α ∈ {{0.1,0.3,0.5,0.7,0.9}}, β, γ ∈ {{0.1,0.3,0.5}}. Это лучший вариант внутри объявленной сетки, не утверждение о глобальном оптимуме.
При наличии отрицательных прогнозов предпочтение отдаётся допустимым параметрам. Сам исходный результат не обрезается по нулю.

{markdown_table(selected_table)}

Для итогового прикладного прогноза до просмотра тестовых ошибок выбран {recommended} — лучший по внутренней проверке среди основных несезонных методов.
Наивный прогноз остаётся эталоном. HW включён как исследовательский вариант: устойчивая календарная сезонность заранее не установлена.

## Характер ряда

Описательная сила сезонности по робастному STL: {strength:.4f}. ACF(1) = {correlations[1]:.4f}, ACF(12) = {correlations[12]:.4f}.
STL по определению выделяет сезонную компоненту; само её наличие на графике не доказывает сезонность.
Боксплоты календарных месяцев и ACF используются совместно с качеством сезонной модели на проверке.
Полный ряд сглажен для иллюстрации. Это описательный расчёт с уже известными данными, его нельзя выдавать за ретроспективный прогноз.
Оценки прогностической точности рассчитываются отдельно в пункте 2.3.
""")
    print(f"2.2: {len(selected)} методов; {len(grid_rows)} вариантов; выбор на внутренней проверке: {recommended}")


if __name__ == "__main__":
    smooth()
