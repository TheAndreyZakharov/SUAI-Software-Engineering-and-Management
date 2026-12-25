"""2.4. Сравнение точности, содержательные выводы и удобная галерея результатов."""
import json
import html
from pathlib import Path
import numpy as np
import pandas as pd
from lib.common import (CONFIG, ROOT, RESULTS, monthly, stage_dir, save_csv, write_json,
                        write_text, save_figure, setup_style, markdown_table, metrics)
from lib.models import fit_forecast
import matplotlib.pyplot as plt


def compare():
    setup_style()
    out=stage_dir("2-4")
    p3=stage_dir("2-3")
    scores=pd.read_csv(p3/"2-3-metriki-vseh-prognozov.csv")
    rolling=pd.read_csv(p3/"2-3-test-s-obnovleniem.csv",parse_dates=["target","origin"])
    future=pd.read_csv(p3/"2-3-prognoz-na-6-mesyacev.csv",parse_dates=["target","origin"])
    metadata=json.loads((stage_dir("2-2")/"2-2-modeli-i-parametry.json").read_text(encoding="utf-8"))
    season=json.loads((stage_dir("2-2")/"2-2-diagnostika-sezonnosti.json").read_text(encoding="utf-8"))
    frame=monthly()
    ntrain=int((frame["sample"]=="train").sum())
    rolling_scores=scores[scores.protocol=="rolling"].copy()
    baseline=rolling_scores[rolling_scores.model=="NAIVE"].set_index("horizon").RMSE
    rolling_scores["RMSE_improvement_vs_naive_pct"]=[100*(1-r.RMSE/baseline.loc[r.horizon]) for r in rolling_scores.itertuples()]
    params={s["id"]:json.dumps(s["params"],ensure_ascii=False) for s in metadata["models"]}
    rolling_scores["parameters"]=rolling_scores.model.map(params)
    rolling_scores=rolling_scores.sort_values(["horizon","RMSE"])
    save_csv(rolling_scores,out/"2-4-svodnaya-tablica-tochnosti.csv")
    fixed=scores[scores.protocol=="fixed_origin"].sort_values(["horizon","RMSE"])
    save_csv(fixed,out/"2-4-tochnost-iz-odnoy-tochki.csv")
    one=rolling_scores[rolling_scores.horizon==1]
    winners=[]
    for h,group in rolling_scores.groupby("horizon"):
        best=group.sort_values("RMSE").iloc[0]
        winners.append({"horizon":int(h),"model":best.model,"RMSE":float(best.RMSE),"MAE":float(best.MAE)})
    save_csv(pd.DataFrame(winners),out/"2-4-luchshie-modeli-po-gorizontam.csv")
    # Выбор после просмотра теста явно маркируется; это рекомендация, а не новая независимая проверка.
    long_scores=rolling_scores[rolling_scores.horizon.isin([3,6])].groupby("model").RMSE.apply(lambda r:np.sqrt(np.mean(r*r)))
    long_model=long_scores.idxmin()
    short_model=one.iloc[0].model
    recommendation=future[future.model.isin([short_model,long_model])].copy()
    recommendation["selection_basis"]="Сравнение на тесте; после выбора нужна новая независимая проверка"
    recommendation["use_case"]=np.where(recommendation.model==long_model,"Основной горизонт 3–6 месяцев","Обновление на 1 месяц")
    save_csv(recommendation,out/"2-4-prognozy-rekomendovannyh-modeley.csv")
    write_json(out/"2-4-itogi.json",{"selected_before_test":metadata["selected_on_validation"],
                "best_one_month":short_model,"recommended_3_to_6_months":long_model,"winners":winners})

    fig,axes=plt.subplots(1,2,figsize=(12,6),layout="constrained")
    for ax,col in zip(axes,["MAE","RMSE"]):
        order=one.sort_values(col,ascending=False)
        colors=["#DE7545" if m=="NAIVE" else "#167D8D" for m in order.model]
        ax.barh(order.model,order[col],color=colors)
        for j,v in enumerate(order[col]): ax.text(v+.12,j,f"{v:.2f}",va="center",fontsize=9)
        ax.set(title=f"{col} · прогноз на один месяц",xlabel="Ошибка, п.п. годовой волатильности",xlim=(0,order[col].max()*1.17))
    save_figure(fig,out,"2-4-01-sravnenie-oshibok")
    fig,ax=plt.subplots(figsize=(12,5.5),layout="constrained")
    for model,group in rolling_scores.groupby("model",sort=False):
        group=group.sort_values("horizon")
        ax.plot(group.horizon,group.RMSE,marker="o",label=model,lw=2 if model in [short_model,long_model] else 1.1,alpha=.95)
    ax.set(title="Как меняется ошибка с горизонтом прогноза",xlabel="Горизонт, месяцев",ylabel="RMSE, п.п.",xticks=CONFIG["evaluation_horizons"])
    ax.legend(ncol=3,bbox_to_anchor=(1.01,1),loc="upper left")
    save_figure(fig,out,"2-4-02-oshibka-i-gorizont")
    fig,ax=plt.subplots(figsize=(12,5.5),layout="constrained")
    models=list(dict.fromkeys([short_model,long_model,"NAIVE",metadata["selected_on_validation"]]))
    actual=frame[frame["sample"]=="test"]
    ax.plot(actual.month,actual.volatility,color="#243444",lw=2,label="Факт")
    for model in models:
        sub=rolling[(rolling.model==model)&(rolling.horizon==1)]
        ax.plot(sub.target,sub.forecast,ls="--",lw=1.4,label=model)
    ax.set(title="Прогнозы на тестовых месяцах · горизонт 1 месяц",xlabel="Месяц",ylabel="Волатильность, % годовых")
    ax.legend(ncol=3)
    save_figure(fig,out,"2-4-03-fakt-i-prognozy-na-teste")
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,model in zip(axes,[short_model,long_model]):
        sub=rolling[(rolling.model==model)&(rolling.horizon==1)]
        ax.bar(sub.target,sub.error_actual_minus_forecast,width=20,color=np.where(sub.error_actual_minus_forecast>=0,"#DE7545","#167D8D"))
        ax.axhline(0,color="#243444",lw=.8)
        ax.set(title=f"{model} · ошибки на один месяц",ylabel="Факт − прогноз, п.п.",xlabel="Месяц")
        ax.tick_params(axis="x",rotation=30)
    save_figure(fig,out,"2-4-04-oshibki-po-vremeni")
    fig,ax=plt.subplots(figsize=(12,5.5),layout="constrained")
    recent=frame.tail(18)
    ax.plot(recent.month,recent.volatility,color="#243444",lw=2,label="Факт")
    for model in models:
        sub=future[future.model==model]
        ax.plot([frame.month.iloc[-1],*sub.target],[frame.volatility.iloc[-1],*sub.forecast],ls="--",marker="o",lw=1.7,label=model)
    ax.axvspan(future.target.min(),future.target.max(),alpha=.08,color="#DE7545")
    ax.set(title=f"Прогноз на {future.target.min():%m.%Y} — {future.target.max():%m.%Y}",xlabel="Месяц",ylabel="Волатильность, % годовых")
    ax.legend(ncol=3)
    save_figure(fig,out,"2-4-05-itogovye-prognozy")

    # Проверяем влияние определения показателя, сохраняя ранее выбранные параметры.
    sensitivity=[]
    model_specs={s["id"]:s for s in metadata["models"]}
    for target in ["volatility","volatility_weekdays_252","volatility_calendar_12"]:
        target_y=frame[target].to_numpy()
        for model in list(dict.fromkeys([short_model,long_model,"NAIVE"])):
            spec=model_specs[model]
            for h in CONFIG["evaluation_horizons"]:
                actual_values,predictions=[],[]
                for origin in range(ntrain,len(frame)-h+1):
                    predictions.append(fit_forecast(target_y[:origin],spec["kind"],spec["params"],h).forecast[-1])
                    actual_values.append(target_y[origin+h-1])
                sensitivity.append({"target_definition":target,"model":model,"horizon":h,**metrics(actual_values,predictions)})
    sensitivity=pd.DataFrame(sensitivity)
    base=sensitivity[sensitivity.model=="NAIVE"].set_index(["target_definition","horizon"]).RMSE
    sensitivity["RMSE_improvement_vs_naive_pct"]=[100*(1-r.RMSE/base.loc[(r.target_definition,r.horizon)]) for r in sensitivity.itertuples()]
    save_csv(sensitivity,out/"2-4-chuvstvitelnost-k-opredeleniyu-pokazatelya.csv")
    fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
    long=sensitivity[sensitivity.model==long_model]
    labels={"volatility":"Все свечи · 252","volatility_weekdays_252":"Будние даты · 252","volatility_calendar_12":"Календарная шкала · 12"}
    for target,group in long.groupby("target_definition"):
        ax.plot(group.horizon,group.RMSE_improvement_vs_naive_pct,marker="o",label=labels[target])
    ax.axhline(0,color="#8291A1",lw=1)
    ax.set(title=f"{long_model} · устойчивость к определению волатильности",xlabel="Горизонт, месяцев",ylabel="Снижение RMSE относительно наивного прогноза, %",xticks=[1,3,6])
    ax.legend()
    save_figure(fig,out,"2-4-06-ustoychivost-kalendarnoy-shkaly")

    best,worst=one.iloc[0],one.iloc[-1]
    best_mae=one.sort_values("MAE").iloc[0]
    characteristics=pd.DataFrame([
        ["SAP","Постоянный средний прирост","Нет","Сильная зависимость от крайних уровней"],
        ["MA / WMA","Явного тренда нет; локальная адаптация","Нет","Запаздывание; чувствительность к ширине окна"],
        ["LINEAR","Глобальный линейный","Нет","Кризисные уровни и смена режима меняют наклон и уровень"],
        ["SES","Нет; меняющийся уровень","Нет","Реакция зависит от α; многопериодный прогноз плоский"],
        ["HOLT","Локальный линейный","Нет","Продолжение случайного тренда может давать отрицательные уровни"],
        ["HW","Локальный линейный","Аддитивная, 12 месяцев","Требует устойчивой сезонности; здесь экспериментальный"],
        ["NAIVE","Нет","Нет","Повторяет последний уровень без сглаживания"]],columns=["model","trend","seasonality","limitations"])
    save_csv(characteristics,out/"2-4-svoystva-metodov.csv")
    grid=pd.read_csv(stage_dir("2-2")/"2-2-podbor-parametrov.csv")
    ma_scores=one[one.model.str.match(r"MA\d")][["model","MAE","RMSE","MAPE"]]
    picked=metadata["selected_on_validation"]
    future_recommended=future[future.model==long_model][["target","forecast"]]
    future_recommended=future_recommended.assign(change_from_last_pp=future_recommended.forecast-frame.volatility.iloc[-1])
    negative_fixed=int(fixed[fixed.horizon==len(actual)].negative_predictions.sum())
    long_best=rolling_scores[(rolling_scores.model==long_model)&(rolling_scores.horizon.isin([3,6]))]
    linear_bias=float(one[one.model=="LINEAR"].bias_pred_minus_actual.iloc[0])
    text=f"""# 2.4 Сравнение методов и анализ результатов

Все методы проверены на одном показателе и одинаковых датах. Основная сравнительная таблица относится к ежемесячному обновлению истории.
Полная таблица содержит горизонты 1, 3 и 6 месяцев, а отдельная таблица — прогноз из фиксированной точки на первые 3, первые 6 и весь тестовый отрезок.

## 1. Какой метод дал наименьшую ошибку и почему

На горизонте одного месяца минимальный RMSE получил **{best.model}**: {best.RMSE:.4f} п.п., MAE={best.MAE:.4f} п.п., MAPE={best.MAPE:.2f}%.
Минимальный MAE у {best_mae.model}: {best_mae.MAE:.4f} п.п. Поэтому «лучший метод» зависит и от выбранной метрики.
Снижение RMSE у {best.model} относительно наивного прогноза: {best.RMSE_improvement_vs_naive_pct:.2f}%.
Близкие ошибки MA(3), MA(4) и MA(5) не дают оснований утверждать статистически значимое превосходство одного окна.
Вероятное объяснение качества короткого среднего: оно реагирует на текущий уровень риска и одновременно уменьшает влияние отдельного шумного месяца. Это интерпретация результатов, а не доказанная причинность.

{markdown_table(pd.DataFrame(winners))}

Для целевого горизонта 3–6 месяцев предпочтителен **{long_model}** по среднему MSE двух горизонтов на тесте.
Плавное обновление уровня уменьшает влияние кратковременных скачков, а плоский прогноз не продолжает случайный локальный тренд.

## 2. Какой метод дал наибольшую ошибку

На горизонте одного месяца наибольший RMSE у {worst.model}: {worst.RMSE:.4f} п.п.
Сила годовой сезонности по STL на обучении равна {season['seasonality_strength_STL']:.4f}, ACF(12)={season['acf_lag12']:.4f}.
Эти результаты не поддерживают предположение о сильной устойчивой годовой сезонности. Сезонная модель добавляет компоненты, которые могут отражать нерегулярные скачки.
Глобальный линейный тренд в тестовом периоде в среднем завышает прогноз на {linear_bias:.4f} п.п. История обучения включает высокие кризисные уровни, которые не повторяются с той же интенсивностью на тесте.
При прогнозировании всего теста из одной точки суммарно получено {negative_fixed} отрицательных значений у моделей, указанных в таблице fixed_origin. Они оставлены в расчёте ошибок и отмечены как предметно недопустимые.

## 3. Какие методы учитывают тренд и сезонность

{markdown_table(characteristics)}

САП и линейный тренд задают постоянное направление изменения; Хольт обновляет локальный тренд. MA, WMA и SES адаптируют уровень без отдельной трендовой компоненты.
Сезонность явно учитывает только HW. Использование окна 12 само по себе не равнозначно построению сезонной модели.

## 4. Влияние параметров и характера данных

{markdown_table(ma_scores)}

Большое окно усиливает сглаживание и замедляет реакцию. Малое окно быстрее реагирует, но сильнее передаёт случайные скачки в прогноз.
На внутренней проверке для SES выбран α={model_specs['SES']['params']['alpha']}. Все значения α от 0.1 до 0.9 сохранены с ошибками в пункте 2.2.
Параметры выбраны на последних 24 месяцах обучения, куда входит кризисный 2022 год. Поэтому ошибка внутренней проверки выше ошибок спокойной части теста, а её рейтинг не обязан повторяться на тесте.
До просмотра теста был выбран {picked}; после проверки он уступил локальным методам. Этот результат показывает ограниченность переноса модели между рыночными режимами.
Метрики на разных горизонтах рассчитаны на разном числе конечных точек, которое явно указано в таблицах. На каждом отдельном горизонте даты для всех методов одинаковы.

Влияние календаря проверено дополнительно на будних датах с пересчётом доходностей и на годовой календарной шкале sqrt(12 * sum(r²)).
Параметры в этой проверке фиксированы, а модели получают альтернативные определения целевого ряда. Сравнивать абсолютные RMSE между разными шкалами напрямую нельзя; в графике показано улучшение относительно наивной модели внутри каждой шкалы.
Неудалённые кризисные наблюдения, дивидендные ценовые разрывы и изменение числа торговых сессий ограничивают интерпретацию показателя как точной календарной годовой волатильности.

## 5. Рекомендация

Для регулярного обновления на один месяц целесообразно рассматривать {short_model}, а для задачи прогноза на 3–6 месяцев — {long_model}.
Это выбор по результатам сравнения на тесте: показатели того же теста нельзя считать новой независимой оценкой уже выбранной модели.
Для дальнейшего практического применения потребовалась бы проверка на новых месяцах. В рамках курсовой фиксируются результаты сравнения и их ограничения.
Низкий или отрицательный тестовый R² у ряда методов и относительные ошибки MAPE показывают, что прогноз остаётся неточным. Увеличение объёма исходных дневных данных само по себе эту проблему не устраняет.

Показатели {long_model} на целевых горизонтах:

{markdown_table(long_best[['horizon','n','MAE','RMSE','MAPE','R2','RMSE_improvement_vs_naive_pct']])}

После пересчёта состояний по всем месяцам прогноз {long_model}:

{markdown_table(future_recommended)}

Значения выражены в процентах годовой волатильности при условной шкале 252; изменения — в процентных пунктах.
Прогноз относится к амплитуде изменения цены акции, не задаёт направления движения цены и не измеряет вероятность банкротства Сбербанка.
Математические методы сглаживания не моделируют внезапные внешние события, поэтому результаты следует использовать как базовый сценарий с последующим пересмотром по новым данным.
"""
    write_text(out/"2-4-vyvody-i-otvety-na-voprosy.md",text)
    checklist=pd.DataFrame([
        ["2.1","Официальные исходные CSV, единый массив, даты и контрольные суммы","2-1-istochniki-i-kontrolnye-summy.csv"],
        ["2.1","Пропуски, дубли, OHLCV, аномалии, торговые перерывы","2-1-proverka-dannyh.json"],
        ["2.1","Исходный ряд, месячный показатель и описательная статистика","2-1-vyvody.md"],
        ["2.2","САП, простое/взвешенное MA, чётное и нечётное центрирование","2-2-sglazhennye-ryady-i-sostoyaniya.csv"],
        ["2.2","Линейный тренд, SES, Хольт, Хольт—Уинтерс","2-2-koefficienty-modeley.csv"],
        ["2.2","Подбор параметров на обучении, сезонность и чувствительность","2-2-podbor-parametrov.csv"],
        ["2.3","Разделение 80/20, ретроспективные прогнозы каждого метода","2-3-test-iz-fiksirovannoy-tochki.csv"],
        ["2.3","Обновление по времени, горизонты 1/3/6, MAE/RMSE/MAPE/R²","2-3-metriki-vseh-prognozov.csv"],
        ["2.3","Прогноз будущих 6 месяцев, графики каждого метода","2-3-prognoz-na-6-mesyacev.csv"],
        ["2.4","Сводная таблица, пять вопросов и рекомендации","2-4-vyvody-i-otvety-na-voprosy.md"],
    ],columns=["section","requirement","evidence"])
    save_csv(checklist,out/"2-4-sootvetstvie-zadaniyu.csv")
    make_gallery(one,winners,frame,long_model)
    print(f"2.4: рекомендация на 1 месяц {short_model}, на 3–6 месяцев {long_model}")


def make_gallery(one,winners,frame,long_model):
    sections=[]
    for directory in sorted(RESULTS.glob("2-*")):
        charts=[]
        for path in sorted(directory.glob("*.png")):
            relative=path.relative_to(RESULTS).as_posix()
            title=path.stem.replace("-"," ")
            charts.append(f'<figure><a href="{relative}"><img loading="lazy" src="{relative}" alt="{html.escape(title)}"></a><figcaption>{html.escape(path.stem)} · <a href="{relative[:-4]}.svg">SVG</a></figcaption></figure>')
        links=[]
        for path in sorted(directory.glob("*")):
            if path.suffix in (".csv",".json",".md"):
                rel=path.relative_to(RESULTS).as_posix()
                links.append(f'<li><a href="{rel}">{html.escape(path.name)}</a></li>')
        notes=[]
        for path in directory.glob("*vyvody*.md"):
            notes.append(f'<details><summary>Расчётные выводы и пояснения</summary><pre>{html.escape(path.read_text(encoding="utf-8"))}</pre></details>')
        sections.append(f'<section><h2>{html.escape(directory.name)}</h2>{"".join(notes)}<details><summary>Таблицы и файлы раздела</summary><ul>{"".join(links)}</ul></details><div class="gallery">{"".join(charts)}</div></section>')
    table=one[["model","MAE","RMSE","MAPE"]].to_html(index=False,float_format=lambda v:f"{v:.3f}",border=0)
    result="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SBER · практическая часть курсовой работы</title><style>
body{font:16px/1.55 system-ui,sans-serif;color:#243444;background:#f4f7fa;margin:0}main{max-width:1180px;margin:auto;padding:40px 24px}h1{font-size:34px;line-height:1.2}h2{margin-top:40px}a{color:#126c79}section,header{background:white;padding:26px;border-radius:14px;margin-bottom:24px}.cards{display:flex;gap:18px;flex-wrap:wrap}.card{background:#e9f3f3;padding:15px 22px;border-radius:10px}.card strong{font-size:25px;display:block}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px 12px;border-bottom:1px solid #e5eaf0;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#e9f3f3}.gallery{display:grid;grid-template-columns:1fr;gap:15px}figure{margin:10px 0}img{width:100%;height:auto;border:1px solid #edf0f3;border-radius:8px}figcaption{font-size:12px;color:#627382}summary{cursor:pointer;padding:12px 0;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f7f9fb;padding:20px;font:14px/1.65 system-ui,sans-serif}footer{font-size:13px;color:#627382}
</style><main><header><p>SBER · МОСКОВСКАЯ БИРЖА · PYTHON</p><h1>Прогнозирование рыночного риска акций Сбербанка</h1>
<p>Месячная волатильность по дневным ценам закрытия. Январь 2013 — сентябрь 2026.</p>
<div class="cards"><div class="card"><strong>165</strong>месяцев</div><div class="card"><strong>132 / 33</strong>обучение / тест</div><div class="card"><strong>11</strong>методов и вариантов</div></div>
<p>MAE и RMSE — процентные пункты волатильности. MAPE — относительная ошибка в процентах. Ниже сравнение одношаговых прогнозов; результаты горизонтов 3 и 6 месяцев находятся в разделе 2.4.</p>"""
    n_train=int((frame['sample']=='train').sum())
    result=result.replace("<strong>165</strong>",f"<strong>{len(frame)}</strong>")
    result=result.replace("<strong>132 / 33</strong>",f"<strong>{n_train} / {len(frame)-n_train}</strong>")
    result=result.replace("<strong>11</strong>",f"<strong>{len(one)}</strong>")
    result=result.replace("Январь 2013 — сентябрь 2026.",f"{frame.month.min():%m.%Y} — {frame.month.max():%m.%Y}.")
    result+=table+f"<p>Кандидат для горизонта 3–6 месяцев по результатам тестового сравнения: <strong>{long_model}</strong>. Тестовая точность после выбора модели не является новой независимой проверкой.</p></header>"
    result+=''.join(sections)+"<footer>Все значения рассчитаны по локальным файлам. Графики, таблицы и выводы обновляются запуском main.py. Источник: ISS Московской биржи. Исходный Word-документ не изменяется.</footer></main></html>"
    write_text(RESULTS/"index.html",result)


if __name__ == "__main__":
    compare()
