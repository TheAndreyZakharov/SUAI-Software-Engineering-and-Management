"""Прозрачные реализации формул из теории. Нумерация массива начинается с нуля."""
from dataclasses import dataclass
import itertools
import numpy as np
import pandas as pd


@dataclass
class Fit:
    fitted: np.ndarray
    forecast: np.ndarray
    states: pd.DataFrame
    coefficients: dict


def weighted_mean(window):
    # Последний элемент окна — самый свежий; ему достаётся максимальный вес.
    w = np.arange(1, len(window) + 1, dtype=float)
    return float(np.dot(window, w) / w.sum())


def centered_ma(y, m):
    y = np.asarray(y, dtype=float)
    if m < 2: raise ValueError("Окно должно быть не меньше двух")
    out = np.full(len(y), np.nan)
    if m % 2:
        kernel = np.ones(m) / m
    else:
        # Двойное центрирование: для m=4 веса [1, 2, 2, 2, 1] / 8.
        kernel = np.r_[0.5, np.ones(m - 1), 0.5] / m
    q = len(kernel) // 2
    if len(y) >= len(kernel):
        out[q:len(y)-q] = np.convolve(y, kernel, mode="valid")
    return out


def fit_forecast(y, kind, params=None, horizon=1):
    y = np.asarray(y, dtype=float)
    params = params or {}
    n = len(y)
    if n < 2 or not np.isfinite(y).all() or horizon < 1:
        raise ValueError("Нужны минимум два конечных наблюдения и положительный горизонт")
    fitted = np.full(n, np.nan)
    states = pd.DataFrame({"t": np.arange(1, n + 1), "actual": y})
    coefficients = {}
    if kind == "sap":
        delta = (y[-1] - y[0]) / (n - 1)
        fitted = y[0] + np.arange(n) * delta
        forecast = y[-1] + np.arange(1, horizon + 1) * delta
        states["increment"] = np.r_[np.nan, np.diff(y)]
        coefficients = {"mean_increment": float(delta)}
    elif kind == "linear":
        t = np.arange(1, n + 1, dtype=float)
        b = np.dot(t-t.mean(), y-y.mean()) / np.sum((t-t.mean())**2)
        a = y.mean() - b * t.mean()
        fitted = a + b*t
        forecast = a + b*np.arange(n+1, n+horizon+1)
        coefficients = {"a": float(a), "b": float(b)}
    elif kind in ("ma", "wma"):
        m = int(params["window"])
        if n < m: raise ValueError("Недостаточно наблюдений для окна")
        average = np.mean if kind == "ma" else weighted_mean
        for i in range(m-1, n): fitted[i] = average(y[i-m+1:i+1])
        history = list(y)
        forecast = []
        for _ in range(horizon):
            value = float(average(history[-m:]))
            forecast.append(value)
            history.append(value)  # Будущие факты не подставляются в рекурсию.
    elif kind == "naive":
        fitted = y.copy()
        forecast = np.repeat(y[-1], horizon)
    elif kind in ("ses", "holt", "hw"):
        alpha = params["alpha"]
        beta = params.get("beta", 0.0)
        gamma = params.get("gamma", 0.0)
        if any(not 0 <= p <= 1 for p in (alpha, beta, gamma)):
            raise ValueError("Параметры сглаживания должны принадлежать [0, 1]")
        level = np.full(n, np.nan)
        trend = np.zeros(n)
        seasonal = np.full(n, np.nan)
        one_step = np.full(n, np.nan)
        if kind == "hw":
            m = int(params.get("period", 12))
            if n < 2*m: raise ValueError("Хольту—Уинтерсу нужны минимум два сезона")
            # Первые два сезона инициализируют состояния, без будущих тестовых данных.
            first, second = y[:m].mean(), y[m:2*m].mean()
            seasonal[:m] = y[:m]-first
            seasonal[m:2*m] = y[m:2*m]-second
            seasonal[m:2*m] = (seasonal[:m] + seasonal[m:2*m]) / 2
            level[2*m-1] = second
            trend[2*m-1] = (second-first)/m
            start = 2*m
        else:
            level[0] = y[0]
            trend[0] = y[1]-y[0] if kind == "holt" else 0.0
            start = 1
        for i in range(start, n):
            old_season = seasonal[i-m] if kind == "hw" else 0.0
            one_step[i] = level[i-1] + trend[i-1] + old_season
            level[i] = alpha*(y[i]-old_season) + (1-alpha)*(level[i-1]+trend[i-1])
            if kind != "ses":
                trend[i] = beta*(level[i]-level[i-1]) + (1-beta)*trend[i-1]
            if kind == "hw":
                seasonal[i] = gamma*(y[i]-level[i])+(1-gamma)*old_season
        fitted = level + (np.nan_to_num(seasonal) if kind == "hw" else 0)
        forecast = level[-1] + np.arange(1, horizon+1)*trend[-1]
        if kind == "hw":
            forecast += seasonal[n-m + (np.arange(horizon) % m)]
        states["level"] = level
        states["trend"] = trend
        states["seasonal"] = seasonal
        states["one_step_prediction"] = one_step
        coefficients = {"last_level": float(level[-1]), "last_trend": float(trend[-1])}
    else:
        raise ValueError(f"Неизвестная модель: {kind}")
    states["smoothed"] = fitted
    return Fit(fitted, np.asarray(forecast, float), states, coefficients)


def specs(windows=(3, 4, 5, 7)):
    output = [{"id": "SAP", "name": "Средний абсолютный прирост", "kind": "sap"}]
    output += [{"id": f"MA{m}", "name": f"Скользящее среднее MA({m})", "kind": "ma", "window": m} for m in windows]
    output += [
        {"id": "WMA3", "name": "Взвешенное среднее WMA(3)", "kind": "wma", "window": 3},
        {"id": "LINEAR", "name": "Линейный тренд", "kind": "linear"},
        {"id": "SES", "name": "Экспоненциальное сглаживание", "kind": "ses"},
        {"id": "HOLT", "name": "Модель Хольта", "kind": "holt"},
        {"id": "HW", "name": "Хольт—Уинтерс (аддитивная)", "kind": "hw"},
        {"id": "NAIVE", "name": "Наивный прогноз (эталон)", "kind": "naive"},
    ]
    return output


def parameter_grid(spec, period=12):
    if spec["kind"] in ("ma", "wma"): return [{"window": spec["window"]}]
    if spec["kind"] == "ses": return [{"alpha": round(a/10, 1)} for a in range(1, 10)]
    if spec["kind"] == "holt":
        return [dict(alpha=a, beta=b) for a,b in itertools.product([.1,.3,.5,.7,.9], repeat=2)]
    if spec["kind"] == "hw":
        return [dict(alpha=a,beta=b,gamma=g,period=period)
                for a,b,g in itertools.product([.1,.3,.5,.7,.9], [.1,.3,.5], [.1,.3,.5])]
    return [{}]


def validation_score(y, spec, params, validation_months, horizons):
    """Расширяющееся окно; отложенные месяцы лежат внутри обучающей части."""
    start = len(y)-validation_months
    by_horizon = {h: [] for h in horizons}
    negative = 0
    for origin in range(start, len(y)):
        available = [h for h in horizons if origin+h <= len(y)]
        if not available: continue
        prediction = fit_forecast(y[:origin], spec["kind"], params, max(available)).forecast
        for h in available:
            by_horizon[h].append((y[origin+h-1]-prediction[h-1])**2)
            negative += int(prediction[h-1] < 0)
    # Каждый горизонт получает одинаковый вес независимо от числа доступных точек.
    score = float(np.sqrt(np.mean([np.mean(v) for v in by_horizon.values()])))
    return score, negative
