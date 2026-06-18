import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.signal import savgol_filter
from dataclasses import dataclass
from typing import List, Tuple, Optional, Callable, Dict


@dataclass
class GrowthParams:
    initial_od: float
    asymptote_od: float
    max_growth_rate: float
    lag_time: float


@dataclass
class FittingOutput:
    model_name: str
    params: GrowthParams
    r_squared: float
    raw_parameters: dict
    fitted_od: np.ndarray
    prediction: List[dict]
    preprocessing: dict


def _logistic_model(t: np.ndarray, a0: float, a: float, mu: float, lam: float) -> np.ndarray:
    return a0 + a / (1.0 + np.exp((4.0 * mu / a) * (lam - t) + 2.0))


def _gompertz_model(t: np.ndarray, a0: float, a: float, mu: float, lam: float) -> np.ndarray:
    return a0 + a * np.exp(-np.exp((mu * np.e / a) * (lam - t) + 1.0))


def _savgol_smooth(od: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
    n = len(od)
    if n < window_length:
        return od

    window = min(window_length, n)
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return od

    order = min(polyorder, window - 1)
    return savgol_filter(od, window, order)


def _estimate_initial_params_robust(time: np.ndarray, od: np.ndarray) -> Tuple[float, float, float, float]:
    n = len(od)
    if n < 5:
        return _estimate_initial_params_simple(time, od)

    a0 = float(np.percentile(od[: max(3, n // 5)], 25))

    late_segment = od[int(n * 0.5):]
    a_late = np.percentile(late_segment, 85)
    a = max(1e-3, a_late - a0)

    od_sorted_idx = np.argsort(od)
    od_sorted = od[od_sorted_idx]
    time_sorted = time[od_sorted_idx]

    mid_idx = len(od_sorted) // 2
    inflection_time = float(time_sorted[mid_idx])

    dt = np.diff(time)
    dod = np.diff(od)
    rates = dod / np.where(dt > 0, dt, 1e-6)
    mu = float(np.percentile(np.abs(rates), 75))
    if mu < 0.005:
        mu = 0.01

    lam = max(0.0, inflection_time - 0.8 * a / (2.0 * mu))

    return a0, a, mu, lam


def _estimate_initial_params_simple(time: np.ndarray, od: np.ndarray) -> Tuple[float, float, float, float]:
    a0 = float(np.min(od))
    a = float(np.max(od)) - a0

    if a < 1e-6:
        a = 0.1

    diffs = np.diff(od)
    dt = np.diff(time)
    rates = diffs / dt
    max_rate_idx = int(np.argmax(rates))
    mu = float(rates[max_rate_idx])

    if mu < 1e-6:
        mu = 0.1

    if max_rate_idx < len(time) - 1:
        inflection_time = float(time[max_rate_idx + 1])
        lam = max(0.0, inflection_time - 2.0 * a / (4.0 * mu))
    else:
        lam = 0.0

    return a0, a, mu, lam


def _compute_r_squared(observed: np.ndarray, predicted: np.ndarray) -> float:
    ss_res = np.sum((observed - predicted) ** 2)
    ss_tot = np.sum((observed - np.mean(observed)) ** 2)
    if ss_tot < 1e-12:
        return 1.0
    return float(1.0 - ss_res / ss_tot)


def _huber_loss(params: np.ndarray, model_func: Callable, time: np.ndarray, od: np.ndarray, delta: float) -> float:
    predicted = model_func(time, *params)
    residuals = od - predicted
    abs_res = np.abs(residuals)
    loss = np.where(
        abs_res <= delta,
        0.5 * residuals ** 2,
        delta * (abs_res - 0.5 * delta),
    )
    return float(np.sum(loss))


def _fit_with_huber(
    model_func: Callable,
    time: np.ndarray,
    od: np.ndarray,
    p0: List[float],
    bounds: Tuple[List[float], List[float]],
    delta: float,
) -> np.ndarray:
    bounds_tuples = list(zip(bounds[0], bounds[1]))

    def loss_wrapper(params):
        for i, (low, high) in enumerate(bounds_tuples):
            if params[i] < low or params[i] > high:
                return 1e10
        return _huber_loss(params, model_func, time, od, delta)

    try:
        result = minimize(
            loss_wrapper,
            x0=np.array(p0),
            method="L-BFGS-B",
            bounds=bounds_tuples,
            options={"maxiter": 20000, "ftol": 1e-10},
        )
        if result.success:
            return result.x
        popt, _ = curve_fit(
            model_func, time, od, p0=p0, bounds=bounds, maxfev=20000
        )
        return popt
    except Exception:
        popt, _ = curve_fit(
            model_func, time, od, p0=p0, bounds=bounds, maxfev=20000
        )
        return popt


def _fit_model(
    model_func: Callable,
    model_name: str,
    time: np.ndarray,
    od: np.ndarray,
    predict_hours: float,
    smooth: bool = False,
    smooth_window: int = 5,
    smooth_polyorder: int = 2,
    robust_loss: bool = False,
    huber_delta: float = 0.05,
) -> FittingOutput:
    preprocessing: Dict = {
        "smooth": False,
        "robust_loss": robust_loss,
        "huber_delta": huber_delta,
        "original_points": len(od),
    }

    od_fit = od
    if smooth:
        od_smoothed = _savgol_smooth(od, smooth_window, smooth_polyorder)
        od_fit = od_smoothed
        preprocessing["smooth"] = True
        preprocessing["smooth_window"] = smooth_window
        preprocessing["smooth_polyorder"] = smooth_polyorder
        preprocessing["smoothed_od"] = od_smoothed.tolist()

    a0_est, a_est, mu_est, lam_est = _estimate_initial_params_robust(time, od_fit)

    bounds_lower = [0.0, 1e-6, 1e-6, 0.0]
    bounds_upper = [float(np.max(od)) * 2.0, float(np.max(od)) * 3.0, 10.0, float(np.max(time)) * 2.0]
    p0 = [a0_est, a_est, mu_est, lam_est]

    for i in range(4):
        if p0[i] < bounds_lower[i]:
            p0[i] = bounds_lower[i] + 1e-4
        if p0[i] > bounds_upper[i]:
            p0[i] = bounds_upper[i] * 0.9

    try:
        if robust_loss:
            popt = _fit_with_huber(
                model_func, time, od_fit, p0,
                (bounds_lower, bounds_upper), huber_delta
            )
        else:
            popt, _ = curve_fit(
                model_func,
                time,
                od_fit,
                p0=p0,
                bounds=(bounds_lower, bounds_upper),
                maxfev=20000,
            )
    except RuntimeError:
        popt = np.array(p0)

    fitted_od = model_func(time, *popt)
    r_squared = _compute_r_squared(od, fitted_od)

    params = GrowthParams(
        initial_od=float(popt[0]),
        asymptote_od=float(popt[0] + popt[1]),
        max_growth_rate=float(popt[2]),
        lag_time=float(popt[3]),
    )

    raw_parameters = {
        "a0": float(popt[0]),
        "A": float(popt[1]),
        "mu": float(popt[2]),
        "lambda": float(popt[3]),
    }

    max_time = float(np.max(time))
    predict_steps = max(int(predict_hours * 4), 1)
    predict_time = np.linspace(max_time, max_time + predict_hours, predict_steps + 1)
    predict_od = model_func(predict_time, *popt)
    prediction = [
        {"time_hours": float(t), "predicted_od": float(od)}
        for t, od in zip(predict_time, predict_od)
    ]

    return FittingOutput(
        model_name=model_name,
        params=params,
        r_squared=r_squared,
        raw_parameters=raw_parameters,
        fitted_od=fitted_od,
        prediction=prediction,
        preprocessing=preprocessing,
    )


def fit_logistic(
    time: List[float],
    od: List[float],
    predict_hours: float = 4.0,
    smooth: bool = False,
    smooth_window: int = 5,
    smooth_polyorder: int = 2,
    robust_loss: bool = False,
    huber_delta: float = 0.05,
) -> FittingOutput:
    return _fit_model(
        _logistic_model, "logistic", np.array(time), np.array(od), predict_hours,
        smooth, smooth_window, smooth_polyorder, robust_loss, huber_delta
    )


def fit_gompertz(
    time: List[float],
    od: List[float],
    predict_hours: float = 4.0,
    smooth: bool = False,
    smooth_window: int = 5,
    smooth_polyorder: int = 2,
    robust_loss: bool = False,
    huber_delta: float = 0.05,
) -> FittingOutput:
    return _fit_model(
        _gompertz_model, "gompertz", np.array(time), np.array(od), predict_hours,
        smooth, smooth_window, smooth_polyorder, robust_loss, huber_delta
    )
