import numpy as np
from scipy import stats
from typing import List, Dict, Tuple
from dataclasses import dataclass
from app.fitting import fit_logistic, fit_gompertz


@dataclass
class GroupBootstrapResult:
    group_label: str
    parameter: str
    n_samples: int
    original_values: List[float]
    original_mean: float
    original_std: float
    bootstrap_samples: np.ndarray
    bootstrap_mean: float
    bootstrap_std: float
    ci_lower: float
    ci_upper: float
    confidence_level: float


def _fit_experiment_values(
    experiment_datasets: List[Tuple[List[float], List[float]]],
    parameter: str,
    model_name: str,
    smooth: bool,
    smooth_window: int,
    smooth_polyorder: int,
    robust_loss: bool,
    huber_delta: float,
) -> List[float]:
    values = []
    fit_func = fit_logistic if model_name == "logistic" else fit_gompertz
    for times, ods in experiment_datasets:
        output = fit_func(
            times, ods,
            predict_hours=0,
            smooth=smooth,
            smooth_window=smooth_window,
            smooth_polyorder=smooth_polyorder,
            robust_loss=robust_loss,
            huber_delta=huber_delta,
        )
        param_map = {
            "max_growth_rate": output.params.max_growth_rate,
            "lag_time": output.params.lag_time,
            "asymptote_od": output.params.asymptote_od,
            "initial_od": output.params.initial_od,
        }
        values.append(param_map[parameter])
    return values


def bootstrap_group(
    group_label: str,
    parameter: str,
    experiment_datasets: List[Tuple[List[float], List[float]]],
    model_name: str,
    smooth: bool,
    smooth_window: int,
    smooth_polyorder: int,
    robust_loss: bool,
    huber_delta: float,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> GroupBootstrapResult:
    rng = np.random.RandomState(random_state)

    original_values = _fit_experiment_values(
        experiment_datasets, parameter, model_name,
        smooth, smooth_window, smooth_polyorder, robust_loss, huber_delta
    )

    n = len(original_values)
    original_arr = np.array(original_values)
    original_mean = float(np.mean(original_arr))
    original_std = float(np.std(original_arr, ddof=1)) if n > 1 else 0.0

    bootstrap_means = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        indices = rng.randint(0, n, size=n)
        if n == 1:
            bootstrap_means[i] = original_arr[0]
        else:
            bootstrap_means[i] = float(np.mean(original_arr[indices]))

    bootstrap_mean = float(np.mean(bootstrap_means))
    bootstrap_std = float(np.std(bootstrap_means, ddof=1))

    alpha = 1.0 - confidence_level
    ci_lower = float(np.percentile(bootstrap_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(bootstrap_means, 100 * (1 - alpha / 2)))

    return GroupBootstrapResult(
        group_label=group_label,
        parameter=parameter,
        n_samples=n,
        original_values=original_values,
        original_mean=original_mean,
        original_std=original_std,
        bootstrap_samples=bootstrap_means,
        bootstrap_mean=bootstrap_mean,
        bootstrap_std=bootstrap_std,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=confidence_level,
    )


def compute_boxplot_stats(values: List[float], bootstrap_samples: np.ndarray) -> Dict:
    arr = np.array(values)
    q1 = float(np.percentile(arr, 25))
    q2 = float(np.percentile(arr, 50))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    lower_whisker = float(max(np.min(arr), q1 - 1.5 * iqr))
    upper_whisker = float(min(np.max(arr), q3 + 1.5 * iqr))

    outliers = arr[(arr < lower_whisker) | (arr > upper_whisker)].tolist()

    return {
        "raw_values": values,
        "min": float(np.min(arr)),
        "q1": q1,
        "median": q2,
        "q3": q3,
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "iqr": float(iqr),
        "lower_whisker": lower_whisker,
        "upper_whisker": upper_whisker,
        "outliers": outliers,
        "bootstrap_median": float(np.percentile(bootstrap_samples, 50)),
        "bootstrap_q1": float(np.percentile(bootstrap_samples, 25)),
        "bootstrap_q3": float(np.percentile(bootstrap_samples, 75)),
    }


def run_t_tests(group_a: GroupBootstrapResult, group_b: GroupBootstrapResult, alpha: float = 0.05) -> List[Dict]:
    results = []
    a = np.array(group_a.original_values)
    b = np.array(group_b.original_values)

    if len(a) >= 2 and len(b) >= 2:
        try:
            levene_stat, levene_p = stats.levene(a, b)
            equal_var = levene_p > alpha

            if equal_var:
                t_stat, p_val = stats.ttest_ind(a, b, equal_var=True)
                test_name = "Student's t-test"
                test_type = "parametric"
                var_note = "假设方差齐性 (Levene p={:.4f})".format(levene_p)
            else:
                t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
                test_name = "Welch's t-test"
                test_type = "parametric"
                var_note = "不假设方差齐性 (Levene p={:.4f})".format(levene_p)

            sig = p_val < alpha
            if sig:
                interp = "{:.1f}%置信水平下两组{}存在显著差异 (p={:.4f}<α={})".format(
                    (1 - alpha) * 100, group_a.parameter, p_val, alpha
                )
            else:
                interp = "{:.1f}%置信水平下两组{}无显著差异 (p={:.4f}≥α={})".format(
                    (1 - alpha) * 100, group_a.parameter, p_val, alpha
                )

            results.append({
                "test_name": test_name,
                "test_type": test_type,
                "statistic": float(t_stat),
                "p_value": float(p_val),
                "significant": bool(sig),
                "alpha": alpha,
                "interpretation": var_note + "，" + interp,
            })
        except Exception as e:
            results.append({
                "test_name": "t-test",
                "test_type": "parametric",
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
                "alpha": alpha,
                "interpretation": "t检验执行失败: " + str(e),
            })
    else:
        results.append({
            "test_name": "t-test",
            "test_type": "parametric",
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "alpha": alpha,
            "interpretation": "样本量不足，每组至少需要2个重复",
        })

    return results


def run_mann_whitney(group_a: GroupBootstrapResult, group_b: GroupBootstrapResult, alpha: float = 0.05) -> List[Dict]:
    results = []
    a = np.array(group_a.original_values)
    b = np.array(group_b.original_values)

    if len(a) >= 2 and len(b) >= 2:
        try:
            u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")

            sig = p_val < alpha
            if sig:
                interp = "{:.1f}%置信水平下两组{}分布存在显著差异 (p={:.4f}<α={})".format(
                    (1 - alpha) * 100, group_a.parameter, p_val, alpha
                )
            else:
                interp = "{:.1f}%置信水平下两组{}分布无显著差异 (p={:.4f}≥α={})".format(
                    (1 - alpha) * 100, group_a.parameter, p_val, alpha
                )

            results.append({
                "test_name": "Mann-Whitney U test",
                "test_type": "non-parametric",
                "statistic": float(u_stat),
                "p_value": float(p_val),
                "significant": bool(sig),
                "alpha": alpha,
                "interpretation": "非参数检验，适合小样本或非正态分布数据。" + interp,
            })
        except Exception as e:
            results.append({
                "test_name": "Mann-Whitney U test",
                "test_type": "non-parametric",
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
                "alpha": alpha,
                "interpretation": "Mann-Whitney检验执行失败: " + str(e),
            })
    else:
        results.append({
            "test_name": "Mann-Whitney U test",
            "test_type": "non-parametric",
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "alpha": alpha,
            "interpretation": "样本量不足，每组至少需要2个重复",
        })

    return results


def run_bootstrap_test(group_a: GroupBootstrapResult, group_b: GroupBootstrapResult, alpha: float = 0.05) -> List[Dict]:
    results = []
    a_samples = group_a.bootstrap_samples
    b_samples = group_b.bootstrap_samples

    diff = b_samples - a_samples
    p_val = float(2.0 * min(np.mean(diff <= 0), np.mean(diff >= 0)))

    sig = p_val < alpha
    if sig:
        interp = "Bootstrap检验：两组{}均值差异显著 (p={:.4f}<α={})".format(
            group_a.parameter, p_val, alpha
        )
    else:
        interp = "Bootstrap检验：两组{}均值差异不显著 (p={:.4f}≥α={})".format(
            group_a.parameter, p_val, alpha
        )

    results.append({
        "test_name": "Bootstrap permutation test",
        "test_type": "resampling",
        "statistic": float(np.mean(diff)),
        "p_value": p_val,
        "significant": bool(sig),
        "alpha": alpha,
        "interpretation": "基于Bootstrap重采样的分布差异检验。" + interp,
    })

    return results
