"""
Statistics helpers. [Doc §5 p.6 "Statistics"; notebook sections 4, 5, 10.4]

Bias = mean error, with a 95% interval built from one mean per image
(confidence_interval). Precision = SD of the single errors. One method is
named better only when the intervals of the SIZE of the bias don't overlap
(smaller_bias).

Needs: numpy, pandas, scipy, and config.py.
"""
import numpy as np
import pandas as pd
from scipy import stats                            # Student t quantile for the intervals

from in2se3.config import SETTINGS


def confidence_interval(values, image_ids):
    """
    Mean, SD and confidence interval of an error or distance.
    [Doc §5 p.6 level 2: mean deviation = bias, standard deviation =
    precision; "Statistics": intervals]

    Columns in one image share its noise, blur and distortion, so they are
    not independent. The interval is therefore built from one mean per
    image [Choice]:
        m_k  = mean of the values in image k,   k = 1..n
        mean = (1/n) sum_k m_k
        half = t_(1 - alpha/2, n-1) * std(m_k) / sqrt(n)
        interval = [mean - half, mean + half]
    with alpha = 1 - SETTINGS["CONFIDENCE"] and t the Student t quantile.
    The reported SD is the spread of the single values (precision).

    Parameters
    ----------
    values : array_like, one value per column or pair.
    image_ids : array_like, the image each value comes from (same length).

    Returns
    -------
    dict with mean, sd, low, high (same unit as values) and images (n).
    """
    per_image_mean = pd.Series(np.asarray(values, float)).groupby(np.asarray(image_ids)).mean().dropna()
    n_images, overall_mean = len(per_image_mean), per_image_mean.mean()
    half_width = (stats.t.ppf(0.5 + SETTINGS["CONFIDENCE"] / 2, n_images - 1) * per_image_mean.std() / np.sqrt(n_images)
                  if n_images > 1 else np.nan)
    return dict(mean=overall_mean, sd=np.nanstd(np.asarray(values, float)),
                low=overall_mean - half_width, high=overall_mean + half_width, images=n_images)


def compare_within_images(first_series, second_series, label, unit_factor=100):
    """
    Difference first - second within each image, with its confidence interval.

    Comparing inside one image cancels that image's own stretching, blur and
    noise. Per image k:  d_k = (first_k - second_k) * unit_factor;
    then the mean and interval of d_k over the images (confidence_interval).

    Parameters
    ----------
    first_series, second_series : pandas Series indexed by image id.
    label : str, name used in the table (not used in the calculation).
    unit_factor : float, 100 turns Å into pm; use 1 if already in pm.

    Returns
    -------
    dict with "difference (pm)", "interval (pm)", "images" and "result"
    ("differ" if the interval excludes zero, otherwise "no difference found").
    """
    differences = (first_series - second_series).dropna() * unit_factor
    result = confidence_interval(differences, differences.index)
    largest_possible = max(abs(result["low"]), abs(result["high"]))
    verdict = "differ" if result["low"] > 0 or result["high"] < 0 else f"no difference found (at most about {largest_possible:.2f} pm)"
    return {"difference (pm)": round(result["mean"], 3), "interval (pm)": f"[{result['low']:.3f}, {result['high']:.3f}]",
            "images": result["images"], "result": verdict}


def smaller_bias(result_a, result_b, name_a, name_b):
    """
    The method with the smaller bias, if the intervals don't overlap.
    [Doc §5 p.6 "Statistics"]

    The size of a bias is |mean|. Its interval is [min(|low|, |high|),
    max(|low|, |high|)], or [0, max] when zero lies inside [low, high].
    A method wins only if its whole interval lies below the other's.

    Parameters
    ----------
    result_a, result_b : dicts from confidence_interval.
    name_a, name_b : str, the method names to report.

    Returns
    -------
    str : name_a, name_b, "no clear difference" or "too few images".
    """
    def size_interval(result):
        low_size, high_size = sorted((abs(result["low"]), abs(result["high"])))
        return (0.0 if result["low"] <= 0 <= result["high"] else low_size), high_size
    if min(result_a["images"], result_b["images"]) < 3:
        return "too few images"
    (a_low, a_high), (b_low, b_high) = size_interval(result_a), size_interval(result_b)
    return name_a if a_high < b_low else name_b if b_high < a_low else "no clear difference"


def bias_table(errors, group_columns, value_column, methods):
    """
    One row per group: bias [95% interval] and SD of every method, and which
    method has the smaller bias compared with the reference method, the
    first one in `methods` (Atomap's own fit, the document's baseline).

    Parameters
    ----------
    errors : DataFrame with columns method, image, the group columns and
        the value column (errors in pm).
    group_columns : list of str, e.g. ["direction", "layer"].
    value_column : str, the column that holds the error.
    methods : sequence of str, the methods to show; methods[0] is the reference.

    Returns
    -------
    DataFrame indexed by group.
    """
    reference_method = methods[0]
    table_rows = {}
    for group_key, group in errors.groupby(group_columns, sort=False):
        results = {method: confidence_interval(group.loc[group.method == method, value_column], group.loc[group.method == method, "image"]) for method in methods}
        row = {}
        for method in methods:
            span = f"[{results[method]['low']:+.2f}, {results[method]['high']:+.2f}]" if results[method]["images"] > 2 else "(too few images)"
            row[f"{method}: bias [95% interval]"] = f"{results[method]['mean']:+.2f} {span}"
            row[f"{method}: SD"] = round(results[method]["sd"], 2)
        for method in methods[1:]:
            row[f"smaller bias, {reference_method} or {method}"] = smaller_bias(results[reference_method], results[method], reference_method, method)
        table_rows[group_key if isinstance(group_key, str) else tuple(group_key)] = row
    return pd.DataFrame(table_rows).T


def per_image(table, value):
    """Mean of one column per image, as a Series indexed by image."""
    return table.groupby("image")[value].mean()


def interval_text(values, image_ids, signed=True):
    """'mean [low, high]' of one measure, from confidence_interval. signed=False drops the + sign (for sizes such as an RMS)."""
    result, form = confidence_interval(values, image_ids), "+.2f" if signed else ".2f"
    return (f"{result['mean']:{form}} [{result['low']:{form}}, {result['high']:{form}}]" if result["images"] > 2 else f"{result['mean']:{form}}")
