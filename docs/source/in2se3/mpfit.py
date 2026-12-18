"""
The mpfit toolkit. [Notebook section 7.4]

mpfit (Mukherjee et al., 2020) fits a rotated elliptical 2D Gaussian plus a
constant background to a square window around each column, by non-linear
least squares. With peak_runs > 1 it fits further Gaussians to what is left
over and takes the amplitude-weighted mean of the centres. Adapted from a
labmate's implementation, with descriptive names.

The labmate tested the defaults on a synthetic lattice (sigma 3.8 px, spacing
18.5 px): RMS position error 0.11 px with one run, a fitted background and a
half-spacing window, against 1.1 px for the original settings (16 runs,
full-spacing window, no background).

STANDALONE: this file imports nothing else from the repository and reads no
SETTINGS, so it can be copied into any project. mpfit works in (y, x) order.

    from in2se3.mpfit import mpfit, stats_to_dataframe
    refined_yx, fit_stats = mpfit(image, start_yx, return_stats=True)
    peaks_table, runs_table = stats_to_dataframe(fit_stats)

Not included: the labmate's interactive curate_blobs widget and the blob_log /
threshold peak finders; atomap_finder.py provides the starting points.

Needs: numpy, pandas, scipy; tqdm is optional (progress bar).
"""
import warnings                                    # silences fit warnings inside mpfit only

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit               # least-squares Gaussian fits
from scipy.spatial import cKDTree                  # fast nearest-neighbour search

try:                                               # progress bar for mpfit, optional
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def gaussian_2d_rotated(xy, x0, y0, theta_deg, sigma_x, sigma_y, amplitude, offset=0.0):
    """
    Rotated elliptical 2D Gaussian on an optional constant background.

        f(x, y) = amplitude * exp(-0.5 * ((x_rot / sigma_x)**2 + (y_rot / sigma_y)**2)) + offset
        x_rot =  (x - x0) cos(theta) + (y - y0) sin(theta)
        y_rot = -(x - x0) sin(theta) + (y - y0) cos(theta)

    The rotation lets the ellipse point in any direction, not only along
    the pixel axes. Atom columns are often elongated by drift, scan
    distortion, astigmatism, tilt or unresolved neighbours.

    Parameters
    ----------
    xy : tuple of arrays (x, y)
        Pixel coordinates, x = column index, y = row index. Same shape.
    x0, y0 : float
        Centre of the Gaussian (column, row) in pixels. Can be sub-pixel.
    theta_deg : float
        Rotation of the Gaussian's own axes from the image x axis, in
        degrees (appears clockwise in imshow, since rows increase downward).
    sigma_x, sigma_y : float
        Standard deviations (px) along the ROTATED axes, not the image axes.
        FWHM = 2.355 * sigma.
    amplitude : float
        Peak height at (x0, y0). Not normalised: the integrated intensity
        (volume) is 2 * pi * amplitude * sigma_x * sigma_y.
    offset : float, optional
        Constant background level (default 0 = no background). curve_fit
        fits it only when the starting guess has 7 values; with 6 it stays 0.

    Returns
    -------
    ndarray, same shape as x and y : model intensity at each coordinate.
    """
    x_coordinates, y_coordinates = xy
    theta_rad = np.deg2rad(theta_deg)
    x_shifted, y_shifted = x_coordinates - x0, y_coordinates - y0              # shift to the Gaussian's centre
    x_rot = x_shifted * np.cos(theta_rad) + y_shifted * np.sin(theta_rad)      # rotate into the Gaussian's own frame
    y_rot = -x_shifted * np.sin(theta_rad) + y_shifted * np.cos(theta_rad)
    exponent = -0.5 * ((x_rot / sigma_x) ** 2 + (y_rot / sigma_y) ** 2)
    return amplitude * np.exp(exponent) + offset


def initial_gaussian_guess(x_values, y_values, intensities):
    """
    Moment-based initial guess for gaussian_2d_rotated.

    Each pixel is weighted by w = I - min(I) (darkest pixel = 0 weight, a
    crude background removal). The centre is the weighted centroid and the
    sigmas are the weighted standard deviations along the image x and y axes:
        x0 = sum(w x) / sum(w),         y0 = sum(w y) / sum(w)
        sigma_x = sqrt(sum(w (x - x0)^2) / sum(w)),   likewise sigma_y.
    The rotation is not estimated (theta = 0); curve_fit finds it.

    Parameters
    ----------
    x_values, y_values : array_like
        Pixel column and row coordinates (any shape, flattened).
    intensities : array_like
        Intensities at (x, y); same size as x_values and y_values.

    Returns
    -------
    ndarray, shape (6,)
        [x0, y0, theta_deg, sigma_x, sigma_y, amplitude], in the argument
        order of gaussian_2d_rotated, so it can be used directly as p0.
          x0, y0           : weighted centroid (px)
          theta_deg        : always 0.0
          sigma_x, sigma_y : weighted std along the image x / y axes (px)
          amplitude        : max(intensities)
    """
    x_values = np.asarray(x_values).ravel()
    y_values = np.asarray(y_values).ravel()
    intensities = np.asarray(intensities).ravel()
    weights = intensities - np.min(intensities)                                # intensity above the window minimum
    weight_sum = np.sum(weights)
    if weight_sum <= 1e-12:                                                    # flat window: no peak to measure, safe default
        return np.array([np.mean(x_values), np.mean(y_values), 0.0,
                         max(np.std(x_values), 1.0), max(np.std(y_values), 1.0), np.max(intensities)])
    x0 = np.sum(x_values * weights) / weight_sum                               # first moments: centre of mass
    y0 = np.sum(y_values * weights) / weight_sum
    sigma_x = np.sqrt(np.sum((x_values - x0) ** 2 * weights) / weight_sum)    # second moments: spread along the image axes
    sigma_y = np.sqrt(np.sum((y_values - y0) ** 2 * weights) / weight_sum)
    return np.array([x0, y0, 0.0, sigma_x, sigma_y, np.max(intensities)])


def nearest_neighbor_distances(peaks_yx):
    """
    Distance from each peak to its nearest *other* peak.

    Parameters
    ----------
    peaks_yx : (N, >=2) array of (y, x, ...)

    Returns
    -------
    distances : (N,) array of distances in pixels. Peaks with no other peak
        at a non-zero distance (a single peak, or only exact duplicates) get
        NaN instead of crashing.
    """
    positions = np.asarray(peaks_yx, dtype=np.float64)[:, 0:2]
    distances = np.full(len(positions), np.nan)
    if len(positions) < 2:
        return distances
    n_query = min(len(positions), 8)                                           # up to 8 neighbours; the first is the peak itself
    neighbour_distances, _ = cKDTree(positions).query(positions, k=n_query)
    neighbour_distances = np.where(neighbour_distances > 0, neighbour_distances, np.inf)   # ignore self and exact duplicates
    nearest = neighbour_distances.min(axis=1)
    found = np.isfinite(nearest)
    distances[found] = nearest[found]
    for peak in np.where(~found)[0]:                                           # rare: duplicates hide the true neighbour -> brute force
        squared = np.sum((positions - positions[peak]) ** 2, axis=1)
        squared = squared[squared > 0]
        if squared.size:
            distances[peak] = np.sqrt(squared.min())
    return distances


def median_spacing(peaks_yx, median_distance_override=None):
    """
    Typical column spacing, used to size the mpfit window.

    Parameters
    ----------
    peaks_yx : (N, >=2) array of (y, x, ...)
    median_distance_override : float or None
        If given, returned as is (manual override).

    Returns
    -------
    float : median nearest-neighbour distance in pixels.

    Raises
    ------
    ValueError if there are fewer than two distinct peaks and no override.
    """
    if median_distance_override is not None:
        return float(median_distance_override)
    distances = nearest_neighbor_distances(peaks_yx)
    if np.all(np.isnan(distances)):
        raise ValueError("Cannot estimate the peak spacing: fewer than two distinct peaks. "
                         "Pass median_distance_override= (window half-size in pixels) explicitly.")
    return float(np.nanmedian(distances))


def _progress(iterable, show, description):
    """Wrap `iterable` in a tqdm progress bar if requested and available."""
    return tqdm(iterable, desc=description) if (show and tqdm is not None) else iterable


def _nanmedian(values):
    """Median ignoring NaN/inf; NaN (no warning) if there is nothing finite."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else float("nan")


def mpfit(main_image, initial_peaks_yx, peak_runs=1, cut_point=2 / 3, tolerance=0.01, return_stats=False,
          show_progress=False, median_distance_override=None, max_sigma_fraction=None, max_evaluations=1000,
          window_fraction=0.5, fit_background=True, exclude_edge=True):
    """
    Multi-Gaussian peak refinement (mpfit).

    For each starting position, a square window of +/- window_fraction *
    median_spacing is cut out. `peak_runs` rotated Gaussians are fitted one
    after another, each to the residual left by the previous ones. The
    refined position is the amplitude-weighted mean of the Gaussian centres
    that lie within cut_point * median_spacing of the start:
        y = sum(a_i * y_i) / sum(a_i),    x = sum(a_i * x_i) / sum(a_i).

    Every fit runs on the window rescaled to 0..1 (well conditioned for the
    least-squares solver), with bounds: centre within +/- window half-size
    of the guess, any angle, sigma up to 2.5 x window half-size, amplitude
    within +/- 2.5 x the guess, background within -1..1.

    window_fraction=1, fit_background=False, peak_runs=16 reproduces the
    original method. The defaults (0.5, True, 1) keep neighbouring columns
    out of the window and let a constant background take the baseline, so
    the Gaussian fits the column itself instead of the whole bright patch.
    With the background fitted, one run already describes the column;
    extra runs mostly fit noise, which adds scatter and inflates
    position_err. On a synthetic test lattice (sigma 3.8 px, spacing
    18.5 px) the true RMS position error was 0.11 px with the defaults,
    vs 1.1 px for the original settings.

    Parameters
    ----------
    main_image : 2D array, the ORIGINAL image.
    initial_peaks_yx : (N, >=2) array of (y, x, ...), e.g. centre-of-mass positions.
    peak_runs : number of Gaussians fitted per column (default 1; original method: 16).
    cut_point : centres within cut_point * median_spacing of the start are used.
    tolerance : ftol and xtol of curve_fit.
    return_stats : if True, also return the statistics dict (see below).
    show_progress : tqdm progress bar.
    median_distance_override : override the median nearest-neighbour spacing
        (pixels). Required when there is only one peak.
    max_sigma_fraction : optional. If set, Gaussians whose larger sigma exceeds
        max_sigma_fraction * median_spacing are left out of the weighted mean
        (they are still fitted and subtracted). None = original behaviour.
    max_evaluations : max function evaluations per Gaussian fit.
    window_fraction : fit-window half-size as a fraction of the median spacing
        (default 0.5, about halfway to the neighbours). 1.0 = original.
    fit_background : fit a constant background together with each Gaussian
        (default True). False = original model with no offset.
    exclude_edge : skip starting positions whose fit window does not lie
        completely inside the image; cut-off windows give biased positions.
        The skipped positions are in stats["edge_peaks"].

    Returns
    -------
    refined_peaks_yx : (M, ...) array, one row per fitted position (M = N
        minus the edge positions if exclude_edge=True); columns 0:2 hold the
        refined (y, x), any extra columns are 0.
    stats : dict, only if return_stats=True. N = peaks, R = peak_runs.
        Per Gaussian run, shape (N, R, ...):
          "params"       (N, R, 6)  x0, y0, theta_deg, sigma_x, sigma_y, amplitude (image units)
          "param_errors" (N, R, 6)  1-sigma standard errors, sqrt(diag(covariance)); NaN if unavailable
          "dist"         (N, R)     distance of the centre from the start
          "run_status"   (N, R)     1 = fit ok, -1 = fit failed, 0 = not run
          "used"         (N, R)     bool, included in the weighted mean
          "rss", "rmse", "r2" (N, R)  residual sum of squares, sqrt(rss / n_pixels),
                                    1 - rss / total sum of squares
          "nfev"         (N, R)     function evaluations used
          "background", "background_err" (N, R)  fitted constant background and its error
        Per peak, shape (N, ...):
          "start" (N, 2), "position" (N, 2)  starting and refined (y, x)
          "position_err" (N, 2)  propagated 1-sigma error of the weighted mean:
                                 sqrt(sum(a_i^2 e_i^2)) / |sum(a_i)| (amplitude errors not propagated)
          "position_spread" (N, 2)  amplitude-weighted std of the used centres
          "shift" (N,), "n_used" (N,), "n_failed" (N,), "total_amp" (N,),
          "window_rmse" (N,), "window_r2" (N,), "n_pixels" (N,),
          "fallback" (N,)  True if no usable Gaussian; the start position was kept
        Also "edge_peaks", "n_edge_excluded", "med_dist", "window_half",
        "window_frac", "fit_background", "cut_point", "peak_runs",
        "param_names", "peak_vals", and the assess_fit results.

    Notes
    -----
    Adapted from Mukherjee, D., Miao, L., Stone, G. & Alem, N. (2020), mpfit:
    a robust method for fitting atomic resolution images with multiple
    Gaussian peaks. Adv. Struct. Chem. Imaging 6, 1.
    doi:10.1186/s40679-020-0068-y. Parameter names here differ from the
    labmate's version: peakparams -> return_stats, tol_val -> tolerance,
    med_dist -> median_distance_override, maxfev -> max_evaluations,
    window_frac -> window_fraction, max_sigma_frac -> max_sigma_fraction.
    """
    initial_peaks_yx = np.asarray(initial_peaks_yx, dtype=np.float64)
    main_image = np.asarray(main_image, dtype=np.float64)
    if initial_peaks_yx.ndim != 2 or initial_peaks_yx.shape[1] < 2:
        raise ValueError("initial_peaks_yx must be an (N, >=2) array of (y, x, ...)")
    n_runs = int(peak_runs)

    with warnings.catch_warnings():                                            # silenced only inside this call
        warnings.simplefilter("ignore")

        spacing_px = median_spacing(initial_peaks_yx, median_distance_override)   # typical column spacing
        half_window_px = window_fraction * spacing_px
        sigma_limit_px = None if max_sigma_fraction is None else max_sigma_fraction * spacing_px

        if exclude_edge:                                                       # drop starts whose window is cut by the edge
            image_height, image_width = main_image.shape
            start_y, start_x = initial_peaks_yx[:, 0], initial_peaks_yx[:, 1]
            inside = ((start_y - half_window_px >= 0) & (start_y + half_window_px <= image_height - 1)
                      & (start_x - half_window_px >= 0) & (start_x + half_window_px <= image_width - 1))
        else:
            inside = np.ones(len(initial_peaks_yx), dtype=bool)
        edge_peaks = initial_peaks_yx[~inside].copy()
        initial_peaks_yx = initial_peaks_yx[inside]
        n_peaks = len(initial_peaks_yx)
        refined_peaks_yx = np.zeros_like(initial_peaks_yx, dtype=np.float64)

        # per-run results (n_peaks x n_runs)
        run_params = np.full((n_peaks, n_runs, 6), np.nan)
        run_param_errors = np.full((n_peaks, n_runs, 6), np.nan)
        run_distance = np.full((n_peaks, n_runs), np.inf)
        run_status = np.zeros((n_peaks, n_runs), dtype=np.int8)               # 0 = not run, 1 = ok, -1 = failed
        run_used = np.zeros((n_peaks, n_runs), dtype=bool)
        run_rss = np.full((n_peaks, n_runs), np.nan)
        run_rmse = np.full((n_peaks, n_runs), np.nan)
        run_r2 = np.full((n_peaks, n_runs), np.nan)
        run_evaluations = np.zeros((n_peaks, n_runs), dtype=np.int32)
        run_background = np.full((n_peaks, n_runs), np.nan)
        run_background_err = np.full((n_peaks, n_runs), np.nan)

        # per-peak results
        position = np.zeros((n_peaks, 2))
        position_err = np.full((n_peaks, 2), np.nan)
        position_spread = np.full((n_peaks, 2), np.nan)
        n_used = np.zeros(n_peaks, dtype=np.int32)
        n_failed = np.zeros(n_peaks, dtype=np.int32)
        total_amplitude = np.zeros(n_peaks)
        window_rmse = np.full(n_peaks, np.nan)
        window_r2 = np.full(n_peaks, np.nan)
        n_pixels = np.zeros(n_peaks, dtype=np.int32)
        fallback = np.zeros(n_peaks, dtype=bool)

        row_grid, column_grid = np.mgrid[0:main_image.shape[0], 0:main_image.shape[1]]   # row (y) and column (x) of every pixel

        for peak in _progress(range(n_peaks), show_progress, "Refining peaks (mpfit)"):
            y_start, x_start = initial_peaks_yx[peak, 0], initial_peaks_yx[peak, 1]
            in_window = (np.abs(row_grid - y_start) < half_window_px) & (np.abs(column_grid - x_start) < half_window_px)
            x_window = column_grid[in_window].astype(np.float64)
            y_window = row_grid[in_window].astype(np.float64)
            window_data = main_image[in_window]                               # original window data (kept)
            residual = window_data.copy()                                      # reduced after each run
            n_pixels[peak] = residual.size

            if residual.size == 0:                                             # window outside the image: keep the start
                position[peak] = (y_start, x_start); fallback[peak] = True
                refined_peaks_yx[peak, 0:2] = (y_start, x_start)
                continue

            window_xy = (x_window, y_window)
            previous_model = np.zeros_like(residual)

            for run in range(n_runs):
                residual = residual - previous_model                           # subtract the previous Gaussian
                previous_model = np.zeros_like(residual)                       # reset, so a failed fit is not subtracted twice
                residual_min, residual_max = np.min(residual), np.max(residual)
                residual_scale = residual_max - residual_min
                if residual_scale < 1e-12:
                    break                                                      # nothing left to fit; remaining runs stay "not run"
                scaled_residual = (residual - residual_min) / residual_scale   # fit on data rescaled to 0..1

                if fit_background:                                             # background guess: 10th percentile of the window
                    background_guess = float(np.percentile(scaled_residual, 10))
                    starting_guess = np.append(initial_gaussian_guess(x_window, y_window, np.clip(scaled_residual - background_guess, 0, None)), background_guess)
                else:
                    starting_guess = initial_gaussian_guess(x_window, y_window, scaled_residual)

                lower_bound = [starting_guess[0] - half_window_px, starting_guess[1] - half_window_px, -180, 1e-6, 1e-6, -2.5 * abs(starting_guess[5])]
                upper_bound = [starting_guess[0] + half_window_px, starting_guess[1] + half_window_px, 180, 2.5 * half_window_px, 2.5 * half_window_px, 2.5 * abs(starting_guess[5])]
                if fit_background:
                    lower_bound.append(-1.0); upper_bound.append(1.0)
                lower_bound, upper_bound = np.array(lower_bound), np.array(upper_bound)
                starting_guess = np.clip(starting_guess, lower_bound + 1e-9, upper_bound - 1e-9)   # strictly inside the bounds

                try:
                    best_params, covariance, info, _, _ = curve_fit(gaussian_2d_rotated, window_xy, scaled_residual, p0=starting_guess,
                                                                    bounds=(lower_bound, upper_bound), ftol=tolerance, xtol=tolerance,
                                                                    maxfev=max_evaluations, full_output=True)
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    run_status[peak, run] = -1; n_failed[peak] += 1            # failed: subtract nothing, try the next run
                    continue

                run_status[peak, run] = 1
                run_evaluations[peak, run] = int(info.get("nfev", 0))
                params_image_units = best_params[:6].copy()
                params_image_units[5] = best_params[5] * residual_scale        # amplitude back in image units
                run_params[peak, run] = params_image_units
                if fit_background:
                    run_background[peak, run] = best_params[6] * residual_scale + residual_min
                if covariance is not None and np.all(np.isfinite(covariance)):  # 1-sigma errors from the covariance matrix
                    errors = np.sqrt(np.clip(np.diag(covariance), 0, None))
                    errors[5] *= residual_scale
                    run_param_errors[peak, run] = errors[:6]
                    if fit_background:
                        run_background_err[peak, run] = errors[6] * residual_scale
                run_distance[peak, run] = np.hypot(best_params[0] - x_start, best_params[1] - y_start)

                previous_model = gaussian_2d_rotated(window_xy, *best_params) * residual_scale + residual_min   # subtracted next run
                run_residual = residual - previous_model
                run_residual = run_residual - run_residual.mean()              # previous_model carries a constant; drop it
                run_rss[peak, run] = float(np.sum(run_residual ** 2))
                run_rmse[peak, run] = np.sqrt(run_rss[peak, run] / residual.size)
                total_ss = float(np.sum((residual - residual.mean()) ** 2))
                run_r2[peak, run] = 1.0 - run_rss[peak, run] / total_ss if total_ss > 0 else np.nan

            final_residual = residual - previous_model                         # all runs together vs the original window
            final_residual = final_residual - final_residual.mean()
            window_rmse[peak] = np.sqrt(np.mean(final_residual ** 2))
            original_ss = float(np.sum((window_data - window_data.mean()) ** 2))
            window_r2[peak] = 1.0 - np.sum(final_residual ** 2) / original_ss if original_ss > 0 else np.nan

            selected = (run_status[peak] == 1) & (run_distance[peak] < cut_point * spacing_px)   # successful fits close to the start
            if sigma_limit_px is not None:
                larger_sigma = np.fmax(run_params[peak, :, 3], run_params[peak, :, 4])
                selected &= np.nan_to_num(larger_sigma, nan=np.inf) <= sigma_limit_px
            run_used[peak] = selected

            amplitudes = run_params[peak, selected, 5]
            centre_y, centre_x = run_params[peak, selected, 1], run_params[peak, selected, 0]
            amplitude_sum = np.sum(amplitudes)
            total_amplitude[peak], n_used[peak] = amplitude_sum, int(selected.sum())

            if abs(amplitude_sum) < 1e-12:                                     # no usable Gaussian: keep the start
                refined_y, refined_x = y_start, x_start
                fallback[peak] = True
            else:
                refined_y = np.sum(centre_y * amplitudes) / amplitude_sum      # amplitude-weighted mean of the centres
                refined_x = np.sum(centre_x * amplitudes) / amplitude_sum
                error_y, error_x = run_param_errors[peak, selected, 1], run_param_errors[peak, selected, 0]
                if np.all(np.isfinite(error_y)) and np.all(np.isfinite(error_x)):   # propagated error of the weighted mean
                    position_err[peak] = (np.sqrt(np.sum((amplitudes * error_y) ** 2)) / abs(amplitude_sum),
                                          np.sqrt(np.sum((amplitudes * error_x) ** 2)) / abs(amplitude_sum))
                abs_amplitudes = np.abs(amplitudes)
                if abs_amplitudes.sum() > 0:                                   # scatter of the used centres around the result
                    position_spread[peak] = (np.sqrt(np.sum(abs_amplitudes * (centre_y - refined_y) ** 2) / abs_amplitudes.sum()),
                                             np.sqrt(np.sum(abs_amplitudes * (centre_x - refined_x) ** 2) / abs_amplitudes.sum()))
            position[peak] = (refined_y, refined_x)
            refined_peaks_yx[peak, 0:2] = (refined_y, refined_x)

    if not return_stats:
        return refined_peaks_yx

    peak_vals = np.zeros((n_peaks, n_runs, 4))                                # legacy (y, x, dist, amp) array
    peak_vals[:, :, 0] = np.nan_to_num(run_params[:, :, 1])
    peak_vals[:, :, 1] = np.nan_to_num(run_params[:, :, 0])
    peak_vals[:, :, 2] = run_distance
    peak_vals[:, :, 3] = np.nan_to_num(run_params[:, :, 5])
    fit_stats = {
        "params": run_params, "param_errors": run_param_errors, "dist": run_distance, "run_status": run_status,
        "used": run_used, "rss": run_rss, "rmse": run_rmse, "r2": run_r2, "nfev": run_evaluations,
        "background": run_background, "background_err": run_background_err,
        "start": initial_peaks_yx[:, 0:2].copy(), "position": position, "position_err": position_err,
        "position_spread": position_spread,
        "shift": np.hypot(position[:, 0] - initial_peaks_yx[:, 0], position[:, 1] - initial_peaks_yx[:, 1]),
        "n_used": n_used, "n_failed": n_failed, "total_amp": total_amplitude, "window_rmse": window_rmse,
        "window_r2": window_r2, "n_pixels": n_pixels, "fallback": fallback, "peak_vals": peak_vals,
        "edge_peaks": edge_peaks, "n_edge_excluded": len(edge_peaks), "med_dist": spacing_px,
        "window_half": half_window_px, "window_frac": window_fraction, "fit_background": fit_background,
        "cut_point": cut_point, "peak_runs": n_runs,
        "param_names": ("x0", "y0", "theta_deg", "sigma_x", "sigma_y", "amp"),   # column names of params / param_errors
    }
    assess_fit(fit_stats)                                                      # flags + summary with default thresholds
    return refined_peaks_yx, fit_stats


def assess_fit(fit_stats, weak_fraction=0.5, shift_fraction=0.5, duplicate_fraction=0.3, min_window_r2=None):
    """
    Flag columns where mpfit failed and summarise position error, failure
    rate and sub-pixel behaviour. Results are stored IN `fit_stats` (and the
    same dict is returned). mpfit calls this with the default thresholds;
    call it again to use other thresholds.

    A column is flagged ("suspect") if any of these is True:
      "fallback"  : no usable Gaussian; the start position was kept.
      "weak"      : total_amp < weak_fraction * median total_amp of the
                    non-fallback columns. Empty site, vacancy, or a false
                    detection on background / noise.
      "shifted"   : shift > shift_fraction * med_dist. The fit wandered
                    away from the start, usually toward a neighbour.
      "duplicate" : another refined column lies closer than
                    duplicate_fraction * med_dist (both are flagged).
      "poor_fit"  : window_r2 < min_window_r2. Off by default; only use it
                    to compare columns within one image.

    Note: mpfit only refines the positions it is given. Atoms the peak
    finder missed are not visible here.

    Parameters
    ----------
    fit_stats : dict from mpfit(..., return_stats=True).
    weak_fraction, shift_fraction, duplicate_fraction : float
    min_window_r2 : float or None (None = poor_fit flag off)

    Adds to fit_stats
    -----------------
    "pos_err" (N,)  : sqrt(y_err^2 + x_err^2), statistical 1-sigma position
                      error in px (a lower bound: drift and scan distortion
                      are not included).
    "spread"  (N,)  : sqrt(y_spread^2 + x_spread^2) in px.
    "nn_dist" (N,)  : distance to the nearest other refined column (px).
    "flags", "suspect" (N,), "reason" (N,), "summary" (dict):
      n_peaks, n_failed (suspect count), precision_px (median pos_err of ok
      columns), fit_rmse, iterations (median function evaluations),
      pixel_locking_ratio (fraction of ok positions within 0.1 px of a
      whole pixel, divided by 0.2: ~1 = true sub-pixel positions, clearly
      > 1 = positions stick to pixel centres).
    """
    spacing_px, positions = fit_stats["med_dist"], fit_stats["position"]
    n_peaks = len(positions)
    fallback = np.asarray(fit_stats["fallback"]) | (fit_stats["n_used"] == 0)
    reference_amplitude = _nanmedian(fit_stats["total_amp"][~fallback])
    weak = ~fallback & (fit_stats["total_amp"] < weak_fraction * reference_amplitude)
    shifted = fit_stats["shift"] > shift_fraction * spacing_px
    nearest_other = nearest_neighbor_distances(positions)
    duplicate = np.nan_to_num(nearest_other, nan=np.inf) < duplicate_fraction * spacing_px
    poor_fit = (np.zeros(n_peaks, dtype=bool) if min_window_r2 is None
                else np.nan_to_num(fit_stats["window_r2"], nan=-np.inf) < min_window_r2)
    flags = {"fallback": fallback, "weak": weak, "shifted": shifted, "duplicate": duplicate, "poor_fit": poor_fit}
    suspect = np.zeros(n_peaks, dtype=bool)
    for flag in flags.values():
        suspect |= flag
    reason = np.array([";".join(name for name, flag in flags.items() if flag[peak]) for peak in range(n_peaks)], dtype=object)
    ok = ~suspect
    position_error = np.hypot(fit_stats["position_err"][:, 0], fit_stats["position_err"][:, 1])
    spread = np.hypot(fit_stats["position_spread"][:, 0], fit_stats["position_spread"][:, 1])
    fractional_parts = (positions[ok] % 1).ravel()                             # uniform -> 20% lie within 0.1 px of a whole pixel
    near_integer = float(np.mean(np.minimum(fractional_parts, 1 - fractional_parts) < 0.1)) if fractional_parts.size else float("nan")
    fit_stats.update({
        "pos_err": position_error, "spread": spread, "nn_dist": nearest_other, "flags": flags,
        "suspect": suspect, "reason": reason,
        "summary": {"n_peaks": int(n_peaks), "n_failed": int(suspect.sum()),
                    "precision_px": _nanmedian(position_error[ok]), "fit_rmse": _nanmedian(fit_stats["window_rmse"][ok]),
                    "iterations": _nanmedian(fit_stats["nfev"][fit_stats["run_status"] == 1]),
                    "pixel_locking_ratio": near_integer / 0.2},
    })
    return fit_stats


def stats_to_dataframe(fit_stats):
    """
    Convert mpfit statistics to two pandas DataFrames.

    Parameters
    ----------
    fit_stats : dict returned by mpfit(..., return_stats=True).

    Returns
    -------
    peaks_table : one row per atomic column (start, result, errors, quality).
    runs_table  : one row per (column, Gaussian run) with all fit parameters,
                  their errors (<name>_err) and fit statistics.
    """
    n_peaks, n_runs = fit_stats["dist"].shape
    peaks_table = pd.DataFrame({
        "peak": np.arange(n_peaks), "y_start": fit_stats["start"][:, 0], "x_start": fit_stats["start"][:, 1],
        "y": fit_stats["position"][:, 0], "x": fit_stats["position"][:, 1],
        "y_err": fit_stats["position_err"][:, 0], "x_err": fit_stats["position_err"][:, 1],
        "y_spread": fit_stats["position_spread"][:, 0], "x_spread": fit_stats["position_spread"][:, 1],
        "shift": fit_stats["shift"], "n_used": fit_stats["n_used"], "n_failed": fit_stats["n_failed"],
        "total_amp": fit_stats["total_amp"], "window_rmse": fit_stats["window_rmse"], "window_r2": fit_stats["window_r2"],
        "n_pixels": fit_stats["n_pixels"], "fallback": fit_stats["fallback"]})
    if "flags" in fit_stats:                                                   # quality columns from assess_fit
        peaks_table["pos_err"], peaks_table["spread"], peaks_table["nn_dist"] = fit_stats["pos_err"], fit_stats["spread"], fit_stats["nn_dist"]
        for name, flag in fit_stats["flags"].items():
            peaks_table["flag_" + name] = flag
        peaks_table["suspect"], peaks_table["reason"] = fit_stats["suspect"], fit_stats["reason"]
    run_columns = {"peak": np.repeat(np.arange(n_peaks), n_runs), "run": np.tile(np.arange(n_runs), n_peaks)}
    for index, name in enumerate(fit_stats["param_names"]):                    # (N, R) arrays flattened peak by peak
        run_columns[name] = fit_stats["params"][:, :, index].ravel()
        run_columns[name + "_err"] = fit_stats["param_errors"][:, :, index].ravel()
    for key in ("dist", "run_status", "used", "rss", "rmse", "r2", "nfev", "background", "background_err"):
        if key in fit_stats:
            run_columns[key] = fit_stats[key].ravel()
    return peaks_table, pd.DataFrame(run_columns)
