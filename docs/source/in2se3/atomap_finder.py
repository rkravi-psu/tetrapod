"""
Stage 2: atom finding with Atomap (Atomap's own fit, and Atomap + mpfit).
[Notebook section 7]

Document: §3 p.3 Stage 2 and §5 p.4, atomap row: "peak finding with a
nearest-neighbor distance criterion", then a "per-column fit of a 2D
Gaussian plus constant background within a small circular region."
Checkpoint: "are any atoms missed or falsely detected?"

| Step                       | Function               | Image used               | Result                                   |
| Gaussian smoothing         | smooth_image           | original -> smoothed copy | a less noisy copy, only for finding peaks |
| Peak detection             | find_peaks             | smoothed                 | whole-pixel starting points              |
| Centre of mass             | refine_center_of_mass  | ORIGINAL                 | sub-pixel starting points                |
| 2D Gaussian fit            | refine_gaussian        | ORIGINAL                 | final sub-pixel positions                |
| All of the above + In/Se   | run_atomap             | ORIGINAL                 | table x, y, element, ...                 |

Both fits share the first three steps and are scored as separate methods:
"atomap" (Atomap's own fit, the document's baseline) and "atomap + mpfit".
Smoothing is used only to find starting points, so it cannot shift the final
positions.

Needs: numpy, pandas, scipy, scikit-image, atomap, hyperspy, and config.py,
geometry.py, mpfit.py.
"""
import json                                        # the settings stamp of saved results
import time                                        # time estimates
from pathlib import Path                           # file paths for any operating system

import numpy as np
import pandas as pd
from scipy import ndimage                          # Gaussian smoothing
from skimage.filters import threshold_otsu         # splits bright In from dim Se
import atomap.api as am                            # Atomap: peak finding, centre of mass, Atomap's own fit
import hyperspy.api as hs                          # image container that Atomap expects
hs.set_log_level("ERROR")                          # hide routine messages

from in2se3.config import SETTINGS, RULE_BASED_NAME, lock_settings
from in2se3.geometry import away_from_border, column_brightness, match_to_known
from in2se3.mpfit import mpfit

FIT_KEYS = ("SMOOTH_PX", "ATOMAP_SEP_A", "ATOMAP_PERCENT_NN", "GAUSSIAN_FIT_METHOD", "MPFIT_PEAK_RUNS",
            "MPFIT_WINDOW_FRACTION", "MPFIT_CUT_POINT", "MPFIT_TOLERANCE", "MPFIT_MAX_EVALUATIONS", "MPFIT_FIT_BACKGROUND")   # saved results change with these
SIM_KEYS = ("SIM_KV", "SIM_CONVERGENCE_MRAD", "SIM_PROBE_FWHM_A", "SIM_IN_SE_RATIO", "SIM_MATCH_NOISE", "SIM_SEED")   # set A changes with these


def smooth_image(image):
    """
    Gaussian-smoothed copy of an image, used ONLY to find starting points.

    The image is convolved with a normalised 2D Gaussian kernel
        G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)) / (2 pi sigma^2),
    sigma = SETTINGS["SMOOTH_PX"] pixels (scipy truncates the kernel at
    4 sigma). In frequency terms this multiplies the spectrum by a Gaussian
    of width 1 / (2 pi sigma), so fine noise is removed and the broader
    column peaks remain. The filter also widens the peaks and lowers them,
    which is why the centre of mass and the Gaussian fits use the original
    pixels.

    Parameters
    ----------
    image : 2D array.

    Returns
    -------
    2D float array, same shape: the smoothed image after subtracting the
    image minimum (Atomap expects values >= 0).
    """
    image = np.asarray(image, float)
    return ndimage.gaussian_filter(image - image.min(), SETTINGS["SMOOTH_PX"])


def find_peaks(smoothed_image, pixel_size_A):
    """
    Whole-pixel starting points: local maxima of the smoothed image that are
    at least SETTINGS["ATOMAP_SEP_A"] apart. [Doc §5 p.4 "Peak finding with
    a nearest-neighbor distance criterion"]

    A pixel is kept if it is the maximum inside a window of +/- separation
    pixels and brighter than 2% of the image maximum (Atomap's default
    threshold_rel). Peaks closer than half the separation are merged.
    Separation too large: a dim Se column beside a bright In column is
    missed. Too small: noise becomes false columns. search_starting_settings tunes it.

    Parameters
    ----------
    smoothed_image : 2D array from smooth_image.
    pixel_size_A : float, Å per pixel (turns the separation into pixels).

    Returns
    -------
    (N, 2) array of (x, y) in whole pixels.

    References
    ----------
    Nord et al. (2017), Adv. Struct. Chem. Imaging 3, 9 (Atomap).
    """
    separation_px = max(1, int(round(SETTINGS["ATOMAP_SEP_A"] / pixel_size_A)))
    return np.array(am.get_atom_positions(hs.signals.Signal2D(smoothed_image), separation=separation_px), dtype=float)


def starting_points(image, pixel_size_A):
    """
    Smoothing + peak detection together. search_starting_settings calls
    this.

    Parameters
    ----------
    image : 2D array, original image.
    pixel_size_A : float, Å per pixel.

    Returns
    -------
    (N, 2) array of (x, y) whole-pixel starting points.
    """
    return find_peaks(smooth_image(image), pixel_size_A)


def refine_center_of_mass(image, peaks_xy):
    """
    Sub-pixel centre of mass of every column, inside a circle of radius
    SETTINGS["ATOMAP_PERCENT_NN"] x (distance to the nearest neighbour),
    using the ORIGINAL image.

        x_c = sum(I_i * x_i) / sum(I_i),    y_c = sum(I_i * y_i) / sum(I_i)

    summed over the pixels i inside the circle, with I the image minus its
    minimum. It treats every pixel the same, so the tail of a bright
    neighbour inside the circle pulls it slightly toward that neighbour;
    the Gaussian fit (refine_gaussian) reduces this.

    Parameters
    ----------
    image : 2D array, original image.
    peaks_xy : (N, 2) array of (x, y) starting points from find_peaks.

    Returns
    -------
    (N, 2) array of (x, y) centre-of-mass positions in pixels.

    References
    ----------
    Nord et al. (2017), Adv. Struct. Chem. Imaging 3, 9 (Atomap).
    """
    image = np.asarray(image, float)
    sublattice = am.Sublattice(peaks_xy, image - image.min())                  # positions + ORIGINAL image
    sublattice.find_nearest_neighbors()                                        # sets the circle size of every column
    sublattice.refine_atom_positions_using_center_of_mass(percent_to_nn=SETTINGS["ATOMAP_PERCENT_NN"], show_progressbar=False)
    return np.column_stack([sublattice.x_position, sublattice.y_position])


def refine_gaussian(image, center_of_mass_xy, fit_method=None):
    """
    Final sub-pixel positions from a 2D Gaussian fit to the ORIGINAL image.

    fit_method == "mpfit": mpfit with the MPFIT_*
    settings (Mukherjee et al. 2020): rotated elliptical Gaussian plus a
    constant background in a square window of +/- MPFIT_WINDOW_FRACTION x
    median spacing; edge windows are skipped.
    fit_method == "atomap": Atomap's own fit inside a
    circle of ATOMAP_PERCENT_NN x nearest-neighbour distance, after a
    constant background is subtracted (Nord et al. 2017), as in v3.

    Parameters
    ----------
    image : 2D array, original image.
    center_of_mass_xy : (N, 2) array of (x, y) from refine_center_of_mass.
    fit_method : "atomap", "mpfit" or None (None = SETTINGS["GAUSSIAN_FIT_METHOD"]).

    Returns
    -------
    fitted_xy : (M, 2) array of (x, y) final positions (M <= N; mpfit drops
        columns whose window touches the edge).
    position_error_px : (M,) 1-sigma statistical position error from mpfit
        (NaN for the Atomap fit).
    suspect : (M,) bool, mpfit's quality flag (False for the Atomap fit).
    fit_stats : dict from mpfit, or None for the Atomap fit.
    """
    image = np.asarray(image, float)
    fit_method = fit_method or SETTINGS["GAUSSIAN_FIT_METHOD"]
    if fit_method == "atomap":
        sublattice = am.Sublattice(center_of_mass_xy, image - image.min())
        sublattice.find_nearest_neighbors()
        sublattice.refine_atom_positions_using_2d_gaussian(percent_to_nn=SETTINGS["ATOMAP_PERCENT_NN"], show_progressbar=False)
        fitted_xy = np.column_stack([sublattice.x_position, sublattice.y_position])
        return fitted_xy, np.full(len(fitted_xy), np.nan), np.zeros(len(fitted_xy), bool), None
    refined_yx, fit_stats = mpfit(image, center_of_mass_xy[:, ::-1],          # (x, y) -> (y, x) for mpfit
                                  peak_runs=SETTINGS["MPFIT_PEAK_RUNS"], cut_point=SETTINGS["MPFIT_CUT_POINT"],
                                  tolerance=SETTINGS["MPFIT_TOLERANCE"], max_evaluations=SETTINGS["MPFIT_MAX_EVALUATIONS"],
                                  window_fraction=SETTINGS["MPFIT_WINDOW_FRACTION"], fit_background=SETTINGS["MPFIT_FIT_BACKGROUND"],
                                  exclude_edge=True, return_stats=True)
    return refined_yx[:, 1::-1].copy(), fit_stats["pos_err"], fit_stats["suspect"], fit_stats   # (y, x) -> (x, y)


def run_atomap(image, pixel_size_A, fit_method=None):
    """
    All of Stage 2 for one image: smooth, find peaks, centre of mass, 2D
    Gaussian fit, then bright = In, dim = Se (Otsu's threshold on
    column_brightness; Otsu 1979). Atomap and mpfit don't name elements.

    Parameters
    ----------
    image : 2D array, original image.
    pixel_size_A : float, Å per pixel.
    fit_method : "atomap", "mpfit" or None (None = SETTINGS["GAUSSIAN_FIT_METHOD"]).

    Returns
    -------
    DataFrame, one row per column: x, y (px), element ("In"/"Se"),
    position_error_px (mpfit's 1-sigma error) and suspect (mpfit's flag).
    The same layout as unet.run_unet, plus the two mpfit columns.
    """
    image = np.asarray(image, float)
    center_of_mass_xy = refine_center_of_mass(image, starting_points(image, pixel_size_A))
    fitted_xy, position_error_px, suspect, _ = refine_gaussian(image, center_of_mass_xy, fit_method)
    columns = pd.DataFrame({"x": fitted_xy[:, 0], "y": fitted_xy[:, 1], "position_error_px": position_error_px, "suspect": suspect})
    brightness = column_brightness(image - image.min(), fitted_xy)
    columns.insert(2, "element", np.where(brightness > threshold_otsu(brightness), "In", "Se"))
    return columns


def search_starting_settings(train_set, image_ids, geometry_by_image,
                             separations_A=(0.6, 0.5, 0.4, 0.8), smoothings_px=(1.5, 1.0, 2.0)):
    """
    Choose the smoothing and peak separation that give the fewest missed +
    false starting points on TRAINING images. [Choice] Only the starting
    points depend on these, so the search is fast.

    Parameters
    ----------
    train_set : dict, the training dataset.
    image_ids : array of training image numbers (the notebook uses the first 40).
    geometry_by_image : dict from structure.known_geometry_by_image, covering image_ids.
    separations_A : search distances to try (Å).
    smoothings_px : smoothing to try (px).

    Returns
    -------
    (separation_A, smoothing_px). Also written into SETTINGS
    (ATOMAP_SEP_A, SMOOTH_PX) and printed.
    """
    search_results = []
    for separation_A in separations_A:
        for smoothing_px in smoothings_px:
            SETTINGS.update(ATOMAP_SEP_A=separation_A, SMOOTH_PX=smoothing_px)
            n_missed = n_false = n_known = 0
            for image_id in image_ids:                                         # training images, never test images
                geometry, image = geometry_by_image[image_id], train_set["images"][image_id].astype(float)
                peaks_xy = starting_points(image, geometry["pixel_size_A"])
                partner = match_to_known(peaks_xy, geometry["positions_px"], geometry["pixel_size_A"])
                peak_is_real = np.zeros(len(peaks_xy), bool); peak_is_real[partner[partner >= 0]] = True
                n_missed += ((partner < 0) & geometry["scored"]).sum(); n_known += geometry["scored"].sum()
                n_false += (away_from_border(peaks_xy, image.shape, geometry["pixel_size_A"]) & ~peak_is_real).sum()
            search_results.append((n_missed + n_false, separation_A, smoothing_px, n_missed, n_false, n_known))
    best_total, best_separation_A, best_smoothing_px, best_missed, best_false, n_known = min(search_results, key=lambda result: result[0])
    SETTINGS.update(ATOMAP_SEP_A=best_separation_A, SMOOTH_PX=best_smoothing_px)
    print(f"Chosen on training images: separation {best_separation_A} Å, smoothing {best_smoothing_px} px "
          f"({best_missed} missed and {best_false} false of {n_known} columns)")
    return best_separation_A, best_smoothing_px


def run_rule_based_fits(eval_sets, test_ids, run_name):
    """
    Run Atomap (and Atomap + mpfit) on every test image of every evaluation
    set, once per fit in SETTINGS["RULE_BASED_FITS"]. Locks the settings
    first (config.lock_settings) [Doc §5 p.6 "Fixed settings"].

    Results are saved as coordinates_<run>_set<set>_atomap_<fit>.csv with a
    .txt stamp of the settings and images used, and reloaded next time if the
    stamp still matches. Change a setting and they are fitted again.

    Parameters
    ----------
    eval_sets : dict {set name: eval set}, each from scoring.make_eval_set
        (a dict with "name", "data" = the dataset, "found" = {method: {image: table}}).
    test_ids : array of test image numbers.
    run_name : str, used in the saved file names.

    Returns
    -------
    None. Fills eval_set["found"]["atomap"] and ["atomap + mpfit"] (the
    names in config.RULE_BASED_NAME) for every set.
    """
    lock_settings(run_name)                                                    # [Doc §5 p.6 "Fixed settings"]
    for set_name, eval_set in eval_sets.items():
        dataset, found_columns = eval_set["data"], eval_set["found"]
        for fit_method in SETTINGS["RULE_BASED_FITS"]:
            method = RULE_BASED_NAME[fit_method]
            saved_file = Path(f"coordinates_{run_name}_set{set_name}_atomap_{fit_method}.csv")
            stamp_settings = dict(SETTINGS, GAUSSIAN_FIT_METHOD=fit_method)   # the fit this file holds
            settings_stamp = json.dumps([stamp_settings[key] for key in FIT_KEYS] + ([SETTINGS[key] for key in SIM_KEYS] if set_name == "A" else [])
                                        + [len(test_ids), int(np.sum(test_ids))])
            stamp_file = saved_file.with_suffix(".txt")
            if saved_file.exists() and stamp_file.exists() and stamp_file.read_text() == settings_stamp:
                found_columns[method] = {image_id: table.drop(columns="image").reset_index(drop=True)
                                         for image_id, table in pd.read_csv(saved_file).groupby("image")}
                print(f"set {set_name}, {method}: loaded saved results from {saved_file}")
                continue
            found_columns[method], start_time = {}, time.time()
            for count, image_id in enumerate(test_ids, 1):
                found_columns[method][image_id] = run_atomap(dataset["images"][image_id], dataset["info"].pixel_size_A[image_id], fit_method)
                if count == 3:
                    print(f"set {set_name}, {method}: about {(time.time() - start_time) / 3 * len(test_ids) / 60:.1f} minutes for {len(test_ids)} images")
            pd.concat(found_columns[method], names=["image"]).reset_index("image").to_csv(saved_file, index=False)
            stamp_file.write_text(settings_stamp)
