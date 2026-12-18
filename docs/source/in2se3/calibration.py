"""
Stage 1: calibration by FFT (Checkpoint 1). [Notebook section 6]

Document: §3 p.3 Stage 1: "measure the lattice spacing by FFT, and determine
the pixel size from the known lattice parameter." Checkpoint: "does the
FFT-measured lattice spacing agree with the known lattice parameter?"

Repeating layers give sharp FFT peaks; the layer angle says where to look.
Single images were stretched and sheared by up to about 2% on purpose, so
they SHOULD disagree by up to about 2%; the AVERAGE is the fair check. On
simulated data the true pixel size is in every header, so nothing later
depends on this step. On real data this is how you would calibrate the
pixel size.

Needs: numpy, pandas, scipy, and config.py.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize                # exact top of an FFT peak

from in2se3.config import LATTICE


def fft_repeat_spacings(image, pixel_size_A, along_unit, across_unit):
    """
    Measure the in-plane repeat and the quintuple-layer repeat of one image
    from its Fourier transform, in pixels. [Doc §3 p.3 Stage 1]

    The image (minus its mean) is multiplied by a 2D Hann window to avoid
    edge streaks. The Fourier amplitude at any exact spatial frequency
    k = (k_x, k_y) (cycles per pixel) is
        F(k) = | sum_(y,x) f(x, y) exp(-2 pi i (k_x x + k_y y)) |.
    Starting from the expected peaks (k_in = pixel_size / in-plane spacing
    along u; k_QL = pixel_size / QL repeat along c, orders 3-8), the exact
    peak top is found by Nelder-Mead maximisation of F. Spacing = 1 / |k|
    projected on the layer axes.

    Parameters
    ----------
    image : 2D array.
    pixel_size_A : float, Å per pixel (used only for the starting guesses).
    along_unit, across_unit : (2,) unit vectors from find_layer_axes.

    Returns
    -------
    in_plane_repeat_px, ql_repeat_px : float, spacings in pixels.
    """
    height, width = image.shape
    windowed = (image - image.mean()) * np.outer(np.hanning(height), np.hanning(width))
    row_numbers, column_numbers = np.arange(height), np.arange(width)
    fourier_amplitude = lambda k: abs(np.exp(-2j * np.pi * k[1] * row_numbers) @ windowed @ np.exp(-2j * np.pi * k[0] * column_numbers))

    def climb_to_peak(start_k):                                                # exact top of the nearest peak
        start_amplitude = fourier_amplitude(start_k)
        result = minimize(lambda step: -fourier_amplitude(start_k + step * 1e-3) / start_amplitude, [0, 0],
                          method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-9))
        return result.x * 1e-3 + start_k

    expected_in_plane, expected_ql = pixel_size_A / LATTICE["IN_PLANE_SPACING_A"], pixel_size_A / LATTICE["QL_REPEAT_A"]
    k_in_plane = climb_to_peak(max([expected_in_plane * scale * along_unit + offset * expected_ql * across_unit
                                    for scale in (0.98, 1, 1.02) for offset in np.arange(-6, 6.01, 0.1)], key=fourier_amplitude))
    k_ql = climb_to_peak(max([order * scale * expected_ql * across_unit for order in range(3, 9) for scale in (0.98, 1, 1.02)], key=fourier_amplitude))
    ql_order = round(np.hypot(*k_ql) / expected_ql)                            # which multiple of the basic repeat it is
    return 1 / abs(k_in_plane @ along_unit), ql_order / np.hypot(*k_ql)


def calibrate(dataset, geometry_by_image, max_images=200):
    """
    Pixel size found by FFT on up to max_images known-geometry images,
    compared with the true pixel size in the headers. [Doc §3 p.3 Stage 1]

    For every image: pixel size found / true pixel size =
        known spacing / (FFT spacing in px x true pixel size),
    for the in-plane repeat and the quintuple-layer repeat.

    Parameters
    ----------
    dataset : dict, the training dataset.
    geometry_by_image : dict from structure.known_geometry_by_image (gives
        the layer axes; never the test images).
    max_images : int, how many images to measure (the FFT search is slow).

    Returns
    -------
    DataFrame, one row per repeat ("in-plane", "quintuple layer"): pixel size
    found (Å), average difference (%), spread between images (%).
    Also prints Checkpoint 1.
    """
    calibration_rows = []
    for image_id in list(geometry_by_image)[:max_images]:                     # none of them test images
        geometry = geometry_by_image[image_id]
        in_plane_px, ql_px = fft_repeat_spacings(dataset["images"][image_id], geometry["pixel_size_A"], geometry["along_unit"], geometry["across_unit"])
        calibration_rows.append({"in-plane": LATTICE["IN_PLANE_SPACING_A"] / in_plane_px / geometry["pixel_size_A"],
                                 "quintuple layer": LATTICE["QL_REPEAT_A"] / ql_px / geometry["pixel_size_A"]})   # pixel size found / true pixel size
    calibration = pd.DataFrame(calibration_rows)
    calibration_summary = pd.DataFrame({name: {"pixel size found (Å)": ratio.median() * dataset["info"].pixel_size_A.median(),
                                               "average difference (%)": (ratio.median() - 1) * 100,
                                               "spread between images (%)": (ratio.quantile(0.84) - ratio.quantile(0.16)) * 50}
                                        for name, ratio in calibration.items()}).T
    print(f"CHECKPOINT 1: on average, the FFT spacings agree with the known lattice to within {calibration_summary['average difference (%)'].abs().max():.2f}%.")
    return calibration_summary.round(4)
