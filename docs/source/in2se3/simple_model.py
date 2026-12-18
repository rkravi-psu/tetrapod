"""
Set A: the simple imaging model. [Notebook section 6b]

Document: §4 p.3, set A: "the same probe shape (the 200 kV probe intensity
convolved with the source size) is added at every atomic column, scaled by
the column intensity (incoherent, additive imaging)." It has overlap through
probe tails but no channelling or thermal diffuse scattering. §5 p.5: the
U-Net is trained ONLY on images like this, and the main comparison is made
on set B, which it has never seen.

The dataset gives only one kind of image, so set A is rendered here from the
same known positions:
1. Probe. An aberration-free 200 kV probe (Airy pattern of the convergence
   semi-angle) is convolved with a Gaussian source. The source size is chosen
   so that the whole probe has the FWHM drawn for that image. The Airy rings
   are the probe tails that pull outer Se toward In.
2. Image. One probe per known column, In scaled by the drawn In/Se ratio, Se
   by 1. Columns just outside the picture are included, because their tails
   reach in. Positions are exact (no pixel snapping), so tilt, stretch and
   shear of the dataset image are kept.
3. Noise (SIM_MATCH_NOISE). Shot noise at the level measured on the matching
   dataset image (none for the "clean" dose group), so set A and set B differ
   only in the physics.

The probe lookup is built the first time it is needed, from the SIM_KV and
SIM_CONVERGENCE_MRAD values at that moment, and rebuilt if they change.

Needs: numpy, pandas, scipy, and config.py, data.py.
"""
import time                                        # measures how long the rendering takes

import numpy as np
import pandas as pd
from scipy import ndimage, special                 # interpolation; Bessel J1 for the Airy probe

from in2se3.config import SETTINGS
from in2se3.data import known_columns

PROBE_GRID_STEP_A = 0.02                                                       # [Choice] grid for building the probe (Å)
PROBE_RADIUS_A = np.arange(0, 4.0, PROBE_GRID_STEP_A)                          # probe tails are followed out to 4 Å
SOURCE_SIZES_A = np.arange(0, 1.5, 0.02)                                       # lookup: source size -> whole-probe FWHM
SIM_ID_STEP = 1_000_000                                                        # rendering number c of image k gets the number k + c x SIM_ID_STEP
_PROBE_CACHE = {}                                                              # {(kV, mrad): probe tables}, filled by _probe_tables


def electron_wavelength_A(kilovolts):
    """
    Relativistic electron wavelength (Kirkland 2010):
        lambda = 12.2643 / sqrt(V (1 + 0.97845e-6 V))  Å, with V in volts.

    Parameters
    ----------
    kilovolts : float, accelerating voltage in kV.

    Returns
    -------
    float, wavelength in Å (0.0251 Å at 200 kV).
    """
    volts = kilovolts * 1e3
    return 12.2643 / np.sqrt(volts * (1 + 0.97845e-6 * volts))


def _probe_tables():
    """
    The Airy probe in Fourier space and the source-size lookup, for the
    current SETTINGS["SIM_KV"] and SETTINGS["SIM_CONVERGENCE_MRAD"]. Built
    once per pair of values and kept.

    Returns
    -------
    dict with keys
        airy_fft          : rfft2 of the aberration-free probe on a +/- 8 Å grid
        frequency_squared : k^2 on the same grid (1/Å^2)
        grid_size         : points per side of the grid
        lookup            : list of radial profiles, one per SOURCE_SIZES_A
        lookup_fwhm_A     : (len(SOURCE_SIZES_A),) whole-probe FWHM of each
    """
    key = (SETTINGS["SIM_KV"], SETTINGS["SIM_CONVERGENCE_MRAD"])
    if key not in _PROBE_CACHE:
        probe_grid_A = np.arange(-400, 400) * PROBE_GRID_STEP_A               # +/- 8 Å, so the FFT convolution doesn't wrap into the 4 Å kept
        probe_radius_grid_A = np.hypot(*np.meshgrid(probe_grid_A, probe_grid_A))
        v = np.maximum(2 * np.pi * SETTINGS["SIM_CONVERGENCE_MRAD"] / 1000 * probe_radius_grid_A / electron_wavelength_A(SETTINGS["SIM_KV"]), 1e-12)
        tables = dict(airy_fft=np.fft.rfft2(np.fft.ifftshift((2 * special.j1(v) / v) ** 2)),   # the aberration-free probe, in Fourier space
                      frequency_squared=np.add.outer(np.fft.fftfreq(len(probe_grid_A), PROBE_GRID_STEP_A) ** 2,
                                                     np.fft.rfftfreq(len(probe_grid_A), PROBE_GRID_STEP_A) ** 2),
                      grid_size=len(probe_grid_A))
        _PROBE_CACHE[key] = tables                                             # stored before the lookup, which calls probe_profile
        tables["lookup"] = [probe_profile(size_A) for size_A in SOURCE_SIZES_A]
        tables["lookup_fwhm_A"] = np.array([profile_fwhm_A(profile) for profile in tables["lookup"]])
        print(f"Airy probe alone: FWHM {tables['lookup_fwhm_A'][0]:.3f} Å at {SETTINGS['SIM_KV']} kV, {SETTINGS['SIM_CONVERGENCE_MRAD']} mrad")
    return _PROBE_CACHE[key]


def probe_profile(source_fwhm_A):
    """
    Radial intensity profile of the set-A probe: an aberration-free Airy
    probe convolved with a Gaussian source. [Doc §4 p.3 set A]

        Airy(r) = [2 J1(v) / v]^2,   v = 2 pi alpha r / lambda
    with alpha = SETTINGS["SIM_CONVERGENCE_MRAD"] / 1000 and lambda from
    electron_wavelength_A(SETTINGS["SIM_KV"]). The source is a Gaussian of
    FWHM source_fwhm_A, sigma = FWHM / 2.3548. The convolution is a product
    in Fourier space, with the Gaussian's transform exp(-2 pi^2 sigma^2 k^2).
    The profile is read along one axis (the probe is round).

    Parameters
    ----------
    source_fwhm_A : float, source size (FWHM) in Å.

    Returns
    -------
    (len(PROBE_RADIUS_A),) array, the profile at PROBE_RADIUS_A, peak = 1.
    """
    tables = _probe_tables()
    sigma_A = source_fwhm_A / 2.3548
    probe = np.fft.fftshift(np.fft.irfft2(tables["airy_fft"] * np.exp(-2 * np.pi ** 2 * sigma_A ** 2 * tables["frequency_squared"]),
                                          s=(tables["grid_size"], tables["grid_size"])))
    centre = tables["grid_size"] // 2
    profile = probe[centre, centre:centre + len(PROBE_RADIUS_A)]
    return profile / profile.max()


def profile_fwhm_A(profile):
    """Full width at half maximum (Å) of a radial profile from probe_profile (linear between the two grid points around 0.5)."""
    after = int(np.argmax(profile < 0.5))
    before = after - 1
    return 2 * (PROBE_RADIUS_A[before] + (profile[before] - 0.5) / (profile[before] - profile[after]) * PROBE_GRID_STEP_A)


def probe_for_fwhm(total_fwhm_A):
    """
    Probe profile whose total FWHM (probe + source) is total_fwhm_A, by
    linear interpolation between the two nearest source sizes in the lookup.

    Parameters
    ----------
    total_fwhm_A : float, wanted FWHM in Å (at least the Airy FWHM).

    Returns
    -------
    (len(PROBE_RADIUS_A),) array, radial profile with peak 1.
    """
    tables = _probe_tables()
    position = np.interp(total_fwhm_A, tables["lookup_fwhm_A"], np.arange(len(SOURCE_SIZES_A)))
    lower = int(np.floor(position)); upper = min(lower + 1, len(SOURCE_SIZES_A) - 1)
    weight = position - lower
    profile = (1 - weight) * tables["lookup"][lower] + weight * tables["lookup"][upper]
    return profile / profile.max()


def relative_noise(image, known_table):
    """
    Shot-noise level of one image, relative to the In column signal. [Choice]

        noise  = 1.4826 x median(|d - median(d)|) / sqrt(2),  d = differences of horizontally neighbouring pixels
        signal = mean image value at the known In columns - 5th percentile of the image
    For a smooth image (columns span many pixels) d holds almost only noise.

    Parameters
    ----------
    image : 2D array.
    known_table : DataFrame from data.known_columns.

    Returns
    -------
    float, noise / signal.
    """
    image = np.asarray(image, float)
    differences = np.diff(image, axis=1).ravel()
    noise = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2)
    in_columns = known_table[known_table.element == "In"]
    signal = ndimage.map_coordinates(image, [in_columns.y, in_columns.x], order=1).mean() - np.percentile(image, 5)
    return noise / signal if signal > 0 else 0.0


def render_simple_model(known_all, shape, pixel_size_A, probe_fwhm_A, in_se_ratio, noise_level, random_generator):
    """
    One set-A image: the same probe at every column, scaled by its
    intensity (incoherent, additive imaging). [Doc §4 p.3 set A]

        I(x, y) = sum_j w_j P(|r - r_j|),   w = in_se_ratio for In, 1 for Se
    then, if noise_level > 0, noise in two parts [Choice]:
    1. Poisson (shot) noise with N = 1 / noise_level^2 counts at an In
       column, so noise / signal is about noise_level there.
    2. Gaussian read noise, the same everywhere, just large enough that
       relative_noise() of the rendered image equals noise_level.
    Step 2 is needed because shot noise alone sits almost only on the
    columns: the image between them is near zero, so relative_noise (a
    median over all pixels) came out about 7x lower than on the dataset
    image it was meant to match (checked on the In2Se3 dataset, v6). The
    dataset's own noise has read and scan-row noise on top of shot noise
    (recipe.json: read_frac, row_frac), so it is everywhere too.

    Parameters
    ----------
    known_all : DataFrame of known columns (x, y in px, element), including
        columns just outside the picture.
    shape : (height, width).
    pixel_size_A : float.
    probe_fwhm_A : float, total probe FWHM.
    in_se_ratio : float.
    noise_level : float, relative noise (0 = noise-free).
    random_generator : numpy Generator.

    Returns
    -------
    2D float32 array.
    """
    profile = probe_for_fwhm(probe_fwhm_A)
    image = np.zeros(shape)
    reach_px = PROBE_RADIUS_A[-1] / pixel_size_A
    for x_centre, y_centre, element in known_all[["x", "y", "element"]].itertuples(index=False):
        x_low, x_high = int(max(0, np.floor(x_centre - reach_px))), int(min(shape[1], np.ceil(x_centre + reach_px) + 1))
        y_low, y_high = int(max(0, np.floor(y_centre - reach_px))), int(min(shape[0], np.ceil(y_centre + reach_px) + 1))
        if x_low >= x_high or y_low >= y_high:
            continue
        rows, cols = np.mgrid[y_low:y_high, x_low:x_high]
        distance_A = np.hypot(cols - x_centre, rows - y_centre) * pixel_size_A
        image[y_low:y_high, x_low:x_high] += (in_se_ratio if element == "In" else 1.0) * np.interp(distance_A, PROBE_RADIUS_A, profile, right=0.0)
    if noise_level > 0:
        counts_per_in_column = min(1 / noise_level ** 2, 1e7) / in_se_ratio
        image = random_generator.poisson(image * counts_per_in_column) / counts_per_in_column   # 1. shot noise
        in_inside = known_all[(known_all.element == "In") & known_all.x.between(0, shape[1] - 1) & known_all.y.between(0, shape[0] - 1)]
        signal = ndimage.map_coordinates(image, [in_inside.y, in_inside.x], order=1).mean() - np.percentile(image, 5)
        shot_level = relative_noise(image, in_inside)
        read_sd = np.sqrt(max(noise_level ** 2 - shot_level ** 2, 0.0)) * signal   # 2. read noise: shot^2 + read^2 = target^2
        image = image + random_generator.normal(0.0, read_sd, image.shape)
    return image.astype(np.float32)


def render_set(source, image_ids, copies, seed):
    """
    Render set-A versions of some images of a dataset, in the same layout
    as load_set, and register their known positions.

    Every rendering draws its own probe FWHM and In/Se ratio from the ranges
    in SETTINGS [Doc §5 p.5 "Diversity"]. Rendering 0 keeps the image number,
    so the set-A test images have the same numbers as set B.

    Parameters
    ----------
    source : dict, one dataset (gives positions, pixel size, shape
        and, with SIM_MATCH_NOISE, the noise level).
    image_ids : array of image numbers.
    copies : int, renderings per image.
    seed : int.

    Returns
    -------
    dict like data.load_set: images, info (plus probe_fwhm_A, in_se_ratio,
    noise_level), truth, recipe, known_by_image.
    """
    random_generator = np.random.default_rng(seed)
    images, info_rows, truth_tables = {}, [], []
    for copy in range(copies):
        for image_id in image_ids:
            new_id = int(image_id) + copy * SIM_ID_STEP
            known_all = source["known_by_image"][image_id]
            noise_level = 0.0
            if SETTINGS["SIM_MATCH_NOISE"] and source["info"].dose_group[image_id] != "clean":
                noise_level = relative_noise(source["images"][image_id], known_columns(source, image_id))
            probe_fwhm_A, in_se_ratio = random_generator.uniform(*SETTINGS["SIM_PROBE_FWHM_A"]), random_generator.uniform(*SETTINGS["SIM_IN_SE_RATIO"])
            images[new_id] = render_simple_model(known_all, source["images"][image_id].shape, source["info"].pixel_size_A[image_id],
                                                 probe_fwhm_A, in_se_ratio, noise_level, random_generator)
            info_rows.append(dict(image=new_id, pixel_size_A=source["info"].pixel_size_A[image_id], thickness_nm=source["info"].thickness_nm[image_id],
                                  dose_group=source["info"].dose_group[image_id], probe_fwhm_A=probe_fwhm_A, in_se_ratio=in_se_ratio, noise_level=noise_level))
            truth_tables.append(known_all.assign(image=new_id))
    truth = pd.concat(truth_tables, ignore_index=True)
    return dict(images=images, info=pd.DataFrame(info_rows).set_index("image").sort_index(),
                truth=truth, recipe=dict(kind="set A, simple imaging model"),
                known_by_image=dict(tuple(truth.groupby("image"))))             # known positions per image


def build_set_a(train_set, test_set, train_ids, validation_ids, test_ids):
    """
    Render everything set A needs: the U-Net's training renderings and the
    set-A versions of the test images. [Doc §4 p.3; §5 p.5 "Separation"]

    - Training: SETTINGS["SIM_COPIES"] renderings of every training and
      validation image, seed SIM_SEED.
    - Test: one rendering of every test image, seed SIM_SEED + 1 (different
      random values), with the SAME image numbers as set B, so every
      difference between A and B comes from the imaging physics.

    Parameters
    ----------
    train_set : dict, the dataset the training images come from.
    test_set : dict, the dataset's own test images (= set B).
    train_ids, validation_ids, test_ids : arrays of image numbers.

    Returns
    -------
    dict with keys
        sim_train_set : rendered dataset of the training + validation images
        sim_train_ids, sim_validation_ids : image numbers in sim_train_set
        set_a : rendered dataset of the test images (set A)
    """
    training = render_training_set(train_set, train_ids, validation_ids)
    return dict(**training, set_a=render_test_set(test_set, test_ids))


def render_training_set(train_set, train_ids, validation_ids):
    """
    The U-Net's set-A training renderings only: SETTINGS["SIM_COPIES"]
    renderings of every training and validation image, seed SIM_SEED.
    [Doc §5 p.5 "U-Net training data"] build_set_a calls this.

    Parameters
    ----------
    train_set : dict, the dataset the training images come from.
    train_ids, validation_ids : arrays of image numbers (never test images).

    Returns
    -------
    dict with keys
        sim_train_set : rendered dataset of the training + validation images
        sim_train_ids, sim_validation_ids : image numbers in sim_train_set
            (rendering c of image k is numbered k + c x SIM_ID_STEP, so
            rendering 0 keeps the dataset's number)
    """
    print("How the dataset was made (recipe.json):", {key: value for key, value in train_set["recipe"].items() if not isinstance(value, (list, dict)) or len(str(value)) < 80})
    start_time = time.time()
    sim_train_set = render_set(train_set, np.concatenate([train_ids, validation_ids]), SETTINGS["SIM_COPIES"], SETTINGS["SIM_SEED"])
    sim_train_ids = np.array([image_id + copy * SIM_ID_STEP for copy in range(SETTINGS["SIM_COPIES"]) for image_id in train_ids])
    sim_validation_ids = np.array([image_id + copy * SIM_ID_STEP for copy in range(SETTINGS["SIM_COPIES"]) for image_id in validation_ids])
    print(f"Set-A training renderings made in {time.time() - start_time:.0f} s: {len(sim_train_ids)} training and {len(sim_validation_ids)} validation images.")
    print("Probe FWHM drawn (Å):", sim_train_set["info"].probe_fwhm_A.describe()[["min", "50%", "max"]].round(3).to_dict(),
          "| In/Se ratio:", sim_train_set["info"].in_se_ratio.describe()[["min", "50%", "max"]].round(2).to_dict())
    return dict(sim_train_set=sim_train_set, sim_train_ids=sim_train_ids, sim_validation_ids=sim_validation_ids)


def render_test_set(test_set, test_ids):
    """
    Set A for scoring: one rendering of every test image, seed SIM_SEED + 1
    (different random values from the training renderings), with the SAME
    image numbers as set B, so every difference between A and B comes from
    the imaging physics. [Doc §4 p.3; §5 p.5 "Separation"] build_set_a
    calls this, so the result is identical to the pipeline's set A.

    Parameters
    ----------
    test_set : dict, the dataset's own test images (= set B).
    test_ids : array of test image numbers.

    Returns
    -------
    dict like data.load_set: the rendered test images (set A).
    """
    start_time = time.time()
    set_a = render_set(test_set, test_ids, 1, SETTINGS["SIM_SEED"] + 1)
    print(f"Set A test images rendered in {time.time() - start_time:.0f} s: {len(test_ids)} images (same numbers as set B).")
    return set_a



def column_shape(image, known_table, pixel_size_A, element, max_columns=40):
    """
    Typical width and height of one element's columns in one image, from a
    round 2D Gaussian plus a constant fitted at every known column. [Data]

        f(x, y) = a exp(-((x - x_c)^2 + (y - y_c)^2) / (2 s^2)) + c,
    in a square of +/- 0.7 Å around the known centre (x_c, y_c), which is
    held fixed; FWHM = 2.355 s.

    Parameters
    ----------
    image : 2D array.
    known_table : DataFrame from data.known_columns.
    pixel_size_A : float.
    element : "In" or "Se".
    max_columns : int, how many columns to fit (the median is kept).

    Returns
    -------
    fwhm_A : float, median fitted FWHM (Å). NaN if no fit worked.
    amplitude : float, median fitted height a above the constant.
    """
    from scipy.optimize import curve_fit                                       # least-squares fit, only needed here
    image, half_px, results = np.asarray(image, float), int(round(0.7 / pixel_size_A)), []
    for x_centre, y_centre in known_table.loc[known_table.element == element, ["x", "y"]].to_numpy()[:max_columns]:
        x_pixel, y_pixel = int(round(x_centre)), int(round(y_centre))
        if min(x_pixel, y_pixel) < half_px or x_pixel + half_px >= image.shape[1] or y_pixel + half_px >= image.shape[0]:
            continue                                                           # square cut by the border
        rows, cols = np.mgrid[y_pixel - half_px:y_pixel + half_px + 1, x_pixel - half_px:x_pixel + half_px + 1]
        values = image[rows, cols].ravel()
        model = lambda xy, height, sigma, constant: height * np.exp(-((xy[0] - x_centre) ** 2 + (xy[1] - y_centre) ** 2) / (2 * sigma ** 2)) + constant
        try:
            (height, sigma, _), _ = curve_fit(model, (cols.ravel(), rows.ravel()), values, p0=[np.ptp(values), 0.4 / pixel_size_A, values.min()], maxfev=2000)
        except (RuntimeError, ValueError):
            continue
        results.append((2.3548 * abs(sigma) * pixel_size_A, height))
    return tuple(np.median(np.array(results), axis=0)) if results else (np.nan, np.nan)


def image_appearance(dataset, image_ids):
    """
    How the images of a dataset look, one row per image: what set A must
    match. [Data]

    Columns
    -------
    fwhm_A     : column width, mean of the In and Se fits (column_shape)
    in_se_ratio: In height / Se height above the local constant
    floor      : 2nd percentile of the image smoothed by 1.5 px, divided by
                 the mean In column value (the background between columns)
    noise      : relative_noise
    thickness_nm, dose_group : from the header

    Parameters
    ----------
    dataset : dict, a dataset or a rendered set.
    image_ids : array of image numbers.

    Returns
    -------
    DataFrame indexed by image.
    """
    rows = []
    for image_id in image_ids:
        image, known = np.asarray(dataset["images"][image_id], float), known_columns(dataset, image_id)
        pixel_size_A = dataset["info"].pixel_size_A[image_id]
        (in_fwhm_A, in_height), (se_fwhm_A, se_height) = (column_shape(image, known, pixel_size_A, element) for element in ("In", "Se"))
        smoothed = ndimage.gaussian_filter(image, 1.5)
        in_value = ndimage.map_coordinates(smoothed, [known.y[known.element == "In"], known.x[known.element == "In"]], order=1).mean()
        rows.append(dict(image=image_id, fwhm_A=(in_fwhm_A + se_fwhm_A) / 2, in_se_ratio=in_height / se_height,
                         floor=np.percentile(smoothed, 2) / in_value, noise=relative_noise(image, known),
                         thickness_nm=dataset["info"].thickness_nm[image_id], dose_group=dataset["info"].dose_group[image_id]))
    return pd.DataFrame(rows).set_index("image")


def derive_simple_model_ranges(dataset, image_ids, max_images=200):
    """
    Set the random ranges of set A from the dataset's own TRAINING images,
    so the renderings cover the column widths and In/Se contrast the
    network will meet. [Doc §5 p.5 "Diversity"; the ranges are Data, not Choice]

    | Setting          | Rule                                                        |
    | SIM_PROBE_FWHM_A | 5th to 95th percentile of the fitted column FWHM            |
    | SIM_IN_SE_RATIO  | 5th to 95th percentile of the fitted In / Se column height  |

    The simple model keeps one probe for In and Se; only the ranges change.
    On the In2Se3 dataset the hand-picked FWHM range (0.6-1.0 Å) was too
    narrow: its columns are 1.0-1.5 Å wide (multislice spreading plus the
    dataset's blur, recipe.json blur_sigma_A 0.2-0.6 Å), so set-A columns
    were sharper and better separated than any set-B column. With
    SETTINGS["DERIVE_SIM_MODEL"] = False the values in config.py are kept.

    Parameters
    ----------
    dataset : dict, the training dataset.
    image_ids : training and validation image numbers (never test images).
    max_images : int, how many to measure (spread over image_ids).

    Returns
    -------
    DataFrame from image_appearance for the measured images.
    """
    image_ids = np.asarray(image_ids)
    measured = image_appearance(dataset, image_ids[np.linspace(0, len(image_ids) - 1, min(max_images, len(image_ids))).astype(int)])
    if not SETTINGS["DERIVE_SIM_MODEL"]:
        print("DERIVE_SIM_MODEL is False: the set-A ranges in config.py are kept.")
        return measured
    hand_picked = {key: SETTINGS[key] for key in ("SIM_PROBE_FWHM_A", "SIM_IN_SE_RATIO")}
    SETTINGS.update(SIM_PROBE_FWHM_A=tuple(round(float(value), 3) for value in measured.fwhm_A.quantile([0.05, 0.95])),
                    SIM_IN_SE_RATIO=tuple(round(float(value), 3) for value in measured.in_se_ratio.quantile([0.05, 0.95])))
    for key, value in hand_picked.items():
        print(f"{key}: {value} (config.py) -> {SETTINGS[key]} (measured on {len(measured)} training images)")
    return measured


def compare_appearance(set_a, set_b, image_ids):
    """
    Set A next to set B on the same images: column width, In/Se ratio,
    background floor and noise (image_appearance), median and 5th-95th
    percentiles. Width, ratio and noise should overlap. The floor is
    expected to stay higher in set B: the diffuse background of thick
    crystals (thermal diffuse scattering, channelling) is exactly what the
    simple model leaves out [Doc §4 p.3], so the U-Net input removes the
    floor instead (unet.normalize_01).

    Parameters
    ----------
    set_a, set_b : datasets with the same image numbers.
    image_ids : array of test image numbers (a few dozen is enough).

    Returns
    -------
    DataFrame, one row per measure, columns "set A" and "set B".
    """
    summaries = {}
    for name, dataset in (("set A", set_a), ("set B", set_b)):
        table = image_appearance(dataset, image_ids)
        summaries[name] = {measure: f"{table[measure].median():.3f} [{table[measure].quantile(0.05):.3f}, {table[measure].quantile(0.95):.3f}]"
                           for measure in ("fwhm_A", "in_se_ratio", "floor", "noise")}
    return pd.DataFrame(summaries)
