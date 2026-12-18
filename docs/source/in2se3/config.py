"""
Settings shared by every part of the pipeline. [Doc §5 p.6 "Fixed settings"]

Every setting lives in one dictionary, SETTINGS. Every module imports this
same dictionary, so a change made anywhere, for example

    from in2se3.config import SETTINGS
    SETTINGS["MIN_LINE"] = 3

is seen by every function in every module. Change a value inside SETTINGS,
never by creating a new variable with the same name.

How to read the comments
------------------------
[Doc §5 p.5 "Input"] : the value comes from section 5, page 5 of the
                       challenge document.
[Data]               : the value comes from the dataset's own files.
[Choice]             : neither says, so it was decided here.

Needs: Python standard library only (pandas only for show()).
"""
import json                                        # saves the fixed settings
from pathlib import Path                           # file paths for any operating system

SETTINGS = dict(
    # --- Dividing the images ---
    N_TEST=200,                     # [Choice] images kept back for the final scores, never used for training
    VAL_FRACTION=0.20,              # [Doc §5 p.5 "Scale"] 80% training, 20% validation
    SPLIT_SEED=0,                   # [Choice] makes the random division repeatable

    # --- Geometry ---
    DERIVE_GEOMETRY=True,           # [Choice] True = structure.derive_geometry_thresholds replaces the next three values with ones measured on the known layers of the training images
    LAYER_BREAK_A=0.6,              # [Choice] a height jump larger than this (Å) starts a new atomic layer. Derived: 0.45 x the smallest spacing inside a QL
    GAP_MIN_A=2.35,                 # [Choice] layer spacings above this count as a vdW gap. Derived: halfway between the largest spacing inside a QL and the smallest gap
    GAP_MAX_A=3.6,                  # [Choice] a wider spacing means a whole layer was missed. Derived: the largest gap + half the smallest spacing inside a QL
    MIN_LINE=4,                     # [Choice] a layer needs at least this many atoms before a line is fitted through it
    EDGE_A=1.5,                     # [Choice] columns closer than this to the border are cut off, so they are not scored

    # --- Atomap: starting points [Doc §5 p.4, atomap row] ---
    SMOOTH_PX=1.5,                  # [Choice] Gaussian smoothing (px), used ONLY to find starting points. atomap_finder.search_starting_settings tunes it on training images
    ATOMAP_SEP_A=0.6,               # "nearest-neighbor distance criterion" (Å). Tuned the same way
    ATOMAP_PERCENT_NN=0.40,         # "small circular region": 40% of the nearest-neighbour distance, Atomap's default

    # --- 2D Gaussian fit: every fit listed here is run and scored as its own method ---
    RULE_BASED_FITS=("atomap", "mpfit"),   # [Doc §5 p.4] "atomap" = Atomap's own fit (the document's baseline); "mpfit" = Mukherjee et al. 2020 [Choice, an addition]
    GAUSSIAN_FIT_METHOD="mpfit",    # the fit used when none is named, and the one shown in the step-by-step walkthrough
    MPFIT_PEAK_RUNS=1,              # [Doc §5 p.4] "a 2D Gaussian": one Gaussian per column (also the labmate's tested default with a background)
    MPFIT_WINDOW_FRACTION=0.35,     # [Choice] fit-window half-size as a fraction of the median column spacing
    MPFIT_CUT_POINT=2 / 3,          # [Choice] Gaussian centres within this fraction of the spacing count toward the position
    MPFIT_TOLERANCE=0.001,          # [Choice] ftol and xtol of the least-squares fit
    MPFIT_MAX_EVALUATIONS=1000,     # [Choice] maximum function evaluations per Gaussian fit
    MPFIT_FIT_BACKGROUND=True,      # [Doc §5 p.4] "2D Gaussian plus constant background"

    # --- U-Net: [Doc §5 p.5 "U-Net implementation"] ---
    CLASSES=("background", "In", "Se"),   # "Task definition": three classes, numbered 0, 1, 2
    DISK_A=0.4,                     # "Ground-truth labels": disks of radius about 0.4 Å
    LEARNING_RATE=1e-3,             # "Loss function and optimization": Adam, 1e-3
    THRESHOLD=0.5,                  # "Output -> coordinates": threshold 0.5
    PATCH_PX=256,                   # "Input": 256 x 256 px patches, intensities normalised to 0-1. Larger training images are cropped at random positions ("Augmentation")
    TILE_OVERLAP_PX=64,             # "Input": larger images are split into overlapping patches for prediction and stitched. The overlap is [Choice]
    BATCH=16,                       # [Choice] images per training step. Lower it if memory runs out
    PATIENCE=5,                     # [Choice] stop after this many passes without a lower validation loss
    MAX_EPOCHS=100,                 # [Choice] safety limit on the number of passes
    SEEDS=(1, 2, 3),                # [Choice] one U-Net per number, so the effect of training luck can be seen [Doc §5 p.6 "Statistics"]
    UNET_TRAIN_ON="simple model",   # "U-Net training data": train ONLY on set-A-style images. "dataset" = train on the dataset's own images (v4), for comparison
    UNET_CHECK_ON_DATASET=True,     # [Choice] also train a CHECK network on the dataset's own (set-B-style) training images, scored as "U-Net B-trained <seed>". If it does well on set B, a set-A U-Net's loss on B comes from its training images, not from the network
    UNET_CHECK_SEEDS=(1,),          # [Choice] seeds of the check networks
    NORMALIZE_PERCENTILES=(1, 99),  # [Data] U-Net input: these percentiles of the image go to 0 and 1, as the dataset was scaled (recipe.json)
    NORMALIZE_SMOOTH_PX=1.0,        # [Choice] the percentiles are read from a copy smoothed by this much (px), so one noisy pixel can't set them

    # --- Set A, the simple imaging model: [Doc §4 p.3 set A; §5 p.5 "U-Net training data"] ---
    SIM_KV=200,                     # "the 200 kV probe intensity convolved with the source size"
    SIM_CONVERGENCE_MRAD=25.0,      # [Choice] probe semi-angle of an aberration-free probe. Its Airy rings are the "probe tails" of the document
    DERIVE_SIM_MODEL=True,          # [Choice] True = simple_model.derive_simple_model_ranges replaces the next two ranges with ones measured on the training images
    SIM_PROBE_FWHM_A=(0.6, 1.0),    # "Diversity": probe size including source size, drawn at random for every image. Derived: 5th-95th percentile of the fitted column FWHM
    SIM_IN_SE_RATIO=(1.4, 2.6),     # "Diversity": In/Se column intensity ratio, drawn at random. Range [Choice] around (49/34)^1.7 = 1.9 (Pennycook & Jesson). Derived: 5th-95th percentile of the fitted In/Se height ratio
    SIM_COPIES=3,                   # "Scale": renderings per training/validation image, 3 x 800 = 2,400 patches (80/20), about the document's 2,000
    SIM_MATCH_NOISE=True,           # [Choice] add shot + read noise at the level measured on the matching dataset image, so A and B differ only in the physics
    SIM_SEED=7,                     # [Choice] random draws for the training renderings. Test renderings use SIM_SEED + 1 ("Separation": different random values)

    # --- Scoring: [Doc §5 p.6 "Conditions for a fair comparison"] ---
    MATCH_A=0.5,                    # "Shared processing": match to the known positions within 0.5 Å
    CONFIDENCE=0.95,                # "Statistics" asks for confidence intervals. The 95% level is [Choice]
)
QUICK_TEST_SETTINGS = dict(N_TEST=24, PATIENCE=2, MAX_EPOCHS=10, BATCH=8, SEEDS=(1,), SIM_COPIES=1)   # smaller sizes for a quick trial. NOT for results

RULE_BASED_NAME = {"atomap": "atomap", "mpfit": "atomap + mpfit"}   # method name of each rule-based fit in every table
LAYER_NAMES = ("L1", "L2", "L3", "L4", "L5")       # the five layers of a QL, named as in labels.csv [Data]
SPACING_NAMES = ("L1-L2", "L2-L3", "L3-L4", "L4-L5")   # the four spacings inside a QL, always kept separate
KINDS = ("in-plane", "out-of-plane", "vdW gap")    # the three distance types [Doc §2 p.2 table]
KIND_COLOR = {"in-plane": "cyan", "out-of-plane": "magenta", "vdW gap": "orange"}   # anything else = doubtful (red)
LAYER_COLOR = dict(zip(LAYER_NAMES, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))   # one colour per layer, the same in every figure
METHOD_COLORS = ("#eb6834", "#4a3aa7", "#2a78d6", "#1baf7a", "#eda100", "#e87ba4")   # one colour per method, in the order of the methods

# Known lattice, read by the geometry code. [Data] Defaults are the dataset's
# simulated cell; set_lattice_from_recipe replaces them with recipe.json's values.
LATTICE = dict(IN_PLANE_SPACING_A=6.893285 / 2,   # two columns per cell along the layers
               QL_REPEAT_A=27.23676 / 3)          # three quintuple layers per cell along c


def use_quick_test():
    """
    Switch SETTINGS to the small sizes of a quick trial (QUICK_TEST_SETTINGS).

    Use it only to check that the whole pipeline runs. NOT for results.

    Returns
    -------
    None. Updates SETTINGS in place.
    """
    SETTINGS.update(QUICK_TEST_SETTINGS)


def set_lattice_from_recipe(recipe):
    """
    Set the known in-plane spacing and quintuple-layer repeat from the
    simulated cell in recipe.json. [Data]

        in-plane spacing = cell_a / 2   (two columns per cell along the layers)
        QL repeat        = cell_c / 3   (three quintuple layers per cell along c)

    Parameters
    ----------
    recipe : dict from recipe.json. Uses "source_cell_A" = (a, c) in Å; the
        defaults (6.893285, 27.23676) are used if it is missing.

    Returns
    -------
    None. Updates LATTICE in place and prints the values.
    """
    recipe_cell_A = recipe.get("source_cell_A", (6.893285, 27.23676))   # [Data] size of the simulated cell (Å)
    LATTICE.update(IN_PLANE_SPACING_A=recipe_cell_A[0] / 2, QL_REPEAT_A=recipe_cell_A[1] / 3)
    print(f"Known in-plane spacing {LATTICE['IN_PLANE_SPACING_A']:.3f} Å, quintuple-layer repeat {LATTICE['QL_REPEAT_A']:.3f} Å")


def lock_settings(run_name):
    """
    Save the settings the first time the test images are used, and warn if
    they change afterwards.

    [Doc §5 p.6 "Fixed settings"]: the settings must be fixed before the
    evaluation images are examined. This function cannot stop you changing a
    setting, but it records the first version and tells you if the current
    one differs, so the change can be reported.

    Parameters
    ----------
    run_name : str
        Name of the dataset run. The settings are stored in
        fixed_settings_<run_name>.json in the working folder.

    Returns
    -------
    None. Prints either a confirmation or a warning listing the changed keys.
    """
    settings_file = Path(f"fixed_settings_{run_name}.json")
    current_settings = json.loads(json.dumps(SETTINGS))   # the form JSON stores (tuples become lists)
    if not settings_file.exists():                         # first use: record them
        settings_file.write_text(json.dumps(current_settings, indent=1))
        print(f"Settings fixed in {settings_file} before the test images are examined.")
        return
    first_settings = json.loads(settings_file.read_text())
    changed_keys = [key for key in current_settings
                    if key in first_settings and current_settings[key] != first_settings[key]]   # keys added in a newer version don't count
    print(f"WARNING: {changed_keys} changed since the test images were first examined. Say so if you report these results."
          if changed_keys else f"Settings unchanged since they were fixed in {settings_file}.")


def plain(value):
    """
    The same value made of plain Python types only (numpy numbers and arrays
    become float, int and list; dicts, lists and tuples are converted inside).

    torch.load(..., weights_only=True), PyTorch's safe loader, accepts only
    plain types, so everything stored next to the U-Net weights goes
    through this first.

    Parameters
    ----------
    value : anything built from dicts, lists, tuples, numbers, strings,
        numpy values and pandas objects.

    Returns
    -------
    The converted value. Tuples stay tuples.
    """
    if isinstance(value, str):
        return str(value)                                                      # str subclasses (e.g. torch's TorchVersion) become plain str
    if isinstance(value, dict):
        return {plain(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(plain(item) for item in value)
    if hasattr(value, "to_dict"):                                              # pandas Series / DataFrame
        return plain(value.to_dict(orient="list") if hasattr(value, "columns") else value.to_dict())
    if hasattr(value, "tolist"):                                               # numpy arrays and numpy numbers
        return plain(value.tolist())
    return value


def settings_snapshot():
    """
    A copy of SETTINGS in plain Python types (see plain), e.g. to store
    with a trained U-Net so a later notebook can use exactly the same
    settings.

    Returns
    -------
    dict.
    """
    return plain(dict(SETTINGS))


def restore_settings(saved_settings, skip=()):
    """
    Put saved settings back into SETTINGS, e.g. those stored with a trained
    U-Net (unet.save_model), so the images are divided, rendered, scaled and
    thresholded exactly as when the network was trained.

    Parameters
    ----------
    saved_settings : dict from settings_snapshot.
    skip : keys to leave as they are now (for example the rule-based fit
        settings that a later notebook chooses itself).

    Returns
    -------
    list of str, the keys whose value changed (also printed). Keys that
    exist only in the saved copy are ignored.
    """
    changed_keys = []
    for key, value in saved_settings.items():
        if key in SETTINGS and key not in skip:
            value = tuple(value) if isinstance(SETTINGS[key], tuple) else value   # tuples may come back as lists
            if value != SETTINGS[key]:
                changed_keys.append(key)
            SETTINGS[key] = value
    print(f"Restored the saved settings; changed from config.py: {changed_keys}" if changed_keys
          else "Restored the saved settings; they equal config.py.")
    return changed_keys


def show(table):
    """
    Show a table: as a rich table inside Jupyter, as plain text elsewhere.

    The notebook used display(), which exists only inside Jupyter/IPython,
    so the modules call this instead and also run with plain `python`.

    Parameters
    ----------
    table : DataFrame (or anything printable).

    Returns
    -------
    None.
    """
    try:
        from IPython import get_ipython
        if get_ipython() is not None:                  # inside Jupyter or IPython
            from IPython.display import display
            display(table)
            return
    except ImportError:
        pass
    print(table.to_string() if hasattr(table, "to_string") else table)
