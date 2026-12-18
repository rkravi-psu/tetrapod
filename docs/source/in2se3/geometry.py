"""
Shared code: layer angle, layer steps, pairs, matching. [Notebook section 4]

Document: §5 p.6 "Shared processing": "distance calculation (with layer
spacing defined along the c-axis) and matching to ground truth (within
0.5 Å) use the same code." Every method goes through exactly these
functions, so any difference between methods comes from the atom positions
alone.

How tilted layers are handled. The picture is never rotated, because
interpolation would blur the pixels and shift the atoms. The coordinates
are rotated instead:
1. Likely angles from spacing. Neighbouring columns in a layer are about
   3.45 Å apart. The directions between columns at that distance are counted
   and the five most common kept.
2. Choose by brightness. Every layer holds one element, so in the right
   direction each row is evenly bright (In) or evenly dim (Se).
3. Refine with one straight-line fit through all layers together.
4. Rotate the coordinates so that u runs along the layers (in-plane) and c
   across them (the c-axis).

Three checks before a step is called a vdW gap
    Size      : is the spacing between GAP_MIN_A and GAP_MAX_A?   catches ordinary out-of-plane spacings
    Intensity : are the layers on BOTH sides dim (Se)?            catches a gap next to an In layer
    Lanes     : does every complete lane between two gaps have
                exactly five layers?                              catches a missed or extra layer
Anything that fails is called "doubtful" and left out of the results.

Two ways to measure the same spacing. Atom to atom: from each atom to its
closest partner in the next layer, along c only. Line to line: the distance
between best-fit lines through neighbouring layers. All lines in an image
share one angle, so the best-fit line of a layer is simply the mean height of
its atoms along c, and neighbouring lines are parallel.

Needs: numpy, pandas, scipy, scikit-image, and config.py, data.py.
"""
import numpy as np
import pandas as pd
from scipy import ndimage                          # smoothing (box mean) and interpolation
from scipy.spatial import cKDTree                  # fast nearest-neighbour search
from skimage.filters import threshold_otsu         # splits bright In from dim Se

from in2se3.config import SETTINGS, LATTICE, LAYER_NAMES, SPACING_NAMES
from in2se3.data import known_columns


def column_brightness(image, positions_px):
    """
    Mean brightness of a 5 x 5 pixel area around every column, read from the
    ORIGINAL image.

    In HAADF-STEM the intensity of a column rises steeply with atomic number
    Z (roughly Z^n with n about 1.6-2; Pennycook & Jesson 1990), so In
    (Z = 49) columns are much brighter than Se (Z = 34). This number is what
    separates the two elements and checks that every layer holds one element.

    Parameters
    ----------
    image : 2D array
        The image, not smoothed.
    positions_px : (N, 2) array
        Column positions as (x, y) in pixels; may be sub-pixel.

    Returns
    -------
    (N,) array : mean of the 5 x 5 box around each position, interpolated
        linearly between pixels.
    """
    box_mean_image = ndimage.uniform_filter(np.asarray(image, float), 5)      # every pixel -> mean of its 5 x 5 box
    return ndimage.map_coordinates(box_mean_image, [positions_px[:, 1], positions_px[:, 0]], order=1, mode="nearest")


def split_into_layers(positions_px, pixel_size_A, angle_deg):
    """
    Group columns into layers (rows) for one trial layer direction.

    The direction along the layers is
        u = (cos(angle), sin(angle))
    and the direction across them (the c-axis) is
        c = (-sin(angle), cos(angle)).
    Every position p (px) gets the coordinates
        along_A  = (p . u) * pixel_size_A
        across_A = (p . c) * pixel_size_A.
    Sorted by across_A, a jump larger than SETTINGS["LAYER_BREAK_A"]
    between neighbours starts a new layer.

    Parameters
    ----------
    positions_px : (N, 2) array of (x, y) in pixels.
    pixel_size_A : float, Å per pixel.
    angle_deg : float, trial direction of the layers in degrees.

    Returns
    -------
    along_unit : (2,) unit vector along the layers (u).
    across_unit : (2,) unit vector across the layers (c).
    along_A : (N,) coordinate along the layers in Å.
    across_A : (N,) coordinate across the layers in Å.
    layer_index : (N,) int, layer number of each column, counted along c from 0.
    """
    angle_rad = np.radians(angle_deg)
    along_unit = np.array([np.cos(angle_rad), np.sin(angle_rad)])
    across_unit = np.array([-np.sin(angle_rad), np.cos(angle_rad)])
    along_A, across_A = positions_px @ along_unit * pixel_size_A, positions_px @ across_unit * pixel_size_A
    order_across = np.argsort(across_A)
    layer_index = np.zeros(len(positions_px), int)
    layer_index[order_across] = np.r_[0, np.cumsum(np.diff(across_A[order_across]) > SETTINGS["LAYER_BREAK_A"])]
    return along_unit, across_unit, along_A, across_A, layer_index


def brightness_mixing(brightness, layer_index):
    """
    How mixed the brightness is inside the layers. [Choice]

    Ratio of the brightness variance left inside layers to the total variance:
        mixing = [ sum_i (b_i - mean of b in its layer)^2 / (N - n_layers) ] / var(b)
    Near 0: every layer is one element (the direction is right).
    Near 1: In and Se are mixed inside the rows (the direction is wrong).

    Parameters
    ----------
    brightness : (N,) array from column_brightness.
    layer_index : (N,) int array from split_into_layers.

    Returns
    -------
    float. 1.0 if there are too few columns to compare.
    """
    columns_per_layer = np.bincount(layer_index)
    degrees_of_freedom = len(brightness) - len(columns_per_layer)
    if degrees_of_freedom < 3 or brightness.var() == 0:
        return 1.0
    layer_mean = (np.bincount(layer_index, brightness) / columns_per_layer)[layer_index]
    return ((brightness - layer_mean) ** 2).sum() / degrees_of_freedom / brightness.var()


def find_layer_axes(positions_px, pixel_size_A, brightness):
    """
    Find the layer direction of one image from the column positions and
    their brightness. Spacing proposes directions; brightness chooses.

    Steps
    -----
    1. All pairs of columns between 0.92 and 1.08 times the known in-plane
       spacing give candidate directions (angles 0-180 degrees).
    2. A vote over 0.5-degree steps (within 3 degrees) keeps up to five
       well-separated candidate directions.
    3. The candidate with the lowest brightness_mixing wins, because in the
       true layer direction every row is one element.
    4. The angle is refined three times by a least-squares line fit through
       all layers at once. With positions relative to their own layer mean,
           tilt = arctan( sum(d_along * d_across) / sum(d_along^2) )
       is the residual tilt that is added to the angle.

    Parameters
    ----------
    positions_px : (N, 2) array of (x, y) in pixels.
    pixel_size_A : float, Å per pixel.
    brightness : (N,) array from column_brightness.

    Returns
    -------
    along_unit : (2,) unit vector along the layers (u).
    across_unit : (2,) unit vector across the layers (c).
    layer_index : (N,) int, layer number of each column along c.
    """
    first, second = cKDTree(positions_px).query_pairs(1.08 * LATTICE["IN_PLANE_SPACING_A"] / pixel_size_A, output_type="ndarray").T
    pair_vectors_A = (positions_px[second] - positions_px[first]) * pixel_size_A
    pair_vectors_A = pair_vectors_A[np.hypot(*pair_vectors_A.T) > 0.92 * LATTICE["IN_PLANE_SPACING_A"]]   # about the right length
    pair_angles_deg = np.degrees(np.arctan2(pair_vectors_A[:, 1], pair_vectors_A[:, 0])) % 180
    signed_difference = lambda direction: (pair_angles_deg - direction + 90) % 180 - 90   # angle from each pair to a direction
    trial_angles = np.arange(0, 180, 0.5)
    votes = np.array([(np.abs(signed_difference(angle)) < 3).sum() for angle in trial_angles])
    candidate_angles = []
    for _ in range(5):                                                         # up to five clearly different directions
        if votes.max() == 0:
            break
        best_trial = trial_angles[votes.argmax()]
        close = np.abs(signed_difference(best_trial)) < 3
        candidate_angles.append(best_trial + np.median(signed_difference(best_trial)[close]))   # centre it on its group
        votes[np.abs((trial_angles - best_trial + 90) % 180 - 90) <= 8] = 0   # remove it so the next one differs
    best_angle = (min(candidate_angles, key=lambda angle: brightness_mixing(brightness, split_into_layers(positions_px, pixel_size_A, angle)[4]))
                  if candidate_angles else 0.0)                                # brightness decides
    for _ in range(3):                                                         # refine with a shared line fit
        along_unit, across_unit, along_A, across_A, layer_index = split_into_layers(positions_px, pixel_size_A, best_angle)
        columns_per_layer = np.bincount(layer_index)
        along_from_layer_mean = along_A - (np.bincount(layer_index, along_A) / columns_per_layer)[layer_index]
        across_from_layer_mean = across_A - (np.bincount(layer_index, across_A) / columns_per_layer)[layer_index]
        best_angle += np.degrees(np.arctan((along_from_layer_mean * across_from_layer_mean).sum() / (along_from_layer_mean ** 2).sum()))
    return along_unit, across_unit, layer_index


def layer_steps(positions_px, pixel_size_A, brightness, run_checks=True):
    """
    List every step from one layer to the next, with its line-to-line
    distance and the three vdW-gap checks. Uses only the given positions,
    never the known ones or the layer names.

    Line-to-line distance. With one shared layer angle, the least-squares
    line through layer r is horizontal in the rotated frame at
        height_r = mean(across_A of the columns in layer r),
    so the distance between neighbouring lines is
        line_to_line_A[r] = height_(r+1) - height_r,
    measured exactly perpendicular to the layers.

    Checks (all three must pass for a "vdW gap")
    ------
    size      : GAP_MIN_A < line_to_line_A < GAP_MAX_A
    intensity : both layers are dim (Se), using the Otsu threshold of the
                brightness (Otsu 1979)
    lanes     : every complete lane (a stack between two gaps) has exactly
                five layers; lanes cut by the image edge may have fewer.
    Inside a lane, neighbouring layers must alternate In/Se; a step that
    does not is "doubtful out-of-plane".

    Parameters
    ----------
    positions_px : (N, 2) array of (x, y) in pixels.
    pixel_size_A : float, Å per pixel.
    brightness : (N,) array from column_brightness.
    run_checks : bool
        False = classify by size only. Used for the known positions, whose
        layers come from labels.csv.

    Returns
    -------
    steps : DataFrame, one row per pair of neighbouring layers r -> r+1:
        line_to_line_A (Å), atoms_in_smaller_layer, passes_size,
        passes_intensity, passes_lanes, kind ("out-of-plane", "vdW gap",
        "doubtful gap", "doubtful out-of-plane" or "layer missing").
    axes : tuple (along_unit, across_unit, layer_index) from find_layer_axes.
    complete_lane_sizes : list of int, layers in every complete lane.
    """
    along_unit, across_unit, layer_index = find_layer_axes(positions_px, pixel_size_A, brightness)
    columns_per_layer = np.bincount(layer_index)
    layer_height_A = np.bincount(layer_index, positions_px @ across_unit * pixel_size_A) / columns_per_layer
    line_to_line_A = np.diff(layer_height_A)
    layer_is_bright = np.array([np.median(brightness[layer_index == layer]) for layer in range(len(columns_per_layer))]) > threshold_otsu(brightness)

    passes_size = (line_to_line_A > SETTINGS["GAP_MIN_A"]) & (line_to_line_A < SETTINGS["GAP_MAX_A"])   # CHECK 1, size
    passes_intensity = ~layer_is_bright[:-1] & ~layer_is_bright[1:]          # CHECK 2, Se on both sides
    element_switches = layer_is_bright[:-1] != layer_is_bright[1:]           # inside a lane, In and Se must alternate

    wide_steps = np.where(line_to_line_A > SETTINGS["GAP_MIN_A"])[0]         # CHECK 3, every wide step ends a lane
    lane_first, lane_last = np.r_[0, wide_steps + 1], np.r_[wide_steps, len(columns_per_layer) - 1]
    layers_per_lane = lane_last - lane_first + 1
    lane_is_complete = np.r_[False, np.ones(max(len(layers_per_lane) - 2, 0), bool), False][:len(layers_per_lane)]   # first and last lanes are cut by the edge
    lane_is_right = np.where(lane_is_complete, layers_per_lane == 5, layers_per_lane <= 5)
    passes_lanes = np.ones(len(line_to_line_A), bool)
    passes_lanes[wide_steps] = lane_is_right[:-1] & lane_is_right[1:]       # a gap is trusted only if both lanes are right

    kind = np.where(line_to_line_A >= SETTINGS["GAP_MAX_A"], "layer missing",
                    np.where(passes_size, "vdW gap", "out-of-plane")).astype(object)   # first answer, from size alone
    if run_checks:
        kind[passes_size & ~(passes_intensity & passes_lanes)] = "doubtful gap"
        kind[(line_to_line_A <= SETTINGS["GAP_MIN_A"]) & ~element_switches] = "doubtful out-of-plane"
    steps = pd.DataFrame({"line_to_line_A": line_to_line_A,
                          "atoms_in_smaller_layer": np.minimum(columns_per_layer[:-1], columns_per_layer[1:]),
                          "passes_size": passes_size, "passes_intensity": passes_intensity,
                          "passes_lanes": passes_lanes, "kind": kind})
    return steps, (along_unit, across_unit, layer_index), layers_per_lane[lane_is_complete].tolist()


def find_pairs(positions_px, pixel_size_A, brightness, run_checks=True):
    """
    List all nearest-neighbour pairs and their atom-to-atom distances.
    [Doc §3 p.3 Stage 3]

    In-plane pairs: neighbouring columns in the same layer, closer than
    1.5 x the known in-plane spacing along the layer (otherwise a column is
    missing in between). Their distance is the straight line
        distance_A = |p_b - p_a| * pixel_size_A.
    Across-layer pairs: every column of layer r with the column of layer
    r+1 closest to it sideways (within 0.5 x the in-plane spacing). Their
    distance is measured along c only [Doc §5 p.6]:
        distance_A = across_A(b) - across_A(a),
    so a sideways offset between the two atoms does not count. Each pair
    takes the kind of its layer step from layer_steps, so doubtful steps
    never mix with real ones.

    Parameters
    ----------
    positions_px : (N, 2) array of (x, y) in pixels.
    pixel_size_A : float, Å per pixel.
    brightness : (N,) array from column_brightness.
    run_checks : bool, passed to layer_steps.

    Returns
    -------
    DataFrame with columns
        column_a, column_b : int, rows of the two columns in positions_px
                             (column_b is further along c for across-layer pairs)
        kind : "in-plane", "out-of-plane", "vdW gap" or a doubtful kind
        distance_A : float, distance in Å
    """
    empty = pd.DataFrame({"column_a": [], "column_b": [], "kind": [], "distance_A": []}).astype({"column_a": int, "column_b": int, "kind": str})
    if len(positions_px) < 10:
        return empty                                                           # too few columns to find layers
    steps, (along_unit, across_unit, layer_index), _ = layer_steps(positions_px, pixel_size_A, brightness, run_checks)
    along_A, across_A = positions_px @ along_unit * pixel_size_A, positions_px @ across_unit * pixel_size_A
    columns_in_layer = [members[np.argsort(along_A[members])] for members in (np.where(layer_index == layer)[0] for layer in range(layer_index.max() + 1))]
    pair_rows = []
    for layer, members in enumerate(columns_in_layer):
        for column_a, column_b in zip(members[:-1], members[1:]):             # neighbours in the same layer
            if along_A[column_b] - along_A[column_a] < 1.5 * LATTICE["IN_PLANE_SPACING_A"]:
                pair_rows.append((column_a, column_b, "in-plane", np.hypot(*(positions_px[column_b] - positions_px[column_a])) * pixel_size_A))
        if layer + 1 == len(columns_in_layer):
            break                                                              # the last layer has none after it
        step_kind = steps.kind[layer]
        if step_kind == "layer missing":
            continue
        next_members = columns_in_layer[layer + 1]
        for column_a in members:
            column_b = next_members[np.argmin(np.abs(along_A[next_members] - along_A[column_a]))]   # closest partner sideways
            if abs(along_A[column_b] - along_A[column_a]) < 0.5 * LATTICE["IN_PLANE_SPACING_A"]:
                pair_rows.append((column_a, column_b, step_kind, across_A[column_b] - across_A[column_a]))   # along c only
    if not pair_rows:
        return empty
    return pd.DataFrame(pair_rows, columns=["column_a", "column_b", "kind", "distance_A"]).astype({"column_a": int, "column_b": int})


def match_to_known(found_px, known_px, pixel_size_A):
    """
    Match found columns to known ones within SETTINGS["MATCH_A"] (0.5 Å).
    [Doc §5 p.6 "Shared processing"]

    A pair counts only if each is the other's nearest neighbour [Choice], so
    one found column can never be matched to two known ones.

    Parameters
    ----------
    found_px : (M, 2) array of found (x, y) in pixels.
    known_px : (K, 2) array of known (x, y) in pixels.
    pixel_size_A : float, Å per pixel.

    Returns
    -------
    (K,) int array: for every known column, the row of its partner in
    found_px, or -1 if it was missed.
    """
    if len(found_px) == 0:
        return np.full(len(known_px), -1)
    distance_px, nearest_found = cKDTree(found_px).query(known_px)
    _, nearest_known = cKDTree(known_px).query(found_px)
    is_mutual = nearest_known[nearest_found] == np.arange(len(known_px))
    return np.where((distance_px * pixel_size_A <= SETTINGS["MATCH_A"]) & is_mutual, nearest_found, -1)


def away_from_border(positions_px, image_shape, pixel_size_A):
    """
    True for columns that are complete spots, at least SETTINGS["EDGE_A"]
    from every border. [Choice] Columns cut by the edge are fitted badly.

    Parameters
    ----------
    positions_px : (N, 2) array of (x, y) in pixels.
    image_shape : (height, width) of the image.
    pixel_size_A : float, Å per pixel.

    Returns
    -------
    (N,) bool array.
    """
    margin_px = SETTINGS["EDGE_A"] / pixel_size_A
    x_px, y_px = positions_px[:, 0], positions_px[:, 1]
    return (x_px >= margin_px) & (y_px >= margin_px) & (x_px <= image_shape[1] - 1 - margin_px) & (y_px <= image_shape[0] - 1 - margin_px)


def known_geometry(dataset, image_id):
    """
    Known columns of one image with their axes, pairs and layer names.
    Used only for checks and scoring, never for measuring.

    The c direction is turned so that it runs from L1 to L5 (layer names
    come from labels.csv [Data]). Pairs broken by a layer that is missing at
    the border are dropped.

    Parameters
    ----------
    dataset : dict, one dataset (from data.load_set or simple_model.render_set).
    image_id : int.

    Returns
    -------
    dict with keys
        known_table   : DataFrame from known_columns
        positions_px  : (K, 2) known (x, y)
        pixel_size_A  : float
        brightness    : (K,) from column_brightness
        row_mixing    : float from brightness_mixing
        layer_index   : (K,) int
        along_unit, across_unit : (2,) unit vectors (across_unit runs L1 -> L5)
        pairs         : DataFrame from find_pairs plus layer_pair ("L2" or "L1-L2")
        scored        : (K,) bool, away_from_border
    """
    known_table, pixel_size_A = known_columns(dataset, image_id), dataset["info"].pixel_size_A[image_id]
    positions_px = known_table[["x", "y"]].to_numpy()
    brightness = column_brightness(dataset["images"][image_id], positions_px)
    along_unit, across_unit, layer_index = find_layer_axes(positions_px, pixel_size_A, brightness)
    pairs = find_pairs(positions_px, pixel_size_A, brightness, run_checks=False)   # labels.csv names the layers
    layer_number = known_table.layer.str[1].astype(int).to_numpy()
    across_pairs = pairs[pairs.kind == "out-of-plane"]
    if len(across_pairs) and np.median(layer_number[across_pairs.column_b] - layer_number[across_pairs.column_a]) < 0:   # c runs L5 -> L1 here
        across_unit = -across_unit
        is_across = pairs.kind != "in-plane"
        pairs.loc[is_across, ["column_a", "column_b"]] = pairs.loc[is_across, ["column_b", "column_a"]].to_numpy()   # lower layer number first; the distance keeps its sign
    layer_names = known_table.layer.to_numpy()
    pairs["layer_pair"] = np.where(pairs.kind == "in-plane", layer_names[pairs.column_a],
                                   layer_names[pairs.column_a] + "-" + layer_names[pairs.column_b])
    expected_names = {"in-plane": set(LAYER_NAMES), "out-of-plane": set(SPACING_NAMES), "vdW gap": {"L5-L1"}}
    pairs = pairs[[name in expected_names[kind] for kind, name in zip(pairs.kind, pairs.layer_pair)]]
    return dict(known_table=known_table, positions_px=positions_px, pixel_size_A=pixel_size_A, brightness=brightness,
                row_mixing=brightness_mixing(brightness, layer_index), layer_index=layer_index,
                along_unit=along_unit, across_unit=across_unit, pairs=pairs.reset_index(drop=True),
                scored=away_from_border(positions_px, dataset["images"][image_id].shape, pixel_size_A))


def layer_line(layer, layer_index, across_A):
    """
    Best-fit line of one layer in the rotated frame.

    With one shared angle, the least-squares line through the layer is
    horizontal at height = mean(across_A of its columns). The scatter of
    the columns around it, std(across_A), measures how flat the layer is.

    Parameters
    ----------
    layer : int, layer number.
    layer_index : (N,) int, layer number of every column.
    across_A : (N,) coordinate of every column along c (Å).

    Returns
    -------
    height_A : float, height of the line along c (Å).
    scatter_pm : float, std of the columns around the line (pm).
    n_atoms : int, columns in the layer.
    """
    in_layer = layer_index == layer
    return across_A[in_layer].mean(), across_A[in_layer].std() * 100, int(in_layer.sum())


def step_numbers_after_gap(kinds):
    """
    Number every out-of-plane step 1, 2, 3, ... counting from the last gap
    below it, so the four spacings of a QL can be told apart without labels.

    Parameters
    ----------
    kinds : sequence of step kinds from layer_steps, in order along c.

    Returns
    -------
    list of float: 1, 2, ... for steps after a gap, NaN for gap-like steps
    and for steps before the first gap (their position in the QL is unknown).
    """
    numbers, count = [], None
    for kind in kinds:
        if kind in ("vdW gap", "doubtful gap", "layer missing"):
            numbers.append(np.nan); count = 0
        else:
            count = None if count is None else count + 1
            numbers.append(np.nan if count is None else count)
    return numbers
