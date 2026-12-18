"""
Stage 3: distances from FOUND positions. [Notebook sections 8 and 9.7-9.12]

Document: §3 p.3 Stage 3: "compute nearest-neighbor distances separated into
in-plane, out-of-plane, and vdW gap distances, overlay them on the image as
color maps, and plot a histogram for each distance type." Checkpoint: "what
are the mean distance and its spread?"

Everything here uses ONLY the found coordinates of one method, never the
known ones or the layer names, and works the same for every method (Atomap,
Atomap + mpfit, every U-Net). The figures are in plotting.py.

Every function takes an "eval set": a dict from scoring.make_eval_set with
    "name"  : "A" or "B"
    "data"  : the dataset (images, info, ...)
    "found" : {method: {image_id: DataFrame with x, y, element}}

Needs: numpy, pandas, and config.py, geometry.py.
"""
import numpy as np
import pandas as pd

from in2se3.config import SETTINGS
from in2se3.geometry import (away_from_border, brightness_mixing, column_brightness, find_layer_axes,
                             find_pairs, layer_line, layer_steps)


def file_tag(method):
    """Method name as used in file names: spaces -> _, '+' dropped ("atomap + mpfit" -> "atomap__mpfit")."""
    return method.replace(" ", "_").replace("+", "")


def measured_pairs(eval_set, method, image_id):
    """
    Found positions and atom-to-atom distances of one test image, from the
    found coordinates only.

    Parameters
    ----------
    eval_set : dict from scoring.make_eval_set.
    method : str, a key of eval_set["found"].
    image_id : int, a test image.

    Returns
    -------
    positions_px : (N, 2) found (x, y) away from the border.
    pairs : DataFrame from find_pairs, plus a column "image".
    """
    dataset = eval_set["data"]
    pixel_size_A = dataset["info"].pixel_size_A[image_id]
    found_xy = eval_set["found"][method][image_id][["x", "y"]].to_numpy()
    found_xy = found_xy[away_from_border(found_xy, dataset["images"][image_id].shape, pixel_size_A)]   # complete spots only
    pairs = find_pairs(found_xy, pixel_size_A, column_brightness(dataset["images"][image_id], found_xy))
    return found_xy, pairs.assign(image=image_id)


def all_measured_pairs(eval_set, method, image_ids):
    """measured_pairs of every image, in one DataFrame (column "image" says which)."""
    return pd.concat([measured_pairs(eval_set, method, image_id)[1] for image_id in image_ids], ignore_index=True)


def measured_steps(eval_set, method, image_ids, run_name=None):
    """
    Every layer-to-layer step in all test images, from the found
    coordinates only. Saved as layer_distances_<run>_set<set>_<method>.csv
    if run_name is given.

    For each step the line-to-line distance (layer_steps) is kept only if
    both layers have at least SETTINGS["MIN_LINE"] atoms; otherwise it is
    NaN. The mean atom-to-atom distance of the same step is added for
    comparison.

    Parameters
    ----------
    eval_set : dict from scoring.make_eval_set.
    method : str, a key of eval_set["found"].
    image_ids : array of test image numbers.
    run_name : str or None, None = don't save.

    Returns
    -------
    steps : DataFrame, one row per step and image: the columns of
        layer_steps plus atom_to_atom_mean_A and image.
    complete_lane_sizes : (L,) int array, layers in every complete lane of
        every test image.
    """
    dataset = eval_set["data"]
    step_tables, lane_sizes = [], []
    for image_id in image_ids:
        found_xy, image_pairs = measured_pairs(eval_set, method, image_id)
        if len(found_xy) < 10:
            continue                                                           # too few columns to find layers
        steps, (_, _, image_layer_index), complete_lanes = layer_steps(found_xy, dataset["info"].pixel_size_A[image_id],
                                                                       column_brightness(dataset["images"][image_id], found_xy))
        across_pairs = image_pairs[image_pairs.kind != "in-plane"]
        steps["atom_to_atom_mean_A"] = (across_pairs.groupby(image_layer_index[across_pairs.column_a.to_numpy(int)]).distance_A.mean()
                                        .reindex(range(len(steps))).to_numpy())
        steps["line_to_line_A"] = steps.line_to_line_A.where(steps.atoms_in_smaller_layer >= SETTINGS["MIN_LINE"])   # no line through too few atoms
        step_tables.append(steps.assign(image=image_id)); lane_sizes += complete_lanes
    all_steps = pd.concat(step_tables, ignore_index=True)
    if run_name is not None:
        all_steps.round(4).to_csv(f"layer_distances_{run_name}_set{eval_set['name']}_{file_tag(method)}.csv", index_label="step")
    return all_steps, np.array(lane_sizes)


def gap_two_ways(eval_set, method, image_ids):
    """
    vdW gap of one method over all test images, measured atom to atom and
    line to line.

    Parameters
    ----------
    eval_set : dict from scoring.make_eval_set.
    method : str, a key of eval_set["found"].
    image_ids : array of test image numbers.

    Returns
    -------
    atom_to_atom_A : Series, every accepted atom-to-atom gap distance (Å).
    gap_steps_table : DataFrame, one row per accepted gap step with both
        line_to_line_A and atom_to_atom_mean_A (steps with a layer below
        SETTINGS["MIN_LINE"] atoms are dropped).
    """
    steps, _ = measured_steps(eval_set, method, image_ids)
    gap_steps_table = steps[steps.kind == "vdW gap"].dropna(subset=["line_to_line_A", "atom_to_atom_mean_A"])
    every_pair = all_measured_pairs(eval_set, method, image_ids)
    return every_pair[every_pair.kind == "vdW gap"].distance_A, gap_steps_table


def gap_summary(eval_set, methods, image_ids):
    """
    vdW gap of every method, both ways: count, mean (Å) and SD (pm).
    [Notebook 8.6.5 and 9.12] Within a method the means should agree, with
    line to line narrower.

    Parameters
    ----------
    eval_set : dict from scoring.make_eval_set.
    methods : sequence of method names.
    image_ids : array of test image numbers.

    Returns
    -------
    table : DataFrame, one row per method and way.
    histograms : {method: (atom-to-atom Series, line-to-line Series)} for plotting.
    """
    gap_rows, histograms = [], {}
    for method in methods:
        atom_gaps_A, line_gaps = gap_two_ways(eval_set, method, image_ids)
        gap_rows += [dict(method=method, way="atom to atom", count=len(atom_gaps_A), mean_A=atom_gaps_A.mean(), SD_pm=atom_gaps_A.std() * 100),
                     dict(method=method, way="line to line", count=len(line_gaps), mean_A=line_gaps.line_to_line_A.mean(), SD_pm=line_gaps.line_to_line_A.std() * 100)]
        histograms[method] = (atom_gaps_A, line_gaps.line_to_line_A)
        if method == methods[0] and len(line_gaps):
            paired_difference_pm = (line_gaps.line_to_line_A - line_gaps.atom_to_atom_mean_A) * 100
            print(f"{method}: line minus atom mean, same gaps: {paired_difference_pm.mean():.2f} ± {paired_difference_pm.std():.2f} pm (near 0 = the methods agree)")
    return pd.DataFrame(gap_rows).round(3), histograms


def walkthrough(eval_set, method, image_id):
    """
    Every Stage 3 step for one image, kept so each can be shown on its own.
    [Notebook 8.1-8.4, 8.6.1-8.6.4 and 9.7-9.11]

    Order inside the code: layer angle -> layer steps and checks -> pairs.

    Parameters
    ----------
    eval_set : dict from scoring.make_eval_set.
    method : str, a key of eval_set["found"].
    image_id : int, a test image.

    Returns
    -------
    dict with keys
        image, pixel_size_A          : the image and its pixel size
        positions_px                 : (N, 2) found (x, y) away from the border
        brightness                   : (N,) from column_brightness
        along_unit, across_unit      : layer axes from find_layer_axes
        layer_index                  : (N,) layer number of every column
        layer_angle_deg, row_mixing  : float
        pairs                        : DataFrame from find_pairs
        steps, complete_lanes        : from layer_steps
        along_A, across_A            : (N,) rotated coordinates (Å)
        gap_steps                    : array of step numbers that are a vdW gap
        gap_lines                    : DataFrame, one row per gap: line_to_line_A,
                                       scatter of both layers (pm), atoms,
                                       atom_to_atom_mean_A, difference_pm
    """
    dataset = eval_set["data"]
    image, pixel_size_A = dataset["images"][image_id], dataset["info"].pixel_size_A[image_id]
    positions_px = eval_set["found"][method][image_id][["x", "y"]].to_numpy()
    positions_px = positions_px[away_from_border(positions_px, image.shape, pixel_size_A)]   # complete spots only
    brightness = column_brightness(image, positions_px)
    along_unit, across_unit, layer_index = find_layer_axes(positions_px, pixel_size_A, brightness)       # 8.1 layer angle
    pairs = find_pairs(positions_px, pixel_size_A, brightness)                                           # 8.2 + 8.3 pairs and kinds
    steps, _, complete_lanes = layer_steps(positions_px, pixel_size_A, brightness)                       # 8.4 the three gap checks
    along_A, across_A = positions_px @ along_unit * pixel_size_A, positions_px @ across_unit * pixel_size_A
    gap_steps = np.where(steps.kind == "vdW gap")[0]                                                     # 8.6.1 the gaps
    gap_pairs = pairs[pairs.kind == "vdW gap"]
    line_rows = []
    for step in gap_steps:                                                                               # 8.6.3 line to line
        (lower_height_A, lower_scatter_pm, lower_atoms), (upper_height_A, upper_scatter_pm, upper_atoms) = (
            layer_line(step, layer_index, across_A), layer_line(step + 1, layer_index, across_A))
        line_rows.append(dict(gap=f"layers {step}-{step + 1}", line_to_line_A=upper_height_A - lower_height_A,
                              scatter_L5_pm=lower_scatter_pm, scatter_L1_pm=upper_scatter_pm, atoms=min(lower_atoms, upper_atoms),
                              atom_to_atom_mean_A=gap_pairs[layer_index[gap_pairs.column_a.to_numpy()] == step].distance_A.mean()))   # 8.6.4 both ways
    gap_lines = pd.DataFrame(line_rows)
    if len(gap_lines):
        gap_lines["difference_pm"] = (gap_lines.line_to_line_A - gap_lines.atom_to_atom_mean_A) * 100
    return dict(image=image, pixel_size_A=pixel_size_A, positions_px=positions_px, brightness=brightness,
                along_unit=along_unit, across_unit=across_unit, layer_index=layer_index,
                layer_angle_deg=np.degrees(np.arctan2(along_unit[1], along_unit[0])) % 180,
                row_mixing=brightness_mixing(brightness, layer_index), pairs=pairs, steps=steps,
                complete_lanes=complete_lanes, along_A=along_A, across_A=across_A, gap_steps=gap_steps, gap_lines=gap_lines)


def print_walkthrough(walk, method, image_id):
    """
    Print the numbers of a walkthrough (see walkthrough): layer angle, pairs,
    pair kinds, the gap checks, and the vdW gap both ways.

    Returns
    -------
    None.
    """
    pairs, steps = walk["pairs"], walk["steps"]
    print(f"{method}, image {image_id}: layers at {walk['layer_angle_deg']:.1f} deg, {walk['layer_index'].max() + 1} layers, "
          f"row mixing {walk['row_mixing']:.2f} (near 0 = one element per row)")
    print(f"{(pairs.kind == 'in-plane').sum()} pairs in the same layer (straight-line distance), "
          f"{(pairs.kind != 'in-plane').sum()} pairs to the next layer (along c only)")
    print(pairs.groupby("kind").distance_A.agg(["count", "mean", "std"]).round(3).to_string())
    print(steps[["line_to_line_A", "passes_size", "passes_intensity", "passes_lanes", "kind"]].round(3).to_string())
    print(f"this image: {sum(size == 5 for size in walk['complete_lanes'])} of {len(walk['complete_lanes'])} complete lanes have exactly 5 layers")
    gap_pairs = pairs[pairs.kind == "vdW gap"]
    print(f"{len(walk['gap_steps'])} vdW gap(s), between layers {[(int(step), int(step) + 1) for step in walk['gap_steps']]}")
    print(f"atom to atom: {len(gap_pairs)} pairs, mean {gap_pairs.distance_A.mean():.3f} Å, SD {gap_pairs.distance_A.std() * 100:.1f} pm")
    print(walk["gap_lines"].round(3).to_string(index=False) if len(walk["gap_lines"]) else "No accepted vdW gap in this image.")
