"""
Compare the methods on sets A and B (Stages 4 and 5). [Notebook sections 7.6 scoring tools and 10]

Document: §5 p.5-6: the comparison is made at three levels, "reported
separately": Level 1 detection, Level 2 position error per layer (bias and
precision, in-plane and along c, especially the pull of outer Se toward In),
Level 3 distance errors with the missed-atom rate alongside. "All three are
compared for each set (A: simple imaging model; B: images including beam
channeling), with particular attention to which method loses more accuracy
from A to B." Intervals are required, and a method is called better only if
the intervals don't overlap. Every error is found minus known, in pm.

Set A favours the U-Net, because it looks like the U-Net's training images,
so the document makes the main comparison on set B (§5 p.6
"Interpretation"). The reference method is methods[0], "atomap", the
document's baseline; every other method is compared with it.

The eval set. Every function here takes one or more "eval sets", made by
make_eval_set: a dict with
    "name"     : "A" or "B"
    "data"     : the dataset (images, info, truth, recipe, known_by_image)
    "found"    : {method: {image_id: DataFrame with x, y, element}}
    "geometry" : {image_id: known geometry}, filled by add_known_geometry
This replaces the notebook's use_set(), which switched global variables.

Needs: numpy, pandas, scipy, and config.py, geometry.py, stats.py, distances.py.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree                  # fast nearest-neighbour search

from in2se3.config import KINDS, RULE_BASED_NAME, SETTINGS, SPACING_NAMES
from in2se3.distances import measured_pairs, measured_steps
from in2se3.geometry import away_from_border, known_geometry, match_to_known
from in2se3.stats import bias_table, compare_within_images, confidence_interval, interval_text, per_image, smaller_bias


def make_eval_set(name, dataset):
    """
    An empty evaluation set for one dataset.

    Parameters
    ----------
    name : str, "A" or "B".
    dataset : dict, the dataset whose test images are scored.

    Returns
    -------
    dict with name, data, found = {} and geometry = {}.
    """
    return dict(name=name, data=dataset, found={}, geometry={})


def add_known_geometry(eval_set, test_ids):
    """
    Known geometry of every test image, used only for scoring.

    Parameters
    ----------
    eval_set : dict from make_eval_set.
    test_ids : array of test image numbers.

    Returns
    -------
    None. Fills eval_set["geometry"].
    """
    eval_set["geometry"] = {image_id: known_geometry(eval_set["data"], image_id) for image_id in test_ids}


def detection(eval_set, method, test_ids):
    """
    Level 1 scores of one method on every test image of one set.
    [Doc §5 p.5 level 1]

    Only columns away from the border are scored. A known column is
    "missed" if no found column matches it within MATCH_A (match_to_known);
    a found column is "false" if it matches no known column.

    Parameters
    ----------
    eval_set : dict from make_eval_set, with its geometry added.
    method : str, a key of eval_set["found"] ("atomap", "atomap + mpfit", "U-Net 1", ...).
    test_ids : array of test image numbers.

    Returns
    -------
    DataFrame, one row per test image (index image): known, missed, found,
    false, matched (known columns that were found) and right (matched
    columns with the correct element).
    """
    rows = []
    for image_id in test_ids:
        geometry, found = eval_set["geometry"][image_id], eval_set["found"][method][image_id]
        found_xy = found[["x", "y"]].to_numpy()
        partner = match_to_known(found_xy, geometry["positions_px"], geometry["pixel_size_A"])
        was_found = partner >= 0
        found_is_real = np.zeros(len(found_xy), bool); found_is_real[partner[was_found]] = True
        found_scored = away_from_border(found_xy, eval_set["data"]["images"][image_id].shape, geometry["pixel_size_A"])
        matched = was_found & geometry["scored"]
        rows.append(dict(image=image_id, known=geometry["scored"].sum(), missed=(~was_found & geometry["scored"]).sum(),
                         found=found_scored.sum(), false=(found_scored & ~found_is_real).sum(), matched=matched.sum(),
                         right=(found.element.to_numpy()[partner[matched]] == geometry["known_table"].element.to_numpy()[matched]).sum()))
    return pd.DataFrame(rows).set_index("image")


def checkpoint_2(eval_sets, test_ids):
    """
    Checkpoint 2 for every rule-based fit and set: missed and false columns,
    and mpfit's own quality summary. [Doc §3 p.3 Stage 2]

    Parameters
    ----------
    eval_sets : dict {set name: eval set}.
    test_ids : array of test image numbers.

    Returns
    -------
    None. Prints.
    """
    for set_name, eval_set in eval_sets.items():
        for method in (RULE_BASED_NAME[fit] for fit in SETTINGS["RULE_BASED_FITS"]):
            method_detection = detection(eval_set, method, test_ids)
            print(f"CHECKPOINT 2, set {set_name}, {method}: missed {method_detection.missed.sum()} of {method_detection.known.sum()} "
                  f"columns and falsely detected {method_detection.false.sum()}, in {len(method_detection)} images.")
            method_columns = pd.concat(eval_set["found"][method], names=["image"]).reset_index("image")
            if method_columns.position_error_px.notna().any():
                median_error_pm = method_columns.position_error_px.median() * eval_set["data"]["info"].pixel_size_A.median() * 100
                print(f"    mpfit: median 1-sigma position error {median_error_pm:.2f} pm (statistical only), "
                      f"{method_columns.suspect.astype(bool).mean():.1%} of columns flagged suspect.")


def check_results(eval_sets, test_ids):
    """
    Methods found in set B, in order, and a check that every method has
    results for every test image of every set. [Notebook 10.0]

    Parameters
    ----------
    eval_sets : dict {set name: eval set}.
    test_ids : array of test image numbers.

    Returns
    -------
    methods : tuple of str, "atomap", "atomap + mpfit", then every U-Net.
        methods[0] is the reference (the document's baseline).

    Raises
    ------
    AssertionError if a method lacks results for a set or an image.
    """
    methods = tuple(eval_sets["B"]["found"])
    missing_results = [(set_name, method) for set_name, eval_set in eval_sets.items() for method in methods
                       if method not in eval_set["found"] or not set(test_ids) <= set(eval_set["found"][method])]
    assert not missing_results, f"no results for every test image: {missing_results}"
    print(methods, "| sets", tuple(eval_sets), "|", len(test_ids), "test images per set | reference:", methods[0])
    return methods


def level1_table(eval_sets, methods, test_ids, run_name):
    """
    Level 1: detection. [Doc §5 p.5 level 1: "missed-atom rate,
    false-detection rate, and accuracy of column-type (In/Se) assignment"]
    Read this first: a method that skips difficult columns can look more
    accurate than it is. Saved as level1_detection_<run>.csv.

    Returns
    -------
    DataFrame indexed by (set, method): known, missed, missed (%), false,
    false (%), In/Se correct (%).
    """
    level1_rows = {}
    for set_name, eval_set in eval_sets.items():
        for method in methods:
            totals = detection(eval_set, method, test_ids).sum()
            level1_rows[set_name, method] = {"known": totals.known, "missed": totals.missed, "missed (%)": 100 * totals.missed / totals.known,
                                             "false": totals.false, "false (%)": 100 * totals.false / max(totals.found, 1),
                                             "In/Se correct (%)": 100 * totals.right / max(totals.matched, 1)}
    level1 = pd.DataFrame(level1_rows).T
    level1.index.names = ["set", "method"]
    level1.to_csv(f"level1_detection_{run_name}.csv")
    return level1


def gap_check_table(eval_sets, methods, test_ids, run_name):
    """
    The three gap checks on each method's own layers, without labels; the
    last column uses labels.csv to count wrong gaps that slipped through.
    "doubtful gaps", "lanes without 5 layers" and "wrong atom pairs accepted"
    should all be near zero. Saved as gap_checks_<run>.csv, and every step as
    layer_distances_<run>_set<set>_<method>.csv.

    Returns
    -------
    DataFrame indexed by (set, method).
    """
    gap_check_rows = {}
    for set_name, eval_set in eval_sets.items():
        for method in methods:
            method_steps, method_lanes = measured_steps(eval_set, method, test_ids, run_name)
            wrong_pairs = 0                                                    # accepted gaps that are not between L5 and L1
            for image_id in test_ids:
                found_xy, image_pairs = measured_pairs(eval_set, method, image_id)
                geometry, accepted_gaps = eval_set["geometry"][image_id], image_pairs[image_pairs.kind == "vdW gap"]
                if len(accepted_gaps) == 0:
                    continue
                nearest_known = cKDTree(geometry["positions_px"]).query(found_xy)[1]
                known_layer = geometry["known_table"].layer.to_numpy()[nearest_known]
                wrong_pairs += sum({first, second} != {"L1", "L5"} for first, second in zip(known_layer[accepted_gaps.column_a], known_layer[accepted_gaps.column_b]))
            gap_check_rows[set_name, method] = {"gaps by size": int(method_steps.passes_size.sum()),
                                                "pass intensity": int((method_steps.passes_size & method_steps.passes_intensity).sum()),
                                                "pass all three": int((method_steps.kind == "vdW gap").sum()),
                                                "doubtful gaps": int((method_steps.kind == "doubtful gap").sum()),
                                                "doubtful out-of-plane": int((method_steps.kind == "doubtful out-of-plane").sum()),
                                                "layer missing": int((method_steps.kind == "layer missing").sum()),
                                                "complete lanes": len(method_lanes), "lanes without 5 layers": int((method_lanes != 5).sum()),
                                                "wrong atom pairs accepted": wrong_pairs}
    gap_checks = pd.DataFrame(gap_check_rows).T
    gap_checks.index.names = ["set", "method"]
    gap_checks.to_csv(f"gap_checks_{run_name}.csv")
    return gap_checks


def collect_errors(eval_sets, methods, test_ids):
    """
    Errors against the known positions. [Notebook 10.3]

    Every method is matched to labels.csv within 0.5 Å, using ONLY columns
    found by every method in that image and set (§5 p.6, fair comparison).
    All errors are in pm, in each image's own axes.

    Parameters
    ----------
    eval_sets : dict {set name: eval set}, with geometry added.
    methods : sequence of method names.
    test_ids : array of test image numbers.

    Returns
    -------
    dict with three DataFrames, each with a "set" column:
        "position" : one row per column: in-plane and c-axis error (positive c
                     = shifted toward L5); also "inward" (+ = toward the
                     centre of the QL, so for outer Se + = toward In) and
                     c_squared, used by the A-to-B and comparison tables.
        "atom"     : one row per atom-to-atom pair: measured minus known distance.
        "line"     : one row per pair of neighbouring layers: line-to-line
                     distance minus the known line-to-line distance, using
                     the same atoms for every method.
    """
    position_error_tables, atom_distance_tables, line_distance_rows = [], [], []
    for set_name, eval_set in eval_sets.items():
        info = eval_set["data"]["info"]
        for image_id in test_ids:
            geometry = eval_set["geometry"][image_id]
            partner_by_method = {method: match_to_known(eval_set["found"][method][image_id][["x", "y"]].to_numpy(), geometry["positions_px"], geometry["pixel_size_A"])
                                 for method in methods}
            found_by_all = geometry["scored"] & np.all([partner >= 0 for partner in partner_by_method.values()], axis=0)   # [Doc §5 p.6]
            known_pairs = geometry["pairs"]
            known_pairs = known_pairs[found_by_all[known_pairs.column_a] & found_by_all[known_pairs.column_b]]
            image_info = dict(set=set_name, thickness_nm=info.thickness_nm[image_id], dose_group=info.dose_group[image_id])
            for method, partner in partner_by_method.items():
                found_xy = eval_set["found"][method][image_id][["x", "y"]].to_numpy()
                found_in_known_order = np.where(partner[:, None] >= 0, found_xy[partner], np.nan)   # found position of every known column
                error_pm = (found_in_known_order - geometry["positions_px"]) * geometry["pixel_size_A"] * 100
                position_error_tables.append(pd.DataFrame({"image": image_id, "method": method, "layer": geometry["known_table"].layer,
                                                           "in-plane": error_pm @ geometry["along_unit"], "c-axis": error_pm @ geometry["across_unit"],
                                                           **image_info})[found_by_all])
                pair_vector_A = (found_in_known_order[known_pairs.column_b] - found_in_known_order[known_pairs.column_a]) * geometry["pixel_size_A"]
                measured_A = np.where(known_pairs.kind == "in-plane", np.hypot(*pair_vector_A.T), pair_vector_A @ geometry["across_unit"])   # straight line, or along c only
                atom_distance_tables.append(pd.DataFrame({"image": image_id, "method": method, "kind": known_pairs.kind, "layer_pair": known_pairs.layer_pair,
                                                          "error": (measured_A - known_pairs.distance_A) * 100, **image_info}))
                for layer in range(geometry["layer_index"].max()):             # line to line: every pair of neighbouring layers
                    lower = found_by_all & (geometry["layer_index"] == layer)
                    upper = found_by_all & (geometry["layer_index"] == layer + 1)
                    if min(lower.sum(), upper.sum()) < SETTINGS["MIN_LINE"]:
                        continue                                               # too few atoms for a line
                    if ((geometry["positions_px"][upper] - geometry["positions_px"][lower].mean(0)) @ geometry["across_unit"]).mean() < 0:
                        lower, upper = upper, lower                            # order them from L1 to L5
                    step_name = "-".join(geometry["known_table"].layer.to_numpy()[members][0] for members in (lower, upper))
                    if step_name not in SPACING_NAMES + ("L5-L1",):
                        continue                                               # a layer is cut off in between
                    line_gap_A = lambda xy: ((xy[upper] @ geometry["across_unit"]).mean() - (xy[lower] @ geometry["across_unit"]).mean()) * geometry["pixel_size_A"]
                    line_distance_rows.append((set_name, image_id, method, "vdW gap" if step_name == "L5-L1" else "out-of-plane", step_name,
                                               line_gap_A(geometry["positions_px"]), (line_gap_A(found_in_known_order) - line_gap_A(geometry["positions_px"])) * 100))
    position_errors = pd.concat(position_error_tables, ignore_index=True)
    position_errors["inward"] = position_errors["c-axis"] * position_errors.layer.map({"L1": 1, "L2": 1, "L3": np.nan, "L4": -1, "L5": -1})   # + = toward the centre
    position_errors["c_squared"] = position_errors["c-axis"] ** 2
    atom_errors = pd.concat(atom_distance_tables, ignore_index=True)
    line_errors = pd.DataFrame(line_distance_rows, columns=["set", "image", "method", "kind", "layer_pair", "known_A", "error"])
    for table in (atom_errors, line_errors):                                   # the document's order: in-plane, out-of-plane, vdW gap
        table["kind"] = pd.Categorical(table.kind, KINDS)
    atom_errors = atom_errors.sort_values(["set", "kind", "layer_pair"]).astype({"kind": str})
    line_errors = line_errors.sort_values(["set", "kind", "layer_pair"]).astype({"kind": str})
    print(f"{len(position_errors)} column errors, {len(atom_errors)} atom-to-atom and {len(line_errors)} line-to-line distance errors, over sets {tuple(eval_sets)}")
    return dict(position=position_errors, atom=atom_errors, line=line_errors)


def level2_table(errors, methods, run_name):
    """
    Level 2: position error per layer. [Doc §5 p.6: "mean deviation (bias)
    and standard deviation (precision) along the in-plane and c-axis
    directions, in pm; in particular, the pull of Outer Se toward In", for
    each of the five QL layers] A positive c-axis error means a shift toward
    L5, so a pull of outer Se toward In shows as + at L1 and - at L5.
    Saved as level2_localization_<run>.csv. Also prints Checkpoint 4 (positions).

    Parameters
    ----------
    errors : dict from collect_errors.
    methods : sequence of method names; methods[0] is the reference.
    run_name : str.

    Returns
    -------
    DataFrame indexed by (set, direction, layer).
    """
    position_errors, reference_method = errors["position"], methods[0]
    errors_long = position_errors.melt(["set", "image", "method", "layer"], ["in-plane", "c-axis"], "direction", "error").sort_values(["set", "direction", "layer"])
    level2 = bias_table(errors_long, ["set", "direction", "layer"], "error", methods)   # two sets, two directions, five layers, nothing merged
    level2.to_csv(f"level2_localization_{run_name}.csv")
    for set_name in position_errors.set.unique():
        reference_c_bias = pd.Series({layer: confidence_interval(group["c-axis"], group.image)["mean"]
                                      for layer, group in position_errors[(position_errors.method == reference_method) & (position_errors.set == set_name)].groupby("layer")})
        print(f"CHECKPOINT 4 (positions), set {set_name}: for {reference_method}, the largest c-axis bias is at {reference_c_bias.abs().idxmax()}: "
              f"{reference_c_bias[reference_c_bias.abs().idxmax()]:+.2f} pm.")
    return level2


def level3_table(errors, methods, level1, run_name):
    """
    Level 3: distance error, atom to atom. [Doc §5 p.6: "errors in the
    in-plane, out-of-plane, and vdW gap distances, computed from atoms found
    by both methods, with the missed-atom rate reported alongside"] Each of
    the four out-of-plane spacings has its own row. Saved as
    level3_distance_<run>.csv. Also prints the missed-column rate and
    Checkpoint 4 (distances).

    Parameters
    ----------
    errors : dict from collect_errors.
    methods : sequence of method names; methods[0] is the reference.
    level1 : DataFrame from level1_table.
    run_name : str.

    Returns
    -------
    DataFrame indexed by (set, kind, layer_pair).
    """
    atom_errors, reference_method = errors["atom"], methods[0]
    level3 = bias_table(atom_errors, ["set", "kind", "layer_pair"], "error", methods)
    level3.to_csv(f"level3_distance_{run_name}.csv")
    for set_name in atom_errors.set.unique():
        print(f"Missed columns, set {set_name}:", ", ".join(f"{method} {level1.loc[(set_name, method), 'missed (%)']:.2f}%" for method in methods))
        reference_distance_bias = pd.Series({key: confidence_interval(group.error, group.image)["mean"]
                                             for key, group in atom_errors[(atom_errors.method == reference_method) & (atom_errors.set == set_name)]
                                             .groupby(["kind", "layer_pair"], sort=False)})
        largest = reference_distance_bias.abs().idxmax()
        print(f"CHECKPOINT 4 (distances), set {set_name}: for {reference_method}, the largest bias is in {largest[0]} {largest[1]}: {reference_distance_bias[largest]:+.2f} pm.")
    return level3


def line_vs_atom_table(errors, methods, run_name):
    """
    Level 3: line to line vs atom to atom. The same spacings between
    best-fit lines, scored against the known line-to-line distance. Expect a
    similar bias and a smaller SD for lines: averaging along a layer removes
    random error, but not a pull that moves the whole layer. Saved as
    level3_line_to_line_<run>.csv.

    Returns
    -------
    line_vs_atom : DataFrame indexed by (set, kind, layer_pair, method).
    line_bias : bias_table of the line-to-line errors only (which method has
        the smaller bias?).
    """
    atom_errors, line_errors = errors["atom"], errors["line"]
    line_vs_atom_rows = {}
    for (set_name, kind, layer_pair, method), line_group in line_errors.groupby(["set", "kind", "layer_pair", "method"], sort=False):
        atom_group = atom_errors[(atom_errors.set == set_name) & (atom_errors.kind == kind)
                                 & (atom_errors.layer_pair == layer_pair) & (atom_errors.method == method)]
        line_result, atom_result = confidence_interval(line_group.error, line_group.image), confidence_interval(atom_group.error, atom_group.image)
        line_vs_atom_rows[set_name, kind, layer_pair, method] = {"known (Å)": round(line_group.known_A.mean(), 3),
                                                                "line to line: bias": round(line_result["mean"], 2), "line to line: SD": round(line_result["sd"], 2), "lines": len(line_group),
                                                                "atom to atom: bias": round(atom_result["mean"], 2), "atom to atom: SD": round(atom_result["sd"], 2), "atom pairs": len(atom_group)}
    line_vs_atom = pd.DataFrame(line_vs_atom_rows).T
    line_vs_atom.to_csv(f"level3_line_to_line_{run_name}.csv")
    return line_vs_atom, bias_table(line_errors, ["set", "kind", "layer_pair"], "error", methods)


def sides_table(errors, methods, run_name):
    """
    Do the methods treat both sides of a QL alike? [Notebook 10.8]

    Section 5 (structure.symmetry_test) tested the structure; this tests the
    errors. They are turned so that positive means toward the centre of the
    QL on both sides, so for outer Se (L1, L5) positive is toward In. L1 is
    compared with L5 and L2 with L4, within each image. Saved as
    symmetry_of_errors_<run>.csv.

    Returns
    -------
    DataFrame indexed by (set, method, comparison).
    """
    position_errors = errors["position"]
    side_rows = {}
    for set_name in position_errors.set.unique():
        for method in methods:
            inward_per_image = position_errors[(position_errors.set == set_name) & (position_errors.method == method)].groupby(["layer", "image"]).inward.mean()
            for first_layer, second_layer, label in (("L1", "L5", "outer Se"), ("L2", "L4", "In")):
                side_rows[set_name, method, f"{label}: {first_layer} vs {second_layer}"] = {
                    "first side (pm)": round(inward_per_image[first_layer].mean(), 2), "second side (pm)": round(inward_per_image[second_layer].mean(), 2),
                    **compare_within_images(inward_per_image[first_layer], inward_per_image[second_layer], label, unit_factor=1)}
    sides = pd.DataFrame(side_rows).T
    sides.to_csv(f"symmetry_of_errors_{run_name}.csv")
    return sides


def a_to_b_table(errors, methods, level1, run_name):
    """
    From set A to set B: which method loses more accuracy? [Doc §5 p.6;
    §3 Stage 5: "does it keep its accuracy on set B, which includes beam
    channeling?"]

    Set A and set B share the image numbers and the known positions, so the
    change is measured within each image (compare_within_images), which
    cancels that image's tilt, stretch and noise. Three measures per method:
    - outer Se pull (pm): mean shift of L1 and L5 toward In (+ = toward In).
    - c-axis RMS error (pm): sqrt(mean of the squared c-axis errors over all
      five layers), bias and scatter together.
    - vdW gap error (pm): measured minus known gap, atom to atom.
    A change interval that excludes zero means the method really got worse
    (or better). The missed-atom change is shown beside it. Saved as
    set_A_to_B_<run>.csv; also prints which method lost the most.

    Returns
    -------
    DataFrame indexed by (measure, method).
    """
    position_errors, atom_errors = errors["position"], errors["atom"]
    outer_se = position_errors[position_errors.layer.isin(["L1", "L5"])]
    gap_atom = atom_errors[atom_errors.kind == "vdW gap"]
    a_to_b_rows = {}
    for method in methods:
        measures = {
            "outer Se pull (pm)": {set_name: per_image(outer_se[(outer_se.set == set_name) & (outer_se.method == method)], "inward") for set_name in ("A", "B")},
            "c-axis RMS error (pm)": {set_name: np.sqrt(per_image(position_errors[(position_errors.set == set_name) & (position_errors.method == method)], "c_squared"))
                                      for set_name in ("A", "B")},
            "vdW gap error (pm)": {set_name: per_image(gap_atom[(gap_atom.set == set_name) & (gap_atom.method == method)], "error") for set_name in ("A", "B")},
        }
        for measure, by_set in measures.items():
            change = compare_within_images(by_set["B"], by_set["A"], measure, unit_factor=1)   # B minus A, image by image
            a_to_b_rows[measure, method] = {"set A": round(by_set["A"].mean(), 2), "set B": round(by_set["B"].mean(), 2),
                                            "change B - A": change["difference (pm)"], "interval": change["interval (pm)"], "images": change["images"],
                                            "result": "changed" if change["result"] == "differ" else change["result"]}
        a_to_b_rows["missed columns (%)", method] = {"set A": round(level1.loc[("A", method), "missed (%)"], 2), "set B": round(level1.loc[("B", method), "missed (%)"], 2),
                                                     "change B - A": round(level1.loc[("B", method), "missed (%)"] - level1.loc[("A", method), "missed (%)"], 2)}
    a_to_b = pd.DataFrame(a_to_b_rows).T
    a_to_b.to_csv(f"set_A_to_B_{run_name}.csv")
    rms_change = {method: a_to_b.loc[("c-axis RMS error (pm)", method), "change B - A"] for method in methods}
    print(f"Largest loss of accuracy from A to B (c-axis RMS error): {max(rms_change, key=rms_change.get)} ({max(rms_change.values()):+.2f} pm); "
          f"smallest: {min(rms_change, key=rms_change.get)} ({min(rms_change.values()):+.2f} pm).")
    return a_to_b


def thickness_tables(errors, methods, set_b, test_ids, run_name):
    """
    Thickness and noise (set B). [Notebook 10.10]

    Set B has several thicknesses, and channelling grows with thickness, so
    this shows how the pull of outer Se toward In changes with it, per
    thickness and per dose group (clean vs noisy). Small groups (the clean
    dose group is only about 10% of the test images) have wide intervals.
    Saved as thickness_<run>.csv (the figure is plotting.plot_thickness).

    Parameters
    ----------
    errors : dict from collect_errors.
    methods : sequence of method names.
    set_b : dict, the set-B eval set (for the dose-group counts).
    test_ids : array of test image numbers.
    run_name : str.

    Returns
    -------
    thickness_table, noise_table : bias tables indexed by (layer, thickness)
        and (layer, dose group).
    """
    position_errors = errors["position"]
    outer_se_errors = position_errors[position_errors.layer.isin(["L1", "L5"]) & (position_errors.set == "B")]   # thickness and dose describe set B
    thickness_table = bias_table(outer_se_errors.sort_values(["layer", "thickness_nm"]).assign(thickness_nm=lambda table: table.thickness_nm.map("{:.0f} nm".format)),
                                 ["layer", "thickness_nm"], "inward", methods)
    noise_table = bias_table(outer_se_errors.sort_values(["layer", "dose_group"]), ["layer", "dose_group"], "inward", methods)
    thickness_table.to_csv(f"thickness_{run_name}.csv")
    print("Images per dose group in the test set:", set_b["data"]["info"].dose_group[test_ids].value_counts().to_dict())
    return thickness_table, noise_table


def comparison_table(errors, methods, level1, set_names, run_name):
    """
    The comparison table (deliverable). [Doc §1 "Deliverables": "a
    comparison table for atomap and U-Net"]

    One row per set and method, with the headline number of each level.
    Intervals are 95%, from one mean per image. Saved as
    comparison_table_<run>.csv (the figure is plotting.plot_comparison).

    | Column                                            | Level | From              |
    | missed, false, In/Se correct (%)                  | 1     | level1_table      |
    | outer Se pull (pm), + = toward In                 | 2     | sides_table       |
    | c-axis RMS error (pm)                             | 2     | a_to_b_table      |
    | worst out-of-plane bias (pm), atom to atom        | 3     | level3_table      |
    | vdW gap error (pm), atom to atom and line to line | 3     | level3, line_vs_atom |
    | in-plane distance SD (pm)                         | 3     | level3_table      |

    Returns
    -------
    table : DataFrame indexed by (set, method).
    plot_table : DataFrame, one row per (set, method, measure) with the
        confidence_interval results, for plotting.plot_comparison.
    """
    position_errors, atom_errors, line_errors = errors["position"], errors["atom"], errors["line"]
    summary_rows, plot_rows = {}, []
    for set_name in set_names:
        for method in methods:
            positions = position_errors[(position_errors.set == set_name) & (position_errors.method == method)]
            outer = positions[positions.layer.isin(["L1", "L5"])]
            atoms = atom_errors[(atom_errors.set == set_name) & (atom_errors.method == method)]
            lines = line_errors[(line_errors.set == set_name) & (line_errors.method == method)]
            out_of_plane_bias = atoms[atoms.kind == "out-of-plane"].groupby("layer_pair").error.mean()
            worst_spacing = out_of_plane_bias.abs().idxmax() if len(out_of_plane_bias) else None
            rms_per_image = np.sqrt(per_image(positions, "c_squared"))
            summary_rows[set_name, method] = {
                "missed (%)": round(level1.loc[(set_name, method), "missed (%)"], 2),
                "false (%)": round(level1.loc[(set_name, method), "false (%)"], 2),
                "In/Se correct (%)": round(level1.loc[(set_name, method), "In/Se correct (%)"], 2),
                "outer Se pull (pm)": interval_text(outer.inward, outer.image),
                "c-axis RMS error (pm)": interval_text(rms_per_image, rms_per_image.index, signed=False),
                "worst out-of-plane bias (pm)": f"{out_of_plane_bias[worst_spacing]:+.2f} ({worst_spacing})" if worst_spacing else "",
                "vdW gap error, atom (pm)": interval_text(atoms.error[atoms.kind == "vdW gap"], atoms.image[atoms.kind == "vdW gap"]),
                "vdW gap error, line (pm)": interval_text(lines.error[lines.kind == "vdW gap"], lines.image[lines.kind == "vdW gap"]),
                "in-plane distance SD (pm)": round(atoms.error[atoms.kind == "in-plane"].std(), 2),
            }
            for measure, values, image_ids in (("outer Se pull (pm)", outer.inward, outer.image),
                                               ("c-axis RMS error (pm)", rms_per_image, rms_per_image.index),
                                               ("vdW gap error, atom to atom (pm)", atoms.error[atoms.kind == "vdW gap"], atoms.image[atoms.kind == "vdW gap"])):
                plot_rows.append(dict(set=set_name, method=method, measure=measure, **confidence_interval(values, image_ids)))
    table = pd.DataFrame(summary_rows).T
    table.index.names = ["set", "method"]
    table.to_csv(f"comparison_table_{run_name}.csv")
    return table, pd.DataFrame(plot_rows)


def method_agreement(eval_sets, first_method, second_method, test_ids):
    """
    How closely two methods agree with EACH OTHER, column by column (no
    known positions needed for the numbers themselves; labels.csv is only
    used to pair the columns and name the layers).

    A column is compared when both methods matched the same known column
    (within MATCH_A) and it lies away from the border. Difference = first
    minus second, in pm, along the layers (in-plane) and across them
    (c-axis, + = toward L5). Means and intervals use one mean per image
    (stats.confidence_interval).

    Parameters
    ----------
    eval_sets : dict {set name: eval set}, with geometry added.
    first_method, second_method : str, two keys of eval_set["found"].
    test_ids : array of test image numbers.

    Returns
    -------
    DataFrame indexed by (set, layer), with a row "all" per set: columns
    compared, in-plane and c-axis difference (mean [95% interval]), RMS
    difference and median distance between the two positions (pm).
    """
    difference_tables = []
    for set_name, eval_set in eval_sets.items():
        for image_id in test_ids:
            geometry = eval_set["geometry"][image_id]
            found_xy = {method: eval_set["found"][method][image_id][["x", "y"]].to_numpy() for method in (first_method, second_method)}
            partner = {method: match_to_known(found_xy[method], geometry["positions_px"], geometry["pixel_size_A"]) for method in found_xy}
            both = geometry["scored"] & (partner[first_method] >= 0) & (partner[second_method] >= 0)
            difference_pm = (found_xy[first_method][partner[first_method][both]]
                             - found_xy[second_method][partner[second_method][both]]) * geometry["pixel_size_A"] * 100
            difference_tables.append(pd.DataFrame({"set": set_name, "image": image_id, "layer": geometry["known_table"].layer.to_numpy()[both],
                                                   "in-plane": difference_pm @ geometry["along_unit"], "c-axis": difference_pm @ geometry["across_unit"]}))
    differences = pd.concat(difference_tables, ignore_index=True)
    if differences.empty:
        print(f"No column was found by both {first_method} and {second_method}: nothing to compare.")
        return pd.DataFrame()
    differences["distance"] = np.hypot(differences["in-plane"], differences["c-axis"])
    rows = {}
    for set_name, set_differences in differences.groupby("set", sort=False):
        for layer, group in [*set_differences.groupby("layer"), ("all", set_differences)]:
            rows[set_name, layer] = {"columns": len(group),
                                     "in-plane difference (pm)": interval_text(group["in-plane"], group.image),
                                     "c-axis difference (pm)": interval_text(group["c-axis"], group.image),
                                     "RMS difference (pm)": round(float(np.sqrt(np.mean(group.distance ** 2))), 2),
                                     "median distance apart (pm)": round(float(group.distance.median()), 2)}
    table = pd.DataFrame(rows).T
    table.index.names = ["set", "layer"]
    print(f"{first_method} minus {second_method}, on columns both found: + c-axis = {first_method} sits closer to L5.")
    return table


def distance_agreement(errors, first_method, second_method, run_name=None):
    """
    Do two methods MEASURE different distances? For every distance type and
    spacing, the difference first minus second of the measured distance,
    within each image. [Doc §5 p.6, fair comparison]

    collect_errors scores every method on the same atom pairs (atoms found
    by every method), so the difference of two methods' errors on a pair is
    the difference of their measured distances. Comparing within each image
    cancels that image's stretch and noise (stats.compare_within_images).

    Parameters
    ----------
    errors : dict from collect_errors.
    first_method, second_method : str, two of the methods in errors.
    run_name : str or None; if given, saved as distance_agreement_<run>.csv.

    Returns
    -------
    DataFrame indexed by (set, kind, layer_pair): mean error of each method
    (pm), the difference first - second (pm) with its 95% interval, the
    number of images and "differ" when the interval excludes zero.
    """
    atom_errors, rows = errors["atom"], {}
    for (set_name, kind, layer_pair), group in atom_errors.groupby(["set", "kind", "layer_pair"], sort=False):
        per_method = {method: per_image(group[group.method == method], "error") for method in (first_method, second_method)}
        difference = compare_within_images(per_method[first_method], per_method[second_method], layer_pair, unit_factor=1)
        rows[set_name, kind, layer_pair] = {f"{first_method}: error (pm)": round(per_method[first_method].mean(), 2),
                                            f"{second_method}: error (pm)": round(per_method[second_method].mean(), 2),
                                            "difference (pm)": difference["difference (pm)"], "interval (pm)": difference["interval (pm)"],
                                            "images": difference["images"], "result": difference["result"]}
    table = pd.DataFrame(rows).T
    table.index.names = ["set", "kind", "layer_pair"]
    if run_name:
        table.to_csv(f"distance_agreement_{run_name}.csv")
    return table


def print_answers(errors, methods, gap_checks, a_to_b, n_unets, symmetry_results=None, quick_test=False):
    """
    The answers to the checkpoint questions of Stages 4 and 5 (§3 p.3) and
    "Interpretation" (§5 p.6): the main comparison is on set B.

    Parameters
    ----------
    errors : dict from collect_errors.
    methods : sequence of method names; methods[0] is the reference.
    gap_checks : DataFrame from gap_check_table.
    a_to_b : DataFrame from a_to_b_table.
    n_unets : int, number of U-Nets trained (0 if none).
    symmetry_results : dict from structure.symmetry_test, or None.
    quick_test : bool, adds a warning that the numbers are not results.

    Returns
    -------
    None. Prints.
    """
    position_errors, atom_errors, line_errors, reference_method = errors["position"], errors["atom"], errors["line"], methods[0]
    if quick_test:
        print("QUICK TEST: shortened training and few images. These numbers are not results.\n")
    if symmetry_results:
        print("Is the structure symmetric? (structure.symmetry_test)")
        for label, result in symmetry_results.items():
            print(f"  {label}: {result['result']}, difference {result['difference (pm)']:+.2f} pm {result['interval (pm)']}")
    print(f"\nRule-based fits scored: {', '.join(RULE_BASED_NAME[fit] for fit in SETTINGS['RULE_BASED_FITS'])}. Reference: {reference_method}.")
    print(f"U-Nets trained on: {SETTINGS['UNET_TRAIN_ON']} ({n_unets} network(s)).")
    for set_name in ("B", "A"):                                                # B first: the document's main comparison
        print(f"\n=== Set {set_name}{' (main comparison)' if set_name == 'B' else ' (favours the U-Net)'} ===")
        print("Which method shows less outer Se pull?")                         # [Doc §3 p.3 Stage 5]
        set_errors = position_errors[position_errors.set == set_name]
        for method in methods[1:]:
            for layer in ("L1", "L5"):
                layer_errors = set_errors[set_errors.layer == layer]
                results = {name: confidence_interval(layer_errors.inward[layer_errors.method == name], layer_errors.image[layer_errors.method == name]) for name in (reference_method, method)}
                print(f"  {layer}: {reference_method} {results[reference_method]['mean']:+.2f} pm, {method} {results[method]['mean']:+.2f} pm. "
                      f"Smaller: {smaller_bias(results[reference_method], results[method], reference_method, method)}")
        print("Are the van der Waals gaps real? (size, intensity and lanes)")
        for method in methods:
            print(f"  {method}: {gap_checks.loc[(set_name, method), 'pass all three']} of {gap_checks.loc[(set_name, method), 'gaps by size']} gaps pass all three checks, "
                  f"{gap_checks.loc[(set_name, method), 'doubtful gaps']} doubtful")
        gap_atom_set = atom_errors[(atom_errors.kind == "vdW gap") & (atom_errors.set == set_name)]
        gap_line_set = line_errors[(line_errors.kind == "vdW gap") & (line_errors.set == set_name)]
        print("vdW gap error, atom to atom:", ", ".join(f"{method} {confidence_interval(group.error, group.image)['mean']:+.2f} pm" for method, group in gap_atom_set.groupby("method", sort=False)))
        print("vdW gap error, line to line:", ", ".join(f"{method} {confidence_interval(group.error, group.image)['mean']:+.2f} pm" for method, group in gap_line_set.groupby("method", sort=False)))
    print("\nWhich method loses more accuracy from A to B? (c-axis RMS error, B minus A)")
    for method in methods:
        row = a_to_b.loc[("c-axis RMS error (pm)", method)]
        print(f"  {method}: {row['set A']:.2f} -> {row['set B']:.2f} pm, change {row['change B - A']:+.2f} pm {row['interval']} ({row['result']})")
    check_methods = [method for method in methods if "B-trained" in method]
    if check_methods:                                                          # the check network, trained on set-B-style images
        print("\nCheck: does a U-Net trained on set-B-style images keep its accuracy on set B? (missed columns on set B)")
        for method in methods[2:]:
            print(f"  {method}: c-axis RMS error B {a_to_b.loc[('c-axis RMS error (pm)', method), 'set B']:.2f} pm, missed on B {a_to_b.loc[('missed columns (%)', method), 'set B']:.2f}%")
        print("  If the B-trained network does well on set B and the set-A networks don't, the loss comes from the training images, not from the network.")
    if n_unets - len(check_methods) > 1:
        print("\nCompare the set-A U-Nets with each other: differences between them come only from training luck.")
    elif n_unets - len(check_methods) == 1:
        print("\nOnly one U-Net was trained. Use SEEDS=(1, 2, 3) to check that the answer doesn't depend on training luck.")
    print("These conclusions apply only to the simulated conditions [Doc §5 p.6].")
