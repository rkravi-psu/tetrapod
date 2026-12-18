"""
Every figure of the pipeline. [Figures of notebook sections 3-10]

The numbers behind each figure come from the other modules; these functions
only draw. Each one shows the figure (inside Jupyter) and, where the
notebook saved it, saves it as a .png in the working folder. With plain
`python` nothing pops up: the figures are saved and closed.

Plot style: starting peaks cyan +, centre of mass magenta rings, final fit
lime dots with a black edge; in-plane cyan, out-of-plane magenta, vdW gap
orange, doubtful red.

Needs: numpy, pandas, matplotlib, and config.py, data.py, geometry.py,
stats.py, distances.py, simple_model.py (plot_set_a_example only).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt                    # figures
from matplotlib.collections import LineCollection  # many coloured lines, for the distance maps
from matplotlib.colors import ListedColormap       # colours of the label maps

from in2se3.config import KIND_COLOR, KINDS, LAYER_COLOR, LAYER_NAMES, METHOD_COLORS, SETTINGS, SPACING_NAMES
from in2se3.data import known_columns
from in2se3.distances import all_measured_pairs, file_tag, measured_pairs, measured_steps
from in2se3.geometry import column_brightness, layer_steps, step_numbers_after_gap
from in2se3.stats import confidence_interval


def _finish(fig, save_as=None):
    """Save the figure if a file name is given, show it, then close it so figures don't pile up in memory."""
    if save_as:
        fig.savefig(save_as, dpi=150)
    plt.show()
    plt.close(fig)


def method_colors(methods):
    """One colour per method, in order: {method: colour}."""
    return dict(zip(methods, METHOD_COLORS))


def plot_known_positions(dataset, image_ids):
    """
    labels.csv drawn on a few training images: a check by eye. [Notebook section 3]

    The marks should sit on the bright spots, and the brightness ratio in
    each title should be well above 1.

    Parameters
    ----------
    dataset : dict, the training dataset.
    image_ids : up to three image numbers (training images).
    """
    fig, axes = plt.subplots(1, len(image_ids), figsize=(5 * len(image_ids), 5.4), squeeze=False)
    for axis, image_id in zip(axes[0], image_ids):
        image, known = dataset["images"][image_id], known_columns(dataset, image_id)
        brightness_ratio = image[known.y.round().astype(int), known.x.round().astype(int)].mean() / image.mean()   # brightness at the marks / average
        axis.imshow(image, cmap="gray")
        for layer in LAYER_NAMES:
            axis.plot(*known.loc[known.layer == layer, ["x", "y"]].to_numpy().T, "o", mfc="none", mew=1.6, ms=9, color=LAYER_COLOR[layer], label=layer)
        axis.set(title=f"image {image_id}: {dataset['info'].thickness_nm[image_id]:.0f} nm, "
                       f"{dataset['info'].dose_group[image_id]}, brightness ratio {brightness_ratio:.1f}", xticks=[], yticks=[])
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False); plt.tight_layout()
    _finish(fig)


def plot_known_spacings(known_distance_table):
    """
    Histograms of the four known spacings inside a QL, kept separate. [Notebook section 5]

    Parameters
    ----------
    known_distance_table : DataFrame from structure.known_distances.
    """
    out_of_plane_A = known_distance_table.distance_A[known_distance_table.kind == "out-of-plane"]
    fig, axis = plt.subplots(figsize=(8, 3.6))
    for spacing, colour in zip(SPACING_NAMES, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")):
        axis.hist(known_distance_table.distance_A[known_distance_table.layer_pair == spacing],
                  bins=np.arange(out_of_plane_A.min() - 0.05, out_of_plane_A.max() + 0.05, 0.01), histtype="step", lw=2, color=colour, label=spacing)
    axis.set(xlabel="known spacing along c (Å)", ylabel="number of pairs", title="The four spacings inside a quintuple layer, kept separate")
    axis.legend(frameon=False); axis.spines[["top", "right"]].set_visible(False); plt.tight_layout()
    _finish(fig)


def plot_set_a_example(set_a, set_b, image_id):
    """
    One test image in set A (simple model) and set B (dataset), and the set-A
    probe on a log scale, showing its tails. [Notebook section 6b]

    Parameters
    ----------
    set_a, set_b : datasets (set_a from simple_model.build_set_a).
    image_id : int, a test image.
    """
    from in2se3.simple_model import PROBE_RADIUS_A, probe_for_fwhm               # imported here so other figures need no set-A code
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for axis, (title, image) in zip(axes[:2], (("set A (simple model)", set_a["images"][image_id]), ("set B (dataset)", set_b["images"][image_id]))):
        axis.imshow(image, cmap="gray"); axis.set(title=f"{title}, image {image_id}", xticks=[], yticks=[])
    axes[2].semilogy(PROBE_RADIUS_A, probe_for_fwhm(set_a["info"].probe_fwhm_A[image_id]), color="#2a78d6")
    axes[2].set(xlabel="distance from column (Å)", ylabel="probe intensity", title=f"probe, FWHM {set_a['info'].probe_fwhm_A[image_id]:.2f} Å", ylim=(1e-4, 1.5))
    axes[2].spines[["top", "right"]].set_visible(False); plt.tight_layout()
    _finish(fig)


def plot_atomap_steps(image, smoothed, peaks_xy, center_of_mass_xy, fitted_xy, suspect=None):
    """
    The Atomap steps on one image: original and smoothed, then starting
    peaks (cyan +), centre of mass (magenta rings) and the final Gaussian fit
    (lime dots), with mpfit's suspect columns as red crosses. [Notebook 7.1-7.5]

    Parameters
    ----------
    image : 2D array, original image.
    smoothed : 2D array from atomap_finder.smooth_image.
    peaks_xy, center_of_mass_xy, fitted_xy : (N, 2) arrays of (x, y).
    suspect : (M,) bool array for fitted_xy, or None.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(image, cmap="gray"); axes[0].set_title("original")
    axes[1].imshow(smoothed, cmap="gray"); axes[1].set_title(f"smoothed, sigma = {SETTINGS['SMOOTH_PX']} px")
    axes[2].imshow(image, cmap="gray")
    axes[2].plot(peaks_xy[:, 0], peaks_xy[:, 1], "+", color="cyan", ms=8, label=f"peak ({len(peaks_xy)})")
    axes[2].scatter(center_of_mass_xy[:, 0], center_of_mass_xy[:, 1], s=60, facecolors="none", edgecolors="magenta", linewidths=1.2, label="centre of mass")
    axes[2].scatter(fitted_xy[:, 0], fitted_xy[:, 1], s=14, c="lime", edgecolors="k", linewidths=0.5, label="Gaussian fit", zorder=3)
    if suspect is not None and np.any(suspect):
        axes[2].scatter(*fitted_xy[suspect].T, s=90, marker="x", c="red", label="mpfit suspect")
    axes[2].legend(loc="upper right")
    for axis in axes:
        axis.axis("off")
    _finish(fig)


def draw_axes_arrows(axis, positions_px, along_unit, across_unit, image_shape):
    """
    Draw the in-plane (u, lime) and c-axis (magenta) directions from the
    centre of the columns, a quarter of the image long.

    Parameters
    ----------
    axis : matplotlib Axes showing the image.
    positions_px : (N, 2) array of (x, y).
    along_unit, across_unit : (2,) unit vectors.
    image_shape : (height, width).

    Returns
    -------
    None.
    """
    centre_px, arrow_length_px = positions_px.mean(0), 0.25 * min(image_shape)
    for unit, label, colour in ((along_unit, "u (in-plane)", "lime"), (across_unit, "c (across)", "magenta")):
        axis.arrow(*centre_px, *(unit * arrow_length_px), color=colour, width=1.5, head_width=6)
        axis.text(*(centre_px + unit * arrow_length_px * 1.15), label, color=colour)


def plot_walkthrough(walk, method):
    """
    The Stage 3 steps on one image, one panel each: columns coloured by
    layer with the axes, nearest-neighbour pairs, pairs by type (red =
    doubtful), the vdW gap atom to atom, and the vdW gap line to line.
    [Notebook 8.1-8.6 and 9.7-9.11]

    Parameters
    ----------
    walk : dict from distances.walkthrough.
    method : str, used in the titles.
    """
    image, positions_px, pairs = walk["image"], walk["positions_px"], walk["pairs"]
    fig, axes = plt.subplots(1, 5, figsize=(30, 6.4))
    for axis in axes:
        axis.imshow(image, cmap="gray", alpha=1.0 if axis is axes[0] else 0.6); axis.set(xticks=[], yticks=[])
    axes[0].scatter(*positions_px.T, c=walk["layer_index"], cmap="tab10", s=25, edgecolors="k", linewidths=0.5)
    draw_axes_arrows(axes[0], positions_px, walk["along_unit"], walk["across_unit"], image.shape)
    axes[0].set_title(f"{method}: columns coloured by layer")

    same_layer, next_layer = pairs[pairs.kind == "in-plane"], pairs[pairs.kind != "in-plane"]
    axes[1].add_collection(LineCollection(np.stack([positions_px[same_layer.column_a], positions_px[same_layer.column_b]], 1), colors="cyan", linewidths=2, label="same layer"))
    axes[1].add_collection(LineCollection(np.stack([positions_px[next_layer.column_a], positions_px[next_layer.column_b]], 1), colors="magenta", linewidths=2, label="next layer"))
    axes[1].legend(loc="upper right"); axes[1].set_title("nearest-neighbour pairs")

    for kind, group in pairs.groupby("kind"):
        axes[2].add_collection(LineCollection(np.stack([positions_px[group.column_a], positions_px[group.column_b]], 1), colors=KIND_COLOR.get(kind, "red"), linewidths=2, label=kind))
    axes[2].legend(loc="upper right"); axes[2].set_title("pairs by type")

    gap_pairs = pairs[pairs.kind == "vdW gap"]
    if len(gap_pairs):
        gap_lines = LineCollection(np.stack([positions_px[gap_pairs.column_a], positions_px[gap_pairs.column_b]], 1),
                                   array=gap_pairs.distance_A.to_numpy(), cmap="viridis", linewidths=3)
        axes[3].add_collection(gap_lines); fig.colorbar(gap_lines, ax=axes[3], label="gap along c (Å)", shrink=0.8)
    axes[3].set_title("vdW gap, atom to atom")

    line_ends_A = np.array([walk["along_A"].min(), walk["along_A"].max()])
    for step in walk["gap_steps"]:
        for layer in (step, step + 1):
            height_A = walk["across_A"][walk["layer_index"] == layer].mean()
            line_xy_px = (np.outer(line_ends_A, walk["along_unit"]) + height_A * walk["across_unit"]) / walk["pixel_size_A"]   # back to pixels
            axes[4].plot(line_xy_px[:, 0], line_xy_px[:, 1], color="orange", lw=2)
    axes[4].set_title("vdW gap, line to line")
    for axis in axes[1:]:
        axis.scatter(*positions_px.T, s=14, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
    plt.tight_layout()
    _finish(fig)


def maps_and_histograms(eval_set, method, image_id, test_ids, run_name):
    """
    Distance maps for one image and histograms for all test images
    (Checkpoint 3). [Doc §3 p.3 Stage 3] Saved as
    maps_<run>_set<set>_<method>.png.

    Read these with the Level 1 and gap-check tables open. Doubtful steps and
    missed columns are left out, so if a method misses many columns or
    rejects many gaps, its maps and histograms describe only the parts of the
    crystal it found cleanly, and its spread looks smaller than it would be.

    Parameters
    ----------
    eval_set : dict from scoring.make_eval_set.
    method : str, a key of eval_set["found"].
    image_id : int, the test image to map.
    test_ids : array of test image numbers (the histograms).
    run_name : str, used in the file name.

    Returns
    -------
    DataFrame, one row per kind: count, mean (Å) and spread, SD (pm), over
    all test images. Doubtful steps are not included.
    """
    images, set_name = eval_set["data"]["images"], eval_set["name"]
    found_xy, image_pairs = measured_pairs(eval_set, method, image_id)
    every_pair = all_measured_pairs(eval_set, method, test_ids)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), gridspec_kw=dict(height_ratios=(2.6, 1)), layout="constrained")
    for column, kind in enumerate(KINDS):
        map_pairs, histogram_pairs = image_pairs[image_pairs.kind == kind], every_pair[every_pair.kind == kind]
        axes[0, column].imshow(images[image_id], cmap="gray", alpha=0.6)
        axes[0, column].set(title=f"{kind} distance, image {image_id}", xticks=[], yticks=[])
        if len(map_pairs):
            lines = LineCollection(np.stack([found_xy[map_pairs.column_a], found_xy[map_pairs.column_b]], 1),
                                   array=map_pairs.distance_A.to_numpy(), cmap="viridis", linewidths=3)
            axes[0, column].add_collection(lines); fig.colorbar(lines, ax=axes[0, column], label="distance (Å)", shrink=0.95)
        if len(histogram_pairs):
            low, high = np.percentile(histogram_pairs.distance_A, (0.5, 99.5))
            axes[1, column].hist(histogram_pairs.distance_A, bins=70, range=(low - 0.03, high + 0.03), color="#2a78d6")
        axes[1, column].set(xlabel="distance (Å)", ylabel="pairs, all test images"); axes[1, column].spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{method}, set {set_name}")
    _finish(fig, f"maps_{run_name}_set{set_name}_{file_tag(method)}.png")
    summary = every_pair[every_pair.kind.isin(KINDS)].groupby("kind").distance_A.agg(["count", "mean", "std"])
    summary["std"] *= 100
    return summary.rename(columns={"mean": "mean (Å)", "std": "spread, SD (pm)"}).round(3)


def line_maps_and_histograms(eval_set, method, image_id, test_ids, run_name):
    """
    Line-to-line distance map for one image and histograms for all test
    images of the active set. [Doc §3 p.3 Stage 3, line to line]
    Saved as line_maps_<run>_set<set>_<method>.png.

    Out-of-plane spacings are numbered 1-4 after each vdW gap, counted
    along c, so the four spacings inside a QL get their own histograms
    instead of being mixed. For centrosymmetric β-In₂Se₃ spacing 1 equals 4
    and 2 equals 3. For α-In₂Se₃, spacing 1 is L1-L2 or L4-L5 depending on
    which way c points in that image. Line to line averages along a whole
    layer: more precise, but it hides any change in only part of a layer.
    Atom to atom (maps_and_histograms) stays the main result.

    Parameters
    ----------
    eval_set : dict from scoring.make_eval_set.
    method : str, a key of eval_set["found"].
    image_id : int, the test image to map.
    test_ids : array of test image numbers (the histograms).
    run_name : str, used in the file name.

    Returns
    -------
    DataFrame, one row per spacing (out-of-plane 1-4 and vdW gap): lines,
    mean (Å) and SD (pm), line to line, beside the atom-to-atom mean and SD.
    """
    images, set_name = eval_set["data"]["images"], eval_set["name"]
    all_steps, _ = measured_steps(eval_set, method, test_ids)
    all_steps["number"] = np.concatenate([step_numbers_after_gap(group.kind) for _, group in all_steps.groupby("image", sort=False)])
    every_pair = all_measured_pairs(eval_set, method, test_ids)

    found_xy, _ = measured_pairs(eval_set, method, image_id)
    pixel_size_A = eval_set["data"]["info"].pixel_size_A[image_id]
    steps, (along_unit, across_unit, image_layer_index), _ = layer_steps(found_xy, pixel_size_A, column_brightness(images[image_id], found_xy))
    along_A, across_A = found_xy @ along_unit * pixel_size_A, found_xy @ across_unit * pixel_size_A
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw=dict(width_ratios=(1.15, 1, 1)), layout="constrained")
    axes[0].imshow(images[image_id], cmap="gray", alpha=0.6)
    segments, values = [], []
    for layer in range(len(steps)):
        if steps.kind[layer] not in KINDS or min((image_layer_index == layer).sum(), (image_layer_index == layer + 1).sum()) < SETTINGS["MIN_LINE"]:
            continue
        members = image_layer_index == layer
        height_A = across_A[members].mean()
        ends_A = np.array([along_A[members].min(), along_A[members].max()])
        segments.append((np.outer(ends_A, along_unit) + height_A * across_unit) / pixel_size_A)
        values.append(steps.line_to_line_A[layer])
    if segments:
        lines = LineCollection(segments, array=np.array(values), cmap="viridis", linewidths=4)
        axes[0].add_collection(lines); fig.colorbar(lines, ax=axes[0], label="spacing to the next line (Å)", shrink=0.9)
    axes[0].set(title=f"line to line, image {image_id}", xticks=[], yticks=[])

    summary_rows = {}
    out_of_plane = all_steps[(all_steps.kind == "out-of-plane") & all_steps.number.between(1, 4)].dropna(subset=["line_to_line_A"])
    for number, colour in zip(range(1, 5), ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")):
        values_A = out_of_plane.line_to_line_A[out_of_plane.number == number]
        if len(values_A):
            axes[1].hist(values_A, bins=40, density=True, histtype="step", lw=2, color=colour, label=f"spacing {number}")
            summary_rows[f"out-of-plane {number}"] = {"lines": len(values_A), "line: mean (Å)": values_A.mean(), "line: SD (pm)": values_A.std() * 100}
    atom_out_of_plane = every_pair.distance_A[every_pair.kind == "out-of-plane"]
    if len(atom_out_of_plane):
        axes[1].hist(atom_out_of_plane, bins=80, color="#898781", alpha=0.25, density=True, label="atom to atom (all four)")
    axes[1].set(xlabel="out-of-plane spacing along c (Å)", ylabel="density", title="out-of-plane, line to line by position in the QL")
    axes[1].legend(frameon=False, fontsize=8)

    gap_lines_A = all_steps.line_to_line_A[all_steps.kind == "vdW gap"].dropna()
    atom_gaps_A = every_pair.distance_A[every_pair.kind == "vdW gap"]
    if len(atom_gaps_A):
        bins = np.linspace(*np.percentile(atom_gaps_A, (0.5, 99.5)) + np.array([-0.03, 0.03]), 50)
        axes[2].hist(atom_gaps_A, bins=bins, density=True, color="#898781", alpha=0.35, label="atom to atom")
        axes[2].hist(gap_lines_A, bins=bins, density=True, histtype="step", lw=2, color="#eb6834", label="line to line")
        summary_rows["vdW gap"] = {"lines": len(gap_lines_A), "line: mean (Å)": gap_lines_A.mean(), "line: SD (pm)": gap_lines_A.std() * 100,
                                   "atom: mean (Å)": atom_gaps_A.mean(), "atom: SD (pm)": atom_gaps_A.std() * 100}
    axes[2].set(xlabel="vdW gap along c (Å)", ylabel="density", title="vdW gap, both ways"); axes[2].legend(frameon=False)
    for axis in axes[1:]:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{method}, set {set_name}")
    _finish(fig, f"line_maps_{run_name}_set{set_name}_{file_tag(method)}.png")
    if len(atom_out_of_plane):
        summary_rows["out-of-plane, all four"] = {"atom: mean (Å)": atom_out_of_plane.mean(), "atom: SD (pm)": atom_out_of_plane.std() * 100}
    return pd.DataFrame(summary_rows).T.round(3)


def plot_gap_histograms(histograms):
    """
    vdW gap of every method, atom to atom (magenta) and line to line
    (orange). Expect about the same mean both ways, with a narrower
    line-to-line histogram. [Notebook 8.6.5 and 9.12]

    Parameters
    ----------
    histograms : dict from distances.gap_summary.
    """
    methods = list(histograms)
    atoms_all = pd.concat([atoms for atoms, _ in histograms.values()])
    if len(atoms_all) == 0:
        print("No accepted vdW gaps to plot.")
        return
    histogram_bins = np.linspace(*np.percentile(atoms_all, (0.5, 99.5)) + np.array([-0.03, 0.03]), 60)
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 4), sharey=True, squeeze=False)
    for axis, method in zip(axes[0], methods):
        axis.hist(histograms[method][0], bins=histogram_bins, density=True, alpha=0.5, color="magenta", label="atom to atom")
        axis.hist(histograms[method][1], bins=histogram_bins, density=True, alpha=0.6, color="orange", label="line to line")
        axis.set(title=method, xlabel="vdW gap along c (Å)"); axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("density"); axes[0, 0].legend(frameon=False); plt.tight_layout()
    _finish(fig)


def plot_training_labels(arrays, image_ids, count=3):
    """
    A few training images and their label maps (orange In, blue Se). [Notebook 9.1]

    Parameters
    ----------
    arrays : dict from unet.training_arrays.
    image_ids : the image numbers of arrays["train_images"], for the titles.
    count : int, how many to show.
    """
    count = min(count, len(arrays["train_images"]))
    fig, axes = plt.subplots(2, count, figsize=(3.4 * count, 6.8), squeeze=False)
    for column in range(count):
        axes[0, column].imshow(arrays["train_images"][column], cmap="gray"); axes[0, column].set(title=f"image {image_ids[column]}", xticks=[], yticks=[])
        axes[1, column].imshow(arrays["train_labels"][column], cmap=ListedColormap(["#e8e8e4", "#eb6834", "#2a78d6"]), vmin=0, vmax=2)
        axes[1, column].set(title="label: orange In, blue Se", xticks=[], yticks=[])
    plt.tight_layout()
    _finish(fig)


def plot_unet_prediction(image, probabilities):
    """
    The U-Net on one image: the image, P(In) and P(Se), and the regions above
    the threshold with their centres. [Notebook 9.4 and 9.5]

    Parameters
    ----------
    image : 2D array.
    probabilities : (H, W, 3) array from unet.predict_probabilities.
    """
    from in2se3.unet import region_centers, threshold_regions                  # imported here so other figures need no PyTorch
    print(probabilities.shape, f"probabilities add up to {probabilities.sum(-1).mean():.3f} per pixel")
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    axes[0].imshow(image, cmap="gray"); axes[0].set_title("image")
    for axis, element in zip(axes[1:3], ("In", "Se")):
        shown = axis.imshow(probabilities[..., SETTINGS["CLASSES"].index(element)], cmap="magma", vmin=0, vmax=1)
        axis.set_title(f"P({element})"); fig.colorbar(shown, ax=axis, shrink=0.8)
    axes[3].imshow(image, cmap="gray")
    for element, colour in (("In", "magenta"), ("Se", "cyan")):
        probability_map, region_labels, n_regions = threshold_regions(probabilities, element)
        axes[3].contour(probability_map > SETTINGS["THRESHOLD"], levels=[0.5], colors=colour, linewidths=0.8)   # region outlines
        centres_yx = region_centers(probability_map, region_labels, n_regions)
        axes[3].scatter(centres_yx[:, 1], centres_yx[:, 0], s=18, c=colour, edgecolors="k", linewidths=0.5, label=f"{element}: {n_regions} columns")
    axes[3].legend(loc="upper right"); axes[3].set_title("regions above the threshold and their centres")
    for axis in axes:
        axis.axis("off")
    _finish(fig)


def plot_level2(position_errors, methods, run_name):
    """
    c-axis bias per layer with 95% intervals, set A and set B side by side.
    + = toward L5, so a pull of outer Se toward In shows as + at L1 and - at
    L5. [Notebook 10.5] Saved as level2_localization_<run>.png.

    Parameters
    ----------
    position_errors : DataFrame, errors["position"] from scoring.collect_errors.
    methods : sequence of method names.
    run_name : str.
    """
    set_names, colors = tuple(position_errors.set.unique()), method_colors(methods)
    fig, axes = plt.subplots(1, len(set_names), figsize=(7 * len(set_names), 3.8), sharey=True, sharex=True, squeeze=False)
    for axis, set_name in zip(axes[0], set_names):
        set_errors = position_errors[position_errors.set == set_name]
        for method_number, method in enumerate(methods):
            results = [confidence_interval(group["c-axis"], group.image)
                       for group in (set_errors[(set_errors.method == method) & (set_errors.layer == layer)] for layer in LAYER_NAMES)]
            y_positions = np.arange(5) + 0.12 * (method_number - (len(methods) - 1) / 2)   # small offset so markers don't overlap
            axis.errorbar([result["mean"] for result in results], y_positions,
                          xerr=[[result["mean"] - result["low"] for result in results], [result["high"] - result["mean"] for result in results]],
                          fmt="osD^v<"[method_number % 6], color=colors[method], capsize=3, label=method)
        axis.axvline(0, color="#898781", lw=1)
        axis.set(title=f"set {set_name}", yticks=range(5), yticklabels=("L1 outer Se", "L2 In", "L3 centre Se", "L4 In", "L5 outer Se"),
                 xlabel="c-axis bias (pm), positive = toward L5. Bars: 95% interval")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].invert_yaxis(); axes[0, -1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); plt.tight_layout()
    _finish(fig, f"level2_localization_{run_name}.png")


def plot_thickness(position_errors, methods, run_name):
    """
    Pull of outer Se toward In by thickness, set B. [Notebook 10.10]
    Saved as thickness_<run>.png.

    Parameters
    ----------
    position_errors : DataFrame, errors["position"] from scoring.collect_errors.
    methods : sequence of method names.
    run_name : str.
    """
    colors = method_colors(methods)
    outer_se_errors = position_errors[position_errors.layer.isin(["L1", "L5"]) & (position_errors.set == "B")]   # thickness and dose describe set B
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for axis, layer in zip(axes, ("L1", "L5")):
        for method_number, method in enumerate(methods):
            group = outer_se_errors[(outer_se_errors.layer == layer) & (outer_se_errors.method == method)]
            per_thickness = {thickness: confidence_interval(rows.inward, rows.image) for thickness, rows in group.groupby("thickness_nm")}
            axis.errorbar(np.array(list(per_thickness)) + 0.5 * method_number, [result["mean"] for result in per_thickness.values()],
                          yerr=[result["high"] - result["mean"] for result in per_thickness.values()],
                          fmt="osD^v"[method_number % 5] + "-", color=colors[method], capsize=3, label=method)
        axis.axhline(0, color="#898781", lw=1); axis.set(title=f"outer Se, {layer}", xlabel="thickness (nm)"); axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("pull toward In (pm)"); axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); plt.tight_layout()
    _finish(fig, f"thickness_{run_name}.png")


def plot_comparison(plot_table, methods, set_names, run_name):
    """
    The comparison figure (deliverable): the headline measures of every
    method on set A and set B, with 95% intervals. [Notebook 10.11]
    Saved as comparison_<run>.png.

    Parameters
    ----------
    plot_table : DataFrame from scoring.comparison_table.
    methods : sequence of method names.
    set_names : sequence of set names, e.g. ("A", "B").
    run_name : str.
    """
    colors, measures = method_colors(methods), plot_table.measure.unique()
    fig, axes = plt.subplots(1, len(measures), figsize=(5.2 * len(measures), 4), layout="constrained", squeeze=False)
    for axis, measure in zip(axes[0], measures):
        for method_number, method in enumerate(methods):
            rows = plot_table[(plot_table.measure == measure) & (plot_table.method == method)].set_index("set").reindex(set_names)
            x_positions = np.arange(len(set_names)) + 0.12 * (method_number - (len(methods) - 1) / 2)
            axis.errorbar(x_positions, rows["mean"], yerr=[rows["mean"] - rows["low"], rows["high"] - rows["mean"]],
                          fmt="osD^v<"[method_number % 6], color=colors[method], capsize=3, label=method)
        axis.axhline(0, color="#898781", lw=1)
        axis.set(xticks=range(len(set_names)), xticklabels=[f"set {set_name}" for set_name in set_names], title=measure, xlim=(-0.6, len(set_names) - 0.4))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, -1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle(f"{' vs '.join(methods)} on set A (simple model) and set B (dataset). Bars: 95% interval")
    _finish(fig, f"comparison_{run_name}.png")


def plot_training_history(history, title="U-Net training", save_as=None):
    """
    Training and validation loss of every pass, with the pass whose weights
    were kept. A validation loss that follows the training loss down means
    the network learns what carries over to unseen images; one that turns
    up while the training loss keeps falling means over-fitting (early
    stopping keeps the weights from before the turn).

    Parameters
    ----------
    history : DataFrame with epoch, training_loss, validation_loss (model.history
        from unet.train_unet).
    title : str.
    save_as : str or None, file name for a .png.
    """
    if len(history) == 0:
        print("No training history: the weights were loaded from a file saved without one. Retrain to see the loss curves.")
        return
    best_row = history.loc[history.validation_loss.idxmin()]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(history.epoch, history.training_loss, "o-", color="#2a78d6", ms=4, label="training loss")
    axis.plot(history.epoch, history.validation_loss, "s-", color="#eb6834", ms=4, label="validation loss (unseen images)")
    axis.axvline(best_row.epoch, color="#898781", ls="--", lw=1, label=f"kept: pass {int(best_row.epoch)}, validation {best_row.validation_loss:.4f}")
    axis.set(xlabel="pass (epoch)", ylabel="cross-entropy loss", yscale="log", title=title)
    axis.legend(frameon=False); axis.spines[["top", "right"]].set_visible(False); plt.tight_layout()
    _finish(fig, save_as)


def plot_confusion_matrix(confusion, title="Pixel classes, validation images", save_as=None):
    """
    Confusion matrix of the U-Net's pixel classes: each row (true class) is
    divided by its total, so the diagonal is the recall of each class. The
    pixel counts are written in every cell.

    Parameters
    ----------
    confusion : DataFrame from unet.segmentation_scores.
    title : str.
    save_as : str or None, file name for a .png.
    """
    counts = confusion.to_numpy()
    shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    fig, axis = plt.subplots(figsize=(4.8, 4.2))
    shown = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for row in range(counts.shape[0]):
        for column in range(counts.shape[1]):
            axis.text(column, row, f"{shares[row, column]:.3f}\n({counts[row, column]:,})", ha="center", va="center", fontsize=8,
                      color="white" if shares[row, column] > 0.5 else "black")
    axis.set(xticks=range(len(confusion.columns)), xticklabels=confusion.columns, yticks=range(len(confusion.index)), yticklabels=confusion.index,
             xlabel="predicted class", ylabel="true class (label disks)", title=title)
    fig.colorbar(shown, ax=axis, shrink=0.8, label="share of the true class"); plt.tight_layout()
    _finish(fig, save_as)


def plot_found_columns(image, known_table, found_by_method, pixel_size_A, title="", save_as=None):
    """
    The columns found by one or more methods on the same image, one panel
    per method, next to the known positions: found In magenta and Se cyan
    dots, known columns that were missed as red crosses, found columns that
    match no known column as orange squares (matching within MATCH_A, as in
    the scoring). Only columns away from the border are marked as missed or
    false.

    Parameters
    ----------
    image : 2D array.
    known_table : DataFrame from data.known_columns (x, y, element, layer).
    found_by_method : dict {method name: DataFrame with x, y, element}.
    pixel_size_A : float, Å per pixel.
    title : str, put before each panel title (e.g. "set B, image 12").
    save_as : str or None, file name for a .png.
    """
    from in2se3.geometry import away_from_border, match_to_known
    known_xy = known_table[["x", "y"]].to_numpy()
    known_scored = away_from_border(known_xy, image.shape, pixel_size_A)
    fig, axes = plt.subplots(1, len(found_by_method), figsize=(6 * len(found_by_method), 6.2), squeeze=False)
    for axis, (method, found) in zip(axes[0], found_by_method.items()):
        found_xy = found[["x", "y"]].to_numpy()
        partner = match_to_known(found_xy, known_xy, pixel_size_A)
        found_is_real = np.zeros(len(found_xy), bool); found_is_real[partner[partner >= 0]] = True
        missed = (partner < 0) & known_scored
        false = ~found_is_real & away_from_border(found_xy, image.shape, pixel_size_A)
        axis.imshow(image, cmap="gray")
        for element, colour in (("In", "magenta"), ("Se", "cyan")):
            rows = found.element.to_numpy() == element
            axis.scatter(found_xy[rows, 0], found_xy[rows, 1], s=14, c=colour, edgecolors="k", linewidths=0.4, label=f"found {element}", zorder=3)
        axis.scatter(*known_xy[missed].T, s=70, marker="x", c="red", linewidths=1.5, label=f"missed ({missed.sum()})", zorder=4)
        axis.scatter(*found_xy[false].T, s=70, marker="s", facecolors="none", edgecolors="orange", linewidths=1.5, label=f"false ({false.sum()})", zorder=4)
        axis.set(title=f"{title}{', ' if title else ''}{method}: {len(found)} columns", xticks=[], yticks=[])
        axis.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    _finish(fig, save_as)
