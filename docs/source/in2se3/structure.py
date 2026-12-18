"""
Checks and measurements on the KNOWN positions. [Notebook sections 4 check, 4b and 5]

Nothing here uses a found position. Only training and validation images are
used, never the test images.

- check_layer_angles: is the layer angle found correctly? In-plane
  neighbours must have the same layer name in labels.csv.
- derive_geometry_thresholds (4b): the three geometry thresholds are
  measured from the known layers instead of chosen by hand, so α-In₂Se₃ (four
  different spacings, §2 p.2) works as well as β.
- known_distances + symmetry_test (5): is the structure symmetric? Measured,
  not assumed. All four out-of-plane spacings are measured separately and
  compared within each image, which cancels that image's stretching.

Needs: numpy, pandas, and config.py, geometry.py, stats.py.
"""
import numpy as np
import pandas as pd

from in2se3.config import SETTINGS
from in2se3.geometry import find_pairs, known_geometry
from in2se3.stats import compare_within_images, confidence_interval


def known_geometry_by_image(dataset, image_ids):
    """
    known_geometry for many images.

    Parameters
    ----------
    dataset : dict, one dataset.
    image_ids : array of image numbers.

    Returns
    -------
    dict {image_id: geometry dict from geometry.known_geometry}.
    """
    return {image_id: known_geometry(dataset, image_id) for image_id in image_ids}


def check_layer_angles(geometry_by_image):
    """
    Check that the layer angle found from the KNOWN positions agrees with the
    layer names in labels.csv: in-plane neighbours must share a layer name.

    Parameters
    ----------
    geometry_by_image : dict from known_geometry_by_image (training and
        validation images only, never the test images).

    Returns
    -------
    list of int, the images where the direction looks wrong (also printed).
    """
    share_same_layer = []
    for image_id, geometry in geometry_by_image.items():
        in_plane_pairs = find_pairs(geometry["positions_px"], geometry["pixel_size_A"], geometry["brightness"])
        in_plane_pairs = in_plane_pairs[in_plane_pairs.kind == "in-plane"]
        layer_names = geometry["known_table"].layer.to_numpy()
        share_same_layer.append((layer_names[in_plane_pairs.column_a] == layer_names[in_plane_pairs.column_b]).mean())
    layer_angles_deg = np.array([np.degrees(np.arctan2(g["along_unit"][1], g["along_unit"][0])) % 180 for g in geometry_by_image.values()])
    print(f"Angles range from {layer_angles_deg.min():.0f} to {layer_angles_deg.max():.0f} degrees (0 and 180 both mean horizontal).")
    print(f"Layer direction correct in {np.mean(np.array(share_same_layer) > 0.99):.1%} of {len(share_same_layer)} images.")
    print(f"Rows are evenly bright in {np.mean([g['row_mixing'] < 0.5 for g in geometry_by_image.values()]):.1%} of images. This check needs no labels.")
    wrong_angle_images = [int(image_id) for image_id, share in zip(geometry_by_image, share_same_layer) if share <= 0.99]
    if wrong_angle_images:
        print("  Check these images:", wrong_angle_images[:20])
    return wrong_angle_images


def known_layer_spacings(geometry):
    """
    Line-to-line spacing between every pair of neighbouring known layers of
    one image, named from labels.csv. [Data]

    With one shared layer angle the line through a layer is its mean height
    along c, so the spacing is |height_(r+1) - height_r|. Layers whose
    columns carry more than one name, or that have fewer than
    SETTINGS["MIN_LINE"] columns, are skipped.

    Parameters
    ----------
    geometry : dict from known_geometry.

    Returns
    -------
    list of (name, spacing_A) with name "L1-L2" ... "L4-L5" or "L5-L1" (the vdW gap).
    """
    across_A = geometry["positions_px"] @ geometry["across_unit"] * geometry["pixel_size_A"]
    layer_index, names = geometry["layer_index"], geometry["known_table"].layer.to_numpy()
    rows = []
    for layer in range(layer_index.max()):
        lower, upper = layer_index == layer, layer_index == layer + 1
        lower_names, upper_names = set(names[lower]), set(names[upper])
        if min(lower.sum(), upper.sum()) < SETTINGS["MIN_LINE"] or len(lower_names) != 1 or len(upper_names) != 1:
            continue
        pair = {lower_names.pop(), upper_names.pop()}
        name = "L5-L1" if pair == {"L1", "L5"} else "-".join(sorted(pair))
        rows.append((name, abs(across_A[upper].mean() - across_A[lower].mean())))
    return rows


def derive_geometry_thresholds(dataset, geometry_by_image):
    """
    Measure the layer thresholds from the known layers (α or β). [Notebook 4b]

    | Threshold     | Rule                                                              |
    | GAP_MIN_A     | halfway between the largest spacing inside a QL and the smallest vdW gap |
    | GAP_MAX_A     | the largest vdW gap + half the smallest spacing inside a QL       |
    | LAYER_BREAK_A | 0.45 x the smallest spacing inside a QL                           |

    "Largest" and "smallest" are the 99.9th and 0.1th percentiles, so one odd
    image can't move them. With SETTINGS["DERIVE_GEOMETRY"] = False the
    hand-picked values are kept (the spacings are still measured and shown).

    Parameters
    ----------
    dataset : dict, the training dataset.
    geometry_by_image : dict from known_geometry_by_image (training and
        validation images only).

    Returns
    -------
    spacings : DataFrame (image, spacing, distance_A), every known spacing.
    geometry_by_image : the same images, rebuilt with the measured values
        (unchanged if DERIVE_GEOMETRY is False).

    Raises
    ------
    ValueError if the smallest vdW gap is not wider than the largest spacing
    inside a QL, because then size alone can't find the gaps.
    """
    spacings = pd.DataFrame([(image_id, name, spacing_A) for image_id, geometry in geometry_by_image.items()
                             for name, spacing_A in known_layer_spacings(geometry)], columns=["image", "spacing", "distance_A"])
    print(spacings.groupby("spacing").distance_A.describe(percentiles=[0.001, 0.5, 0.999]).round(3).to_string())
    is_gap = spacings.spacing == "L5-L1"
    largest_inside_A, smallest_inside_A = spacings.distance_A[~is_gap].quantile([0.999, 0.001])
    smallest_gap_A, largest_gap_A = spacings.distance_A[is_gap].quantile([0.001, 0.999])
    if not smallest_gap_A > largest_inside_A:
        raise ValueError(f"The smallest vdW gap ({smallest_gap_A:.3f} Å) is not wider than the largest spacing inside a QL "
                         f"({largest_inside_A:.3f} Å), so size alone can't find the gaps. Check labels.csv, or set DERIVE_GEOMETRY=False.")
    if not SETTINGS["DERIVE_GEOMETRY"]:
        print("DERIVE_GEOMETRY is False: the hand-picked values in config.py are kept.")
        return spacings, geometry_by_image
    hand_picked = {key: SETTINGS[key] for key in ("GAP_MIN_A", "GAP_MAX_A", "LAYER_BREAK_A")}
    SETTINGS.update(GAP_MIN_A=round(float(largest_inside_A + smallest_gap_A) / 2, 3),
                    GAP_MAX_A=round(float(largest_gap_A + smallest_inside_A / 2), 3),
                    LAYER_BREAK_A=round(float(0.45 * smallest_inside_A), 3))
    for key, value in hand_picked.items():
        print(f"{key}: {value} (config.py) -> {SETTINGS[key]} (measured)")
    return spacings, known_geometry_by_image(dataset, list(geometry_by_image))   # again, with the measured values


def known_distances(geometry_by_image):
    """
    Every known atom-to-atom distance with both columns away from the border.

    Parameters
    ----------
    geometry_by_image : dict from known_geometry_by_image.

    Returns
    -------
    DataFrame: the columns of known_geometry's "pairs" (column_a, column_b,
    kind, distance_A, layer_pair) plus image.
    """
    known_pair_tables = []
    for image_id, geometry in geometry_by_image.items():
        pairs = geometry["pairs"]
        pairs = pairs[geometry["scored"][pairs.column_a] & geometry["scored"][pairs.column_b]]   # both columns away from the border
        known_pair_tables.append(pairs.assign(image=image_id))
    return pd.concat(known_pair_tables, ignore_index=True)


def symmetry_test(known_distance_table):
    """
    Is the structure symmetric? Compares L1-L2 with L4-L5 and L2-L3 with
    L3-L4 within each image. [Notebook section 5]

    β-In₂Se₃ is usually described as centrosymmetric, so the pairs should be
    equal. In α-In₂Se₃ one In layer is tetrahedral and the other octahedral,
    so all four spacings differ (§2 p.2).
    - The interval excludes zero: the two spacings differ, by about the amount shown.
    - The interval includes zero: no difference was found.

    Parameters
    ----------
    known_distance_table : DataFrame from known_distances.

    Returns
    -------
    summary : DataFrame, one row per (kind, layer_pair): pairs, mean (Å), SD (pm).
        Compare with the document's table in §2 p.2.
    symmetry_results : dict {"L1-L2 vs L4-L5": result, ...}, each a dict
        from stats.compare_within_images.
    """
    known_summary = {}
    for (kind, layer_pair), group in known_distance_table.groupby(["kind", "layer_pair"]):
        result = confidence_interval(group.distance_A, group.image)
        known_summary[kind, layer_pair] = {"pairs": len(group), "mean (Å)": result["mean"], "SD (pm)": result["sd"] * 100}
    spacing_per_image = known_distance_table.groupby(["layer_pair", "image"]).distance_A.mean()
    symmetry_results = {f"{first} vs {second}": compare_within_images(spacing_per_image[first], spacing_per_image[second], first)
                        for first, second in (("L1-L2", "L4-L5"), ("L2-L3", "L3-L4"))}
    return pd.DataFrame(known_summary).T.round(3), symmetry_results
