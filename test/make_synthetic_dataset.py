"""
Make a small synthetic dataset in the same format as datasets_In2Se3.zip,
for testing the code without the real data. [Choice]

    python tests/make_synthetic_dataset.py synthetic_data --images 60

Layout (the same as the real dataset):
    synthetic_data/
    └── N60_synthetic/
        ├── labels.csv      image_id, x_px, y_px, type (In/Se), layer (L1-L5)
        ├── recipe.json     kind "training", source_cell_A, pixel_A
        ├── img_0001.tif    TIFF whose description is a JSON header:
        └── ...             image_id, pixel_A, thickness_nm, group

The crystal is β-In₂Se₃-like: five layers per quintuple layer (Se In Se In
Se), in-plane spacing 3.45 Å, QL repeat 9.08 Å, each layer shifted sideways
by a third of the spacing from the one below (ABC stacking). Every image has
its own small tilt, origin and In/Se brightness; columns are drawn as round
Gaussians, and the "noisy" dose group gets Poisson noise. This is NOT a
multislice simulation: it only checks that the code runs and finds the
columns, not the physics of set B.

Needs: numpy, pandas, tifffile.
"""
import argparse                                    # command-line options
import json                                        # recipe.json and the TIFF headers
from pathlib import Path                           # file paths for any operating system

import numpy as np
import pandas as pd
import tifffile                                    # TIFF images

CELL_A = (6.893285, 27.23676)                      # simulated cell (Å), as in the real recipe.json
IN_PLANE_SPACING_A = CELL_A[0] / 2                 # two columns per cell along the layers
QL_REPEAT_A = CELL_A[1] / 3                        # three quintuple layers per cell along c
LAYER_HEIGHTS_A = (0.0, 1.45, 3.05, 4.65, 6.10)    # L1..L5 along c inside a QL; the vdW gap is then 9.08 - 6.10 = 2.98 Å
LAYER_ELEMENTS = ("Se", "In", "Se", "In", "Se")


def lattice_columns(shape, pixel_size_A, angle_deg, origin_px, margin_A=4.0):
    """
    Known columns covering one image, including a margin just outside it.

    Parameters
    ----------
    shape : (height, width) in px.
    pixel_size_A : float.
    angle_deg : float, direction of the layers from the x axis.
    origin_px : (2,) position of one L1 column (x, y) in px.
    margin_A : float, columns this far outside the picture are kept (their tails reach in).

    Returns
    -------
    DataFrame with x, y (px), element, layer.
    """
    angle_rad = np.radians(angle_deg)
    along_unit = np.array([np.cos(angle_rad), np.sin(angle_rad)])
    across_unit = np.array([-np.sin(angle_rad), np.cos(angle_rad)])
    reach_A = np.hypot(*shape) * pixel_size_A + margin_A                      # enough to cover the picture whatever the angle
    rows = []
    for ql in range(-int(reach_A / QL_REPEAT_A) - 1, int(reach_A / QL_REPEAT_A) + 2):
        for layer_number, (height_A, element) in enumerate(zip(LAYER_HEIGHTS_A, LAYER_ELEMENTS)):
            global_layer = 5 * ql + layer_number
            shift_A = (global_layer % 3) * IN_PLANE_SPACING_A / 3            # ABC stacking seen side-on
            for column in range(-int(reach_A / IN_PLANE_SPACING_A) - 1, int(reach_A / IN_PLANE_SPACING_A) + 2):
                position_A = (column * IN_PLANE_SPACING_A + shift_A) * along_unit + (ql * QL_REPEAT_A + height_A) * across_unit
                x_px, y_px = origin_px + position_A / pixel_size_A
                margin_px = margin_A / pixel_size_A
                if -margin_px <= x_px <= shape[1] - 1 + margin_px and -margin_px <= y_px <= shape[0] - 1 + margin_px:
                    rows.append((x_px, y_px, element, f"L{layer_number + 1}"))
    return pd.DataFrame(rows, columns=["x", "y", "element", "layer"])


def render(columns, shape, pixel_size_A, sigma_A, in_se_ratio, counts, random_generator):
    """
    Image of round Gaussian columns on a small background, with Poisson noise
    if counts > 0.

    Returns
    -------
    2D float32 array.
    """
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    image = np.full(shape, 0.05)
    sigma_px = sigma_A / pixel_size_A
    for x_px, y_px, element in columns[["x", "y", "element"]].itertuples(index=False):
        image += (in_se_ratio if element == "In" else 1.0) * np.exp(-((cols - x_px) ** 2 + (rows - y_px) ** 2) / (2 * sigma_px ** 2))
    if counts > 0:
        image = random_generator.poisson(image * counts) / counts
    return image.astype(np.float32)


def make_dataset(folder, n_images=60, shape=(256, 256), pixel_size_A=0.1, seed=0):
    """
    Write the synthetic dataset.

    Parameters
    ----------
    folder : str or Path, where to write it (created if needed).
    n_images : int.
    shape : (height, width) in px. 256 x 256 as in the real data.
    pixel_size_A : float.
    seed : int, makes the dataset repeatable.

    Returns
    -------
    Path of the set folder (the one holding labels.csv).
    """
    set_folder = Path(folder) / f"N{n_images}_synthetic"
    set_folder.mkdir(parents=True, exist_ok=True)
    random_generator = np.random.default_rng(seed)
    label_tables = []
    for image_id in range(1, n_images + 1):
        angle_deg = random_generator.uniform(-4, 4)                            # small tilt of the layers
        origin_px = random_generator.uniform(0, 40, 2)
        thickness_nm = float(random_generator.choice([10, 20, 30, 40, 50]))
        group = "clean" if image_id % 5 == 0 else "noisy"
        columns = lattice_columns(shape, pixel_size_A, angle_deg, origin_px)
        image = render(columns, shape, pixel_size_A, sigma_A=random_generator.uniform(0.28, 0.36),
                       in_se_ratio=random_generator.uniform(1.6, 2.2), counts=0 if group == "clean" else 400, random_generator=random_generator)
        header = dict(image_id=image_id, pixel_A=pixel_size_A, thickness_nm=thickness_nm, group=group)
        tifffile.imwrite(set_folder / f"img_{image_id:04d}.tif", image, description=json.dumps(header), metadata=None)
        label_tables.append(columns.assign(image_id=image_id))
    labels = pd.concat(label_tables, ignore_index=True).rename(columns={"x": "x_px", "y": "y_px", "element": "type"})
    labels[["image_id", "x_px", "y_px", "type", "layer"]].round(4).to_csv(set_folder / "labels.csv", index=False)
    (set_folder / "recipe.json").write_text(json.dumps(dict(kind="training", source_cif="synthetic beta-In2Se3 (test only)",
                                                            source_cell_A=list(CELL_A), pixel_A=pixel_size_A,
                                                            method="round Gaussian columns, NOT multislice")))
    print(f"{n_images} images and {len(labels)} known columns written to {set_folder}")
    return set_folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make a small synthetic In2Se3-like dataset for testing.")
    parser.add_argument("folder", help="where to write the dataset")
    parser.add_argument("--images", type=int, default=60, help="number of images")
    options = parser.parse_args()
    make_dataset(options.folder, options.images)
