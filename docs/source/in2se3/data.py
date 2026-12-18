"""
Load the data and divide the images. [Notebook section 3]

Document: §4 p.3: images come "together with the ground-truth atomic
coordinates (CSV) and the true pixel size."

1. Finds every set in the dataset (a folder with labels.csv and images).
2. Loads the images. Each TIFF header gives its number, pixel size,
   thickness and dose group. [Data]
3. Loads the known positions, elements and layers from labels.csv. [Data]
4. Divides the images into training, validation and test.

Every dataset is a dict with keys
    "images"         : {image_id: 2D float32 array}
    "info"           : DataFrame, one row per image (index image_id)
    "truth"          : DataFrame, one row per known column
    "recipe"         : dict from recipe.json
    "known_by_image" : {image_id: DataFrame of its known columns}
The same layout is made by simple_model.render_set, so every function that
takes a dataset works on set A and on set B.

Coordinates: positions are in pixels. Whole numbers are pixel centres, x runs
right and y runs down, as in the x_px and y_px columns of labels.csv.

Needs: numpy, pandas, tifffile, and config.py.
"""
import io                                          # reads files that are still inside the zip
import json                                        # reads recipe.json and the image headers
import re                                          # finds the number in a file name
import zipfile                                     # opens the dataset without unpacking it
from pathlib import Path                           # file paths for any operating system

import numpy as np
import pandas as pd
import tifffile                                    # TIFF images

from in2se3.config import SETTINGS


def open_dataset(data_path):
    """
    Open a dataset zip or folder and list the files in it.

    A zip is read directly, without unpacking it.

    Parameters
    ----------
    data_path : str or Path, the dataset zip OR the unzipped folder.

    Returns
    -------
    all_file_names : sorted list of str, every file, as paths relative to the
        zip or folder with "/" separators.
    read_file_bytes : function name -> bytes, reads one of those files.

    Raises
    ------
    FileNotFoundError if nothing is found at data_path.
    """
    data_path = Path(data_path)
    archive = zipfile.ZipFile(data_path) if data_path.is_file() else None      # a zip is read directly, without unpacking
    if archive is None and not data_path.is_dir():
        raise FileNotFoundError(f"Nothing found at {data_path.resolve()}. Change DATA_PATH.")
    all_file_names = sorted(archive.namelist() if archive
                            else [path.relative_to(data_path).as_posix() for path in data_path.rglob("*") if path.is_file()])
    read_file_bytes = archive.read if archive else (lambda name: (data_path / name).read_bytes())
    return all_file_names, read_file_bytes


def load_set(folder, all_file_names, read_file_bytes):
    """
    Load one dataset folder: images, header information, known positions
    and the recipe that describes how the set was made.

    Parameters
    ----------
    folder : str
        Folder inside the dataset that holds labels.csv, e.g. "N1000_clean10_low0_high90/".
    all_file_names, read_file_bytes : from open_dataset.

    Returns
    -------
    dict with keys
        "images" : dict {image_id: 2D float32 array}
        "info"   : DataFrame, one row per image (index image_id), columns
                   pixel_size_A, thickness_nm, dose_group.  [Data] from the TIFF header
        "truth"  : DataFrame, one row per known column: image, x, y (px),
                   element ("In"/"Se"), layer ("L1".."L5").   [Data] from labels.csv
        "recipe" : dict from recipe.json (empty if missing).
        "known_by_image" : dict {image_id: rows of "truth" for that image}.
    """
    images, header_rows = {}, []
    for file_name in all_file_names:
        if not file_name.startswith(folder) or not file_name.lower().endswith((".tif", ".tiff")):
            continue                                                           # only images of this set
        tiff_page = tifffile.TiffFile(io.BytesIO(read_file_bytes(file_name))).pages[0]
        try:
            header = json.loads(tiff_page.description)                         # [Data] number, pixel size, thickness, group
        except (TypeError, ValueError):
            header = {}                                                        # no readable header
        image_id = int(header.get("image_id", re.findall(r"\d+", Path(file_name).stem)[-1]))   # from the header, else the file name
        images[image_id] = tiff_page.asarray().astype(np.float32)
        header_rows.append(dict(image=image_id,
                                pixel_size_A=float(header.get("pixel_A", np.nan)),
                                thickness_nm=float(header.get("thickness_nm", np.nan)),
                                dose_group=header.get("group", "?")))
    info = pd.DataFrame(header_rows).set_index("image").sort_index()
    truth = pd.read_csv(io.BytesIO(read_file_bytes(folder + "labels.csv")))   # [Data] the known positions
    truth = truth.rename(columns={"image_id": "image", "x_px": "x", "y_px": "y", "type": "element"})[["image", "x", "y", "element", "layer"]]
    recipe = next((json.loads(read_file_bytes(name)) for name in all_file_names if name == folder + "recipe.json"), {})
    info["pixel_size_A"] = info.pixel_size_A.fillna(recipe.get("pixel_A", np.nan))   # from the recipe if a header lacks it
    return dict(images=images, info=info, truth=truth, recipe=recipe,
                known_by_image=dict(tuple(truth.groupby("image"))))             # known positions per image


def load_datasets(data_path):
    """
    Find and load every set in the dataset (every folder with labels.csv),
    and print a short summary of each.

    Parameters
    ----------
    data_path : str or Path, the dataset zip or folder.

    Returns
    -------
    dict {folder: dataset} with one entry per set (see load_set).

    Raises
    ------
    FileNotFoundError if no labels.csv is found.
    """
    all_file_names, read_file_bytes = open_dataset(data_path)
    dataset_folders = [name[:-len("labels.csv")] for name in all_file_names if name.endswith("labels.csv")]
    if not dataset_folders:
        raise FileNotFoundError("No labels.csv found. Check DATA_PATH.")
    datasets = {folder: load_set(folder, all_file_names, read_file_bytes) for folder in dataset_folders}
    for folder, dataset in datasets.items():
        print(f"{folder}\n  {len(dataset['images'])} images, {len(dataset['truth'])} known columns, "
              f"kind: {dataset['recipe'].get('kind', '?')}, structure: {dataset['recipe'].get('source_cif', '?')}")
        print(dataset["info"].groupby(["dose_group", "thickness_nm"]).size().unstack(fill_value=0).to_string())
    return datasets


def divide_images(datasets, data_path, quick_test=False):
    """
    Choose the training and test sets and divide the images into training,
    validation and test. [Doc §5 p.5 "Separation" and "Scale"]

    One set: SETTINGS["N_TEST"] images are held back for testing, the rest
    are split (1 - VAL_FRACTION) training / VAL_FRACTION validation.
    Two sets: the one whose recipe says "kind": "training" is used for
    training and validation, the other for testing.

    Parameters
    ----------
    datasets : dict from load_datasets.
    data_path : str or Path, used only for the run name if a folder has none.
    quick_test : bool, True = keep only N_TEST + 200 images (a short trial).

    Returns
    -------
    dict with keys
        train_set, test_set : datasets (the same one if there is only one set)
        train_ids, validation_ids, test_ids : sorted int arrays of image numbers
        run_name : str, used in every saved file name.
    """
    dataset_folders = list(datasets)
    train_folder = next((folder for folder in dataset_folders if datasets[folder]["recipe"].get("kind") == "training"), dataset_folders[0])
    test_folder = next((folder for folder in dataset_folders if folder != train_folder), None)   # a second set, if any, is for testing
    train_set = datasets[train_folder]
    run_name = (Path(train_folder).name or Path(data_path).stem) + "_v6" + ("_quicktest" if quick_test else "")   # used in saved file names

    shuffled_ids = np.random.default_rng(SETTINGS["SPLIT_SEED"]).permutation(train_set["info"].index.to_numpy())
    if quick_test:
        shuffled_ids = shuffled_ids[:SETTINGS["N_TEST"] + 200]
    if test_folder is None:                                                    # one set only: hold images back [Doc §5 p.5 "Separation"]
        test_set = train_set
        test_ids, remaining_ids = np.sort(shuffled_ids[:SETTINGS["N_TEST"]]), shuffled_ids[SETTINGS["N_TEST"]:]
        print(f"\nOnly one set: {len(test_ids)} images are held back for testing.")
    else:                                                                      # a separate test set exists
        test_set, remaining_ids = datasets[test_folder], shuffled_ids
        test_ids = test_set["info"].index.to_numpy()[:SETTINGS["N_TEST"]]
        print(f"\nTesting on the separate set {test_folder}: {len(test_ids)} images.")
    n_validation = int(round(SETTINGS["VAL_FRACTION"] * len(remaining_ids)))
    validation_ids, train_ids = np.sort(remaining_ids[:n_validation]), np.sort(remaining_ids[n_validation:])   # 20% and 80%
    print(f"{len(train_ids)} images for training, {len(validation_ids)} for validation, {len(test_ids)} for testing.")
    return dict(train_set=train_set, test_set=test_set, train_ids=train_ids, validation_ids=validation_ids,
                test_ids=test_ids, run_name=run_name)


def known_columns(dataset, image_id):
    """
    Known columns of one image that lie inside the picture.

    Parameters
    ----------
    dataset : dict
        One dataset (from load_set or simple_model.render_set).
    image_id : int
        Image number.

    Returns
    -------
    DataFrame with columns image, x, y (px), element, layer; only rows with
    0 <= x <= width-1 and 0 <= y <= height-1, re-indexed from 0.
    """
    table = dataset["known_by_image"][image_id]
    height, width = dataset["images"][image_id].shape
    inside = table.x.between(0, width - 1) & table.y.between(0, height - 1)
    return table[inside].reset_index(drop=True)
