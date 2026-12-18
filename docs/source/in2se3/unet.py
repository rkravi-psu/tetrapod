"""
Stage 5: the U-Net. [Notebook section 9.1-9.6]

Document: §5 p.5 "U-Net implementation". A U-Net (Ronneberger et al., 2015)
is trained with AtomAI (Ziatdinov et al., 2022) to label every pixel as
background, In or Se. Column positions are the probability-weighted centres
of the labelled regions.

Training data [Doc §5 p.5 "U-Net training data"]: with
UNET_TRAIN_ON="simple model" (the default) the networks learn ONLY from the
set-A renderings of the training and validation images (simple_model.py).
Set B, the dataset's own images, is never seen in training.

| Step                      | Function                         |
| Label maps (disks 0.4 Å)  | draw_labels, training_arrays     |
| Training                  | train_unet, train_unets          |
| Probabilities             | predict_probabilities            |
| Threshold + centre        | threshold_regions, region_centers |
| All of it, one image      | run_unet                         |
| All test images, all sets | run_unets_on_sets                |
| Training accuracy (pixels)  | segmentation_scores            |
| Training accuracy (columns) | column_scores                  |
| Save / load the network   | save_model, load_model           |

Needs: numpy, pandas, scipy, torch, atomai, and config.py, scoring.py and
geometry.py (for run_unets_on_sets and column_scores only).
"""
import time                                        # measures how long training takes
from pathlib import Path                           # file paths for any operating system

import numpy as np
import pandas as pd
from scipy import ndimage                          # connected regions and their centres
import torch                                       # PyTorch, which AtomAI is built on
import atomai as aoi                               # AtomAI: the U-Net

from in2se3.config import SETTINGS


def normalize_01(image):
    """
    Intensities rescaled to 0-1 [Doc §5 p.5 "Input"], with the background
    floor at 0 and the column tops near 1:
        low, high = percentiles NORMALIZE_PERCENTILES (1 and 99) of a copy
                    smoothed by NORMALIZE_SMOOTH_PX (1 px)
        result    = (image - low) / (high - low),   not clipped.

    Why not (image - min) / (max - min), as in v5: on a noisy image min and
    max are single noisy pixels, and the floor between columns stays where
    the background puts it. Set-B images have a diffuse background of about
    0.13 of an In column (up to 0.26 at 50 nm) that the simple model of set A
    leaves out, so after min-max their floor sat near 0.2-0.3 while set A's
    sat near 0. The smoothed percentiles put the floor of both at about 0
    [Choice], so the network is not asked to learn a background it never
    saw in training. The dataset's own images are already scaled this way
    (recipe.json: "per-image 1-99 percentile -> 0-1, no clipping").

    Parameters
    ----------
    image : 2D array.

    Returns
    -------
    2D float32 array.
    """
    image = np.asarray(image, np.float32)
    smoothed = ndimage.gaussian_filter(image, SETTINGS["NORMALIZE_SMOOTH_PX"]) if SETTINGS["NORMALIZE_SMOOTH_PX"] > 0 else image
    low, high = np.percentile(smoothed, SETTINGS["NORMALIZE_PERCENTILES"])
    return ((image - low) / (high - low)).astype(np.float32) if high > low else np.zeros_like(image)


def draw_labels(dataset, image_id):
    """
    Class map of one image: 0 = background, 1 = In, 2 = Se.
    [Doc §5 p.5 "Ground-truth labels"]

    Every known column gets a filled disk of radius r = DISK_A / pixel size
    (about 4 px here): pixel (x, y) belongs to the disk if
        (x - x_c)^2 + (y - y_c)^2 <= r^2.
    Columns just outside the picture are included, because their disks can
    reach in.

    Parameters
    ----------
    dataset : dict, one dataset (data.load_set) or a rendered set (simple_model.render_set).
    image_id : int.

    Returns
    -------
    2D uint8 array, same shape as the image.
    """
    height, width = dataset["images"][image_id].shape
    label_map = np.zeros((height, width), np.uint8)
    radius_px = SETTINGS["DISK_A"] / dataset["info"].pixel_size_A[image_id]
    for x_centre, y_centre, element in dataset["known_by_image"][image_id][["x", "y", "element"]].itertuples(index=False):
        x_low, x_high = int(np.clip(x_centre - radius_px - 1, 0, width)), int(np.clip(x_centre + radius_px + 2, 0, width))
        y_low, y_high = int(np.clip(y_centre - radius_px - 1, 0, height)), int(np.clip(y_centre + radius_px + 2, 0, height))
        rows, cols = np.mgrid[y_low:y_high, x_low:x_high]                      # small box around the disk
        label_map[y_low:y_high, x_low:x_high][(cols - x_centre) ** 2 + (rows - y_centre) ** 2 <= radius_px ** 2] = SETTINGS["CLASSES"].index(element)
    return label_map


def training_arrays(unet_train_set, train_ids, validation_ids):
    """
    Images (normalised to 0-1) and label maps for training and validation.
    Only the training and validation images get labels.

    Parameters
    ----------
    unet_train_set : dict, the dataset the U-Net learns from (the set-A
        renderings, or the dataset itself with UNET_TRAIN_ON="dataset").
    train_ids, validation_ids : arrays of image numbers in unet_train_set.

    Returns
    -------
    dict with train_images, train_labels, validation_images,
    validation_labels: (n, H, W) float32 images and uint8 class maps.
    """
    train_images, validation_images = (np.stack([normalize_01(unet_train_set["images"][image_id]) for image_id in ids]) for ids in (train_ids, validation_ids))
    train_labels, validation_labels = (np.stack([draw_labels(unet_train_set, image_id) for image_id in ids]) for ids in (train_ids, validation_ids))
    print("U-Net training images", train_images.shape, "validation", validation_images.shape)
    return dict(train_images=train_images, train_labels=train_labels,
                validation_images=validation_images, validation_labels=validation_labels)


def batches(images, labels, order):
    """
    Hand out images and labels a batch at a time, in the given order, to
    save memory.

    Parameters
    ----------
    images : (n, H, W) float array.
    labels : (n, H, W) int array of class numbers.
    order : (n,) int array, the order in which to visit the images.

    Yields
    ------
    image_batch : torch tensor (b, 1, H, W), b <= SETTINGS["BATCH"].
    label_batch : torch long tensor (b, H, W).
    """
    for batch_rows in np.array_split(order, int(np.ceil(len(order) / SETTINGS["BATCH"]))):
        yield torch.from_numpy(images[batch_rows])[:, None], torch.from_numpy(labels[batch_rows]).long()


def random_patches(image_batch, label_batch, random_generator):
    """
    Random-position crops of SETTINGS["PATCH_PX"] x PATCH_PX from every image
    of a batch. [Doc §5 p.5 "Augmentation": random-position cropping;
    "Input": 256 x 256 px patches]

    Images that are not larger than a patch are returned whole (with
    256 x 256 images, as in this dataset, nothing is cut).

    Parameters
    ----------
    image_batch : torch tensor (b, 1, H, W).
    label_batch : torch tensor (b, H, W).
    random_generator : numpy Generator.

    Returns
    -------
    image_batch, label_batch cropped to (b, 1, h, w) and (b, h, w) with
    h = min(H, PATCH_PX), w = min(W, PATCH_PX).
    """
    height, width = image_batch.shape[-2:]
    patch_height, patch_width = min(height, SETTINGS["PATCH_PX"]), min(width, SETTINGS["PATCH_PX"])
    if (patch_height, patch_width) == (height, width):
        return image_batch, label_batch
    tops = random_generator.integers(0, height - patch_height + 1, len(image_batch))
    lefts = random_generator.integers(0, width - patch_width + 1, len(image_batch))
    return (torch.stack([image[:, top:top + patch_height, left:left + patch_width] for image, top, left in zip(image_batch, tops, lefts)]),
            torch.stack([label[top:top + patch_height, left:left + patch_width] for label, top, left in zip(label_batch, tops, lefts)]))


def train_unet(seed, arrays, weights_file, retrain=False):
    """
    Train one U-Net, or load its saved weights. [Doc §5 p.5 "Loss function
    and optimization"]

    Loss: pixel-wise cross-entropy over the three classes,
        L = -(1 / n_pixels) sum_pixels log p(true class of the pixel),
    minimised with Adam (learning rate SETTINGS["LEARNING_RATE"]). Each pass
    visits every training image once in a new random order; each image is
    cropped at a random position to PATCH_PX (random_patches) and each batch
    is flipped left-right and up-down with probability 0.5 each
    [Doc §5 p.5 "Augmentation"]. After every pass the validation loss is
    computed on images never trained on (whole images, no crop); training stops after
    SETTINGS["PATIENCE"] passes without improvement, and the best weights
    are kept.

    Parameters
    ----------
    seed : int, random seed of the network's starting weights and of the
        image order and flips.
    arrays : dict from training_arrays.
    weights_file : Path, where the best weights are saved and loaded from.
        The notebook's name is unet_<run>_<setA|dataset>_seed<seed>.pt, so a
        network trained the other way is never loaded by mistake.
    retrain : bool, True = ignore saved weights and train again.

    Returns
    -------
    AtomAI Segmentor with the best weights, in evaluation mode. Its
    attribute `history` is a DataFrame with one row per pass (epoch,
    training_loss, validation_loss, best), also saved next to the weights
    as <weights_file>.history.csv and reloaded with saved weights (empty if
    the weights were saved without one).

    References
    ----------
    Ronneberger et al. (2015), MICCAI (U-Net); Ziatdinov et al. (2022),
    Nat. Mach. Intell. 4, 1101 (AtomAI); Kingma & Ba (2015), ICLR (Adam).
    """
    train_images, train_labels = arrays["train_images"], arrays["train_labels"]
    validation_images, validation_labels = arrays["validation_images"], arrays["validation_labels"]
    model = aoi.models.Segmentor("Unet", nb_classes=len(SETTINGS["CLASSES"]), seed=seed)   # [Doc §5 p.5 "Model"]
    history_file = Path(weights_file).with_suffix(".history.csv")
    history_rows = []                                                          # one row per pass, for the loss curves
    if retrain or not Path(weights_file).exists():
        print(f"seed {seed}: training on {model.device}")                      # "cuda" means a GPU is used
        first_few = np.arange(min(SETTINGS["BATCH"], len(train_images)))       # AtomAI copies what it is given, so give it only a few images
        model.compile_trainer((train_images[first_few], train_labels[first_few], train_images[first_few], train_labels[first_few]),
                              loss="ce", batch_size=SETTINGS["BATCH"], full_epoch=True, training_cycles=1,
                              optimizer=lambda parameters: torch.optim.Adam(parameters, lr=SETTINGS["LEARNING_RATE"]))
        random_generator, best_validation_loss, passes_without_improvement = np.random.default_rng(seed), np.inf, 0
        for epoch in range(1, SETTINGS["MAX_EPOCHS"] + 1):
            epoch_start, training_losses = time.time(), []
            for batch_number, (image_batch, label_batch) in enumerate(batches(train_images, train_labels, random_generator.permutation(len(train_images)))):
                image_batch, label_batch = random_patches(image_batch, label_batch, random_generator)   # random-position crop
                if random_generator.random() < 0.5:
                    image_batch, label_batch = image_batch.flip(-1), label_batch.flip(-1)   # horizontal flip
                if random_generator.random() < 0.5:
                    image_batch, label_batch = image_batch.flip(-2), label_batch.flip(-2)   # vertical flip
                training_losses.append(model.train_step(image_batch, label_batch)[0])   # predict, compare, adjust
                if epoch == 1 and batch_number == 2:
                    print(f"  about {(time.time() - epoch_start) / 3 * len(train_images) / SETTINGS['BATCH'] / 60:.1f} minutes per pass")
            validation_loss = np.mean([model.test_step(image_batch, label_batch)[0]
                                       for image_batch, label_batch in batches(validation_images, validation_labels, np.arange(len(validation_images)))])
            print(f"  pass {epoch:3d}: training loss {np.mean(training_losses):.5f}, validation loss {validation_loss:.5f}"
                  f"{'  (best so far)' if validation_loss < best_validation_loss else ''}", flush=True)
            history_rows.append(dict(epoch=epoch, training_loss=float(np.mean(training_losses)), validation_loss=float(validation_loss),
                                     best=bool(validation_loss < best_validation_loss)))
            pd.DataFrame(history_rows).to_csv(history_file, index=False)       # written every pass, so an interrupted run keeps its curve
            if validation_loss < best_validation_loss:
                best_validation_loss, passes_without_improvement = validation_loss, 0
                torch.save(model.net.state_dict(), weights_file)
            else:
                passes_without_improvement += 1
            if passes_without_improvement >= SETTINGS["PATIENCE"]:
                print("  Validation loss no longer decreases: training stopped."); break
        else:
            print("  WARNING: reached MAX_EPOCHS while the validation loss could still be decreasing.")
    else:
        print(f"seed {seed}: loaded saved weights from {weights_file} (retrain=True trains again)")
    model.net.load_state_dict(torch.load(weights_file, map_location=model.device, weights_only=True))   # the best network
    model.net.eval()                                                           # prediction mode; otherwise AtomAI's first predict() alters the network
    model.history = (pd.DataFrame(history_rows) if history_rows
                     else pd.read_csv(history_file) if history_file.exists()
                     else pd.DataFrame(columns=["epoch", "training_loss", "validation_loss", "best"]))
    return model


def train_unets(arrays, run_name, training_tag, retrain=False, seeds=None, name="U-Net {seed}"):
    """
    One U-Net per seed; each loads its saved weights if they exist
    (train_unet).

    Parameters
    ----------
    arrays : dict from training_arrays.
    run_name : str, used in the weights file names.
    training_tag : "setA" or "dataset", what the networks learn from.
    retrain : bool, True = ignore saved weights and train again.
    seeds : sequence of int, or None for SETTINGS["SEEDS"].
    name : str, method name of each network; "{seed}" is replaced by the seed.

    Returns
    -------
    dict {method name: trained Segmentor}, e.g. {"U-Net 1": ...}.
    """
    seeds = SETTINGS["SEEDS"] if seeds is None else seeds
    print(f"{len(arrays['train_images'])} training images ({training_tag}) in batches of {SETTINGS['BATCH']}, learning rate {SETTINGS['LEARNING_RATE']}, "
          f"stop after {SETTINGS['PATIENCE']} passes without improvement (max {SETTINGS['MAX_EPOCHS']}), {len(seeds)} network(s)")
    return {name.format(seed=seed): train_unet(seed, arrays, Path(f"unet_{run_name}_{training_tag}_seed{seed}.pt"), retrain)
            for seed in seeds}


def predict_probabilities(model, image):
    """
    Class probabilities of every pixel of one image. [Doc §5 p.5 "Input"]

    The image is normalised to 0-1 (normalize_01). If it is not larger than
    SETTINGS["PATCH_PX"] it is predicted whole. Otherwise it is split into
    patches of PATCH_PX x PATCH_PX with a step of PATCH_PX - TILE_OVERLAP_PX
    (the last patch on each axis is moved back to end at the edge). The
    patch predictions are stitched as a weighted mean,
        P(x, y) = sum_t w_t(x, y) P_t(x, y) / sum_t w_t(x, y),
    with w_t a 2D Hann window (largest in the patch centre, small but never
    zero at its edge), so every pixel is taken mostly from the patch in
    which it sits furthest from an edge.

    Parameters
    ----------
    model : trained AtomAI Segmentor.
    image : 2D array.

    Returns
    -------
    (H, W, n_classes) float array.
    """
    image = normalize_01(image)
    height, width = image.shape
    patch_height, patch_width = min(height, SETTINGS["PATCH_PX"]), min(width, SETTINGS["PATCH_PX"])
    if (patch_height, patch_width) == (height, width):
        return model.predict(image[None], compute_coords=False, norm=False, verbose=False)[0]
    starts = lambda length, patch: sorted(set(range(0, length - patch + 1, max(1, patch - SETTINGS["TILE_OVERLAP_PX"]))) | {length - patch})
    corners = [(top, left) for top in starts(height, patch_height) for left in starts(width, patch_width)]
    patch_weight = np.outer(np.hanning(patch_height + 2)[1:-1], np.hanning(patch_width + 2)[1:-1])[..., None]
    summed, weight_sum = np.zeros((height, width, len(SETTINGS["CLASSES"]))), np.zeros((height, width, 1))
    for first in range(0, len(corners), SETTINGS["BATCH"]):
        chunk = corners[first:first + SETTINGS["BATCH"]]
        patch_probabilities = model.predict(np.stack([image[top:top + patch_height, left:left + patch_width] for top, left in chunk]),
                                            compute_coords=False, norm=False, verbose=False)
        for (top, left), probabilities in zip(chunk, patch_probabilities):
            summed[top:top + patch_height, left:left + patch_width] += patch_weight * probabilities
            weight_sum[top:top + patch_height, left:left + patch_width] += patch_weight
    return summed / weight_sum


def threshold_regions(probabilities, element):
    """
    Pixels where P(element) > SETTINGS["THRESHOLD"] (0.5), grouped into
    connected regions; ideally one region per column.

    Parameters
    ----------
    probabilities : (H, W, 3) array from the U-Net.
    element : "In" or "Se".

    Returns
    -------
    probability_map : (H, W) P(element).
    region_labels : (H, W) int, 0 = outside, 1..n = region number.
    n_regions : int.
    """
    probability_map = probabilities[..., SETTINGS["CLASSES"].index(element)]
    region_labels, n_regions = ndimage.label(probability_map > SETTINGS["THRESHOLD"])
    return probability_map, region_labels, n_regions


def region_centers(probability_map, region_labels, n_regions):
    """
    Probability-weighted centre of every region = the column position.

        x_c = sum(P_i x_i) / sum(P_i),   y_c = sum(P_i y_i) / sum(P_i)
    over the pixels i of the region.

    Parameters
    ----------
    probability_map, region_labels, n_regions : from threshold_regions.

    Returns
    -------
    (n_regions, 2) array of (y, x) in pixels (scipy order).
    """
    return np.array(ndimage.center_of_mass(probability_map, region_labels, np.arange(1, n_regions + 1))).reshape(-1, 2)


def run_unet(model, image):
    """
    Find the atomic columns of one image with a trained U-Net (9.4 + 9.5).

    Parameters
    ----------
    model : trained AtomAI Segmentor.
    image : 2D array.

    Returns
    -------
    DataFrame with x, y (px) and element, the same layout as
    atomap_finder.run_atomap (without the mpfit columns).
    """
    probabilities = predict_probabilities(model, image)                     # normalised, and tiled if larger than a patch
    tables = []
    for element in ("In", "Se"):
        centres_yx = region_centers(*threshold_regions(probabilities, element))
        tables.append(pd.DataFrame({"x": centres_yx[:, 1], "y": centres_yx[:, 0], "element": element}))
    return pd.concat(tables, ignore_index=True)


def run_unets_on_sets(models, eval_sets, test_ids, run_name, training_tag, training_like_set=None):
    """
    Run every U-Net on every test image of every evaluation set, save the
    coordinates, and check that each network trained properly.

    A network that misses more than 20% of the columns on the kind of images
    it was trained on stops the run with a clear message (it isn't trained
    well enough to compare). On the other set a large miss rate is a RESULT
    (the network doesn't carry over), so it is reported, not stopped.

    Parameters
    ----------
    models : dict from train_unets.
    eval_sets : dict {set name: eval set from scoring.make_eval_set}; the
        known geometry must already be added (scoring.add_known_geometry).
    test_ids : array of test image numbers.
    run_name : str, used in the saved file names.
    training_tag : "setA" or "dataset".
    training_like_set : "A" or "B", the set that looks like these networks'
        training images; None = from SETTINGS["UNET_TRAIN_ON"].

    Returns
    -------
    None. Fills eval_set["found"]["U-Net <seed>"] for every set. Saves
    coordinates_<run>_set<set>_U-Net_<seed>_<tag>.csv.

    Raises
    ------
    RuntimeError if a network misses over 20% on its training-like set.
    """
    from in2se3.scoring import detection                                       # imported here so the U-Net code alone needs no scoring code
    if training_like_set is None:                                              # the set that looks like the training images
        training_like_set = "A" if SETTINGS["UNET_TRAIN_ON"] == "simple model" else "B"
    for set_name, eval_set in eval_sets.items():
        for unet_name, model in models.items():
            eval_set["found"][unet_name] = {image_id: run_unet(model, eval_set["data"]["images"][image_id]) for image_id in test_ids}
            pd.concat(eval_set["found"][unet_name], names=["image"]).reset_index("image").to_csv(
                f"coordinates_{run_name}_set{set_name}_{unet_name.replace(' ', '_')}_{training_tag}.csv", index=False)
            totals = detection(eval_set, unet_name, test_ids).sum()
            print(f"set {set_name}, {unet_name}: found {1 - totals.missed / totals.known:.1%} of the known columns, {totals.false} false")
            if totals.missed > 0.2 * totals.known:
                if set_name == training_like_set:
                    raise RuntimeError(f"{unet_name} missed over 20% of the columns on set {set_name}, which looks like its training images, "
                                       "so it isn't trained well enough to compare. Retrain (retrain=True) with more images or a higher MAX_EPOCHS.")
                print(f"  NOTE: {unet_name} missed over 20% on set {set_name}, which it never saw in training. This is a result: "
                      "the comparison scores only columns found by every method, and Level 1 shows the miss rate.")


def segmentation_scores(model, dataset, image_ids):
    """
    Pixel-level accuracy of a trained U-Net: how well its class map matches
    the label disks (draw_labels) on images it was not trained on.

    Each pixel gets the class with the highest probability (argmax). For
    every class c, with TP, FP, FN counted over all pixels of all images:
        precision = TP / (TP + FP)      of the pixels called c, the share that are c
        recall    = TP / (TP + FN)      of the pixels that are c, the share found
        IoU       = TP / (TP + FP + FN) intersection over union (Jaccard index)
    Background is about 90% of the pixels, so the overall pixel accuracy is
    high even for a poor network; read the In and Se rows (IoU above about
    0.7 means the disks are drawn in the right places and sizes).

    Parameters
    ----------
    model : trained AtomAI Segmentor.
    dataset : dict, a dataset or rendered set holding the images.
    image_ids : image numbers to score (validation images: never trained on).

    Returns
    -------
    confusion : DataFrame, pixel counts, rows = true class, columns = predicted class.
    per_class : DataFrame, one row per class (precision, recall, IoU, pixels)
        plus a row "all" with the overall pixel accuracy and mean IoU.
    """
    classes, n_classes = SETTINGS["CLASSES"], len(SETTINGS["CLASSES"])
    counts = np.zeros((n_classes, n_classes), np.int64)
    for image_id in image_ids:
        true_class = draw_labels(dataset, image_id).ravel().astype(np.int64)
        predicted_class = predict_probabilities(model, dataset["images"][image_id]).argmax(-1).ravel()
        counts += np.bincount(n_classes * true_class + predicted_class, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    confusion = pd.DataFrame(counts, index=pd.Index(classes, name="true"), columns=pd.Index(classes, name="predicted"))
    true_positives, called, actual = np.diag(counts), counts.sum(0), counts.sum(1)
    per_class = pd.DataFrame({"precision": true_positives / np.maximum(called, 1), "recall": true_positives / np.maximum(actual, 1),
                              "IoU": true_positives / np.maximum(called + actual - true_positives, 1), "pixels": actual}, index=list(classes))
    per_class.loc["all"] = pd.Series({"precision": true_positives.sum() / counts.sum(), "recall": np.nan,
                                      "IoU": per_class.IoU.mean(), "pixels": counts.sum()})   # precision column = overall pixel accuracy here
    print(f"{len(image_ids)} images: pixel accuracy {true_positives.sum() / counts.sum():.4f}, "
          f"IoU In {per_class.IoU['In']:.3f}, Se {per_class.IoU['Se']:.3f} (row 'all': precision = pixel accuracy, IoU = mean over classes)")
    return confusion, per_class.round(4)


def column_scores(model, dataset, image_ids, max_missed_percent=None):
    """
    Column-level accuracy of a trained U-Net: does it find the atomic
    columns, label them In or Se correctly, and put them in the right place?
    The same rules as the final scoring (scoring.detection, Level 1): only
    columns at least EDGE_A from the border count, and a found column
    matches a known one within MATCH_A (0.5 Å).

    Position error of each matched column, found minus known, in pm, split
    along the layers (in-plane) and across them (c-axis):
        RMS = sqrt(mean(error^2)), pooled over all matched columns.

    Parameters
    ----------
    model : trained AtomAI Segmentor.
    dataset : dict, a dataset or rendered set with its known positions.
    image_ids : image numbers to score (validation images: never trained on).
    max_missed_percent : float or None. If given, a RuntimeError is raised
        when more than this share of the known columns is missed (the
        pipeline uses 20 on images like the training images).

    Returns
    -------
    per_image : DataFrame, one row per image (index image): known, missed,
        found, false, matched, right, in-plane RMS (pm), c-axis RMS (pm).
    summary : Series: missed (%), false (%), In/Se correct (%), in-plane RMS
        (pm), c-axis RMS (pm), images, known columns.
    found : dict {image_id: DataFrame x, y, element}, the U-Net's columns.
    """
    from in2se3.geometry import match_to_known                                 # imported here so training alone needs no scoring code
    from in2se3.scoring import add_known_geometry, detection, make_eval_set
    eval_set = make_eval_set("check", dataset)
    eval_set["found"]["U-Net"] = found = {image_id: run_unet(model, dataset["images"][image_id]) for image_id in image_ids}
    add_known_geometry(eval_set, image_ids)
    per_image = detection(eval_set, "U-Net", image_ids)
    all_in_plane, all_c_axis, rms_rows = [], [], {}
    for image_id in image_ids:
        geometry = eval_set["geometry"][image_id]
        found_xy = found[image_id][["x", "y"]].to_numpy()
        partner = match_to_known(found_xy, geometry["positions_px"], geometry["pixel_size_A"])
        matched = (partner >= 0) & geometry["scored"]
        error_pm = (found_xy[partner[matched]] - geometry["positions_px"][matched]) * geometry["pixel_size_A"] * 100
        in_plane, c_axis = error_pm @ geometry["along_unit"], error_pm @ geometry["across_unit"]
        all_in_plane.append(in_plane); all_c_axis.append(c_axis)
        rms_rows[image_id] = {"in-plane RMS (pm)": np.sqrt(np.mean(in_plane ** 2)) if len(in_plane) else np.nan,
                              "c-axis RMS (pm)": np.sqrt(np.mean(c_axis ** 2)) if len(c_axis) else np.nan}
    per_image = per_image.join(pd.DataFrame(rms_rows).T)
    totals = per_image[["known", "missed", "found", "false", "matched", "right"]].sum()
    all_in_plane, all_c_axis = np.concatenate(all_in_plane), np.concatenate(all_c_axis)
    summary = pd.Series({"missed (%)": 100 * totals.missed / max(totals.known, 1), "false (%)": 100 * totals.false / max(totals.found, 1),
                         "In/Se correct (%)": 100 * totals.right / max(totals.matched, 1),
                         "in-plane RMS (pm)": np.sqrt(np.mean(all_in_plane ** 2)) if len(all_in_plane) else np.nan,
                         "c-axis RMS (pm)": np.sqrt(np.mean(all_c_axis ** 2)) if len(all_c_axis) else np.nan,
                         "images": len(image_ids), "known columns": int(totals.known)}).round(3)
    if max_missed_percent is not None and summary["missed (%)"] > max_missed_percent:
        raise RuntimeError(f"The U-Net missed {summary['missed (%)']:.1f}% of the columns (limit {max_missed_percent}%), so it isn't trained "
                           "well enough to use. Retrain (RETRAIN = True) with more images (QUICK_TEST = False) or a higher MAX_EPOCHS.")
    return per_image, summary, found


def save_model(model, model_file, **metadata):
    """
    Save a trained U-Net, with everything needed to use it again, in one
    PyTorch file (for example unet_in2se3_atom_position.pth).

    The file holds a dict:
        state_dict  : the network's weights (model.net.state_dict())
        architecture, nb_classes, classes : to rebuild the same AtomAI network
        settings    : a copy of SETTINGS (config.settings_snapshot), so the
                      images are scaled, thresholded and divided the same way later
        history     : the loss of every training pass (model.history)
        versions    : torch and atomai versions used
        ...         : every keyword given in metadata (run name, seed, image
                      numbers, validation scores, ...), in plain Python types
    It is read by load_model, or by hand with torch.load(model_file, weights_only=True).

    Parameters
    ----------
    model : trained AtomAI Segmentor (from train_unet).
    model_file : str or Path, where to save it.
    **metadata : extra values to store; numpy and pandas values are converted
        to plain Python types (config.plain).

    Returns
    -------
    Path of the saved file.
    """
    from in2se3.config import plain, settings_snapshot
    checkpoint = dict(state_dict={name: tensor.detach().cpu() for name, tensor in model.net.state_dict().items()},
                      architecture="Unet", nb_classes=len(SETTINGS["CLASSES"]), classes=tuple(SETTINGS["CLASSES"]),
                      settings=settings_snapshot(), history=plain(getattr(model, "history", pd.DataFrame())),
                      versions=dict(torch=str(torch.__version__), atomai=str(getattr(aoi, "__version__", "?"))),   # str(): TorchVersion is refused by the safe loader
                      saved=time.strftime("%Y-%m-%d %H:%M:%S"), **plain(metadata))
    model_file = Path(model_file)
    torch.save(checkpoint, model_file)
    print(f"Saved the U-Net to {model_file.resolve()} ({model_file.stat().st_size / 1e6:.1f} MB)")
    return model_file


def check_test_images(checkpoint, run_name, test_ids):
    """
    Check that the test images about to be scored are exactly the ones held
    back when the saved U-Net was trained, and that none of them was a
    training or validation image. [Doc §5 p.5 "Separation"]

    Parameters
    ----------
    checkpoint : dict from load_model.
    run_name : str, from data.divide_images.
    test_ids : array of test image numbers, from data.divide_images.

    Returns
    -------
    None. Prints a confirmation.

    Raises
    ------
    ValueError if the run, the test images or the separation differ.
    """
    if checkpoint.get("run_name") != run_name:
        raise ValueError(f"The U-Net was trained on run {checkpoint.get('run_name')!r}, but these images give run {run_name!r}. "
                         "Use the same dataset and the same QUICK_TEST setting as in notebook 1.")
    if not np.array_equal(np.sort(test_ids), np.sort(checkpoint["test_ids"])):
        raise ValueError("The test images differ from the ones held back in notebook 1 (another SPLIT_SEED or N_TEST?). "
                         "Score only images the network never saw: retrain, or restore the saved settings.")
    seen_ids = set(checkpoint["train_ids"]) | set(checkpoint["validation_ids"])
    if seen_ids & set(int(image_id) for image_id in test_ids):
        raise ValueError("Some test images were used to train the U-Net.")
    print(f"OK: the {len(test_ids)} test images were held back in notebook 1 and never used for training or validation "
          f"({len(checkpoint['train_ids'])} training, {len(checkpoint['validation_ids'])} validation images).")


def load_model(model_file):
    """
    Load a U-Net saved by save_model, ready for predict_probabilities,
    run_unet and run_unets_on_sets.

    Parameters
    ----------
    model_file : str or Path, the .pth file from save_model.

    Returns
    -------
    model : AtomAI Segmentor with the saved weights, in evaluation mode, on
        the GPU if there is one.
    checkpoint : dict, everything else that was saved (settings, history,
        image numbers, scores, ...); see save_model.

    Raises
    ------
    FileNotFoundError if model_file does not exist.
    """
    model_file = Path(model_file)
    if not model_file.exists():
        raise FileNotFoundError(f"No saved U-Net at {model_file.resolve()}. Run notebook 1 (U-Net training) first, or fix MODEL_PATH.")
    checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)   # weights_only: PyTorch's safe loader
    model = aoi.models.Segmentor(checkpoint["architecture"], nb_classes=checkpoint["nb_classes"])
    model.net.load_state_dict(checkpoint["state_dict"])
    model.net.eval()                                                           # prediction mode; otherwise AtomAI's first predict() alters the network
    model.history = pd.DataFrame(checkpoint.get("history") or {})
    print(f"Loaded the U-Net from {model_file} (saved {checkpoint.get('saved', '?')}, run {checkpoint.get('run_name', '?')}, "
          f"trained on {checkpoint.get('trained_on', '?')}, on {model.device} now)")
    return model, checkpoint
