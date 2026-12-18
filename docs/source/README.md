# In₂Se₃ atomic column finding: Atomap vs. Atomap + MPFIT vs. U-Net

Measure interatomic distances in HAADF-STEM images of quintuple-layer In₂Se₃, and compare how accurately a rule-based method and a neural network find the atomic columns.

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-AtomAI-orange) ![Platform](https://img.shields.io/badge/run%20on-local%20%7C%20Colab-lightgrey)

> **In the tetrapod repository** the code lives in `docs/source/` and the two notebooks in `test/`: `1_unet_training.ipynb` trains the U-Net, checks its accuracy and saves it as `unet_in2se3_atom_position.pth`; `2_unet_vs_atomap_mpfit.ipynb` loads it and compares it with Atomap + MPFIT. Commands below are run from the tetrapod folder.

## Overview

This code measures interatomic distances in HAADF-STEM images of a quintuple-layer (QL) crystal, β-In₂Se₃, and compares three ways of finding the atomic columns:

1. **Atomap**: Atomap's built-in 2D Gaussian fit (the baseline).
2. **Atomap + MPFIT**: the same starting points, refined with MPFIT, a 2D Gaussian plus a constant background per column.
3. **U-Net**: a neural network, built with AtomAI, that labels every pixel as background, In or Se.

Each method only produces coordinates. All three go through the same distance and scoring code, so any difference in the results comes from where each method put the atoms. Every method is scored against the known (ground-truth) positions.

It measures three kinds of distance: **in-plane** spacings, the four **out-of-plane** spacings inside a QL (L1–L2, L2–L3, L3–L4, L4–L5, always kept separate), and the **van der Waals (vdW) gap** between QLs. Each spacing is measured two ways, atom to atom and line to line.

### Key features

- Three column-finding methods scored side by side through **identical** distance and scoring code.
- Every spacing measured **atom to atom** and **line to line**.
- Scoring on two image sets: a simple probe model (set A) and the dataset's multislice images with channeling (set B).
- Settings fixed and saved before the test images are examined, with a warning if they change.
- Built-in sanity checks that stop the run when something is clearly wrong.
- Cached fits and trained weights, so only the first full run is slow.

## Table of contents

- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Data](#data)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Outputs](#outputs)
- [Testing the code](#testing-the-code)
- [Validating results](#validating-results)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [References](#references)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Repository structure

```
tetrapod/
├── README.md                    overview of the repository
├── requirements.txt             the packages for pip
├── in2se3_environment.yml       conda environment (named in2se3)
├── docs/source/                 ALL the code
│   ├── README.md                this file: the method reference
│   ├── run_pipeline.py          runs every part below, in order (the whole comparison)
│   └── in2se3/                  the code, one file per part
│       ├── __init__.py          makes the folder importable; imports nothing heavy
│       ├── config.py            SETTINGS, fixed names and colours, lock_settings, save/restore settings  (part 2)
│       ├── data.py              find, load and divide the dataset                         (part 3)
│       ├── geometry.py          layer angle, layer steps, pairs, matching: shared code    (part 4)
│       ├── stats.py             confidence intervals, bias tables                         (parts 4, 10)
│       ├── structure.py         checks on the known positions, thresholds, symmetry       (part 4)
│       ├── calibration.py       Stage 1: pixel size by FFT                                (part 5)
│       ├── simple_model.py      set A: the simple probe model                             (part 6)
│       ├── mpfit.py             the MPFIT fit, STANDALONE (no other repository file)      (part 7)
│       ├── atomap_finder.py     Stage 2: Atomap and Atomap + MPFIT                        (part 7)
│       ├── distances.py         Stage 3: distances from any method's coordinates          (parts 8, 9)
│       ├── unet.py              Stage 5: train, check, save, load and run the U-Net       (part 9)
│       ├── scoring.py           Levels 1-3, set A to B, the comparison table, method agreement (part 10)
│       └── plotting.py          every figure
└── test/
    ├── 1_unet_training.ipynb            build and train the U-Net, check its accuracy, save unet_in2se3_atom_position.pth
    ├── 2_unet_vs_atomap_mpfit.ipynb     compare the U-Net with Atomap + MPFIT on sets A and B
    ├── make_synthetic_dataset.py        a small fake dataset in the real format, for testing
    ├── test_modules.py                  runs every module on its own, then the whole pipeline
    └── hackathon_2026_challenge_1_20.ipynb   the earlier hackathon notebook
```

### Picking only the parts you need

Every file holds functions only: importing one runs nothing and needs no variable from another file. Values that the notebook kept in global variables are now passed in as arguments, and the shared settings live in one dictionary, `in2se3.config.SETTINGS`, that every file reads. A file needs only the files in its row below (and `config.py`), so copy those together. All of them are in `docs/source/in2se3/`.

| If you want... | Use | It also needs |
|---|---|---|
| The MPFIT fit in your own project | `mpfit.py` | nothing (numpy, pandas, scipy) |
| To load a dataset in this format | `data.py` | `config.py` |
| Atomap / Atomap + MPFIT positions for an image | `atomap_finder.py` | `geometry.py`, `mpfit.py`, `data.py` |
| Distances (in-plane, out-of-plane, vdW gap) from **any** coordinates | `geometry.py`, `distances.py` | `data.py` |
| Set-A images from known positions | `simple_model.py` | `data.py` |
| The U-Net | `unet.py` | `scoring.py` (only for its 20% check) and what that needs |
| Scores against the known positions | `scoring.py`, `stats.py` | `geometry.py`, `distances.py`, `data.py` |
| The whole comparison | `run_pipeline.py` | everything |

For example, the distances from your own coordinates:

```python
from in2se3 import data, distances, scoring
dataset = next(iter(data.load_datasets("datasets_In2Se3.zip").values()))
my_set = scoring.make_eval_set("B", dataset)
my_set["found"]["my method"] = {image_id: table_with_x_y_element for image_id, ...}   # your positions, in pixels
pairs = distances.measured_pairs(my_set, "my method", image_id)[1]                    # in-plane, out-of-plane, vdW gap
```

Only `unet.py` imports PyTorch and AtomAI, so everything else runs without them (`python docs/source/run_pipeline.py --skip-unet`).

## Requirements

### Hardware and software

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda.
- About 5 GB of free disk space for the packages (PyTorch is the large one), plus room for the dataset and outputs.
- An NVIDIA GPU is optional. Everything runs on a CPU, but training the U-Nets is much slower (see [Performance](#performance)). Without one, [Google Colab](#running-on-google-colab) is the easiest option.

### Python packages

| Package | Used for |
|---|---|
| `numpy`, `scipy` | arrays, smoothing, connected regions, least-squares fits, FFT, confidence intervals |
| `pandas` | every table |
| `matplotlib` | every figure |
| `scikit-image` | Otsu's threshold that separates bright In from dim Se |
| `tifffile` | reading the TIFF images and their headers |
| `hyperspy` | the image container that Atomap expects |
| `atomap` | peak finding, centre of mass and Atomap's own 2D Gaussian fit |
| `torch` (PyTorch) | the neural network; installed with AtomAI |
| `atomai` | the U-Net |
| `tqdm` | progress bars (optional) |
| `ipykernel` | lets Jupyter use the environment |
| `six` | needed by one of HyperSpy's dependencies, but not always installed with it |

MPFIT is **not** a separate package. The MPFIT fitting code is included in this repository (adapted from a labmate's implementation and built on `scipy.optimize.curve_fit`), so nothing extra is installed for it.

## Installation

### Option 1: from `in2se3_environment.yml` (recommended)

```bash
git clone <this-repository-url>
cd tetrapod
conda env create -f in2se3_environment.yml
conda activate in2se3
```

This installs the CPU build of PyTorch. For a GPU, see [GPU support](#gpu-support) below.

### Option 2: step by step

The code was developed with Python 3.13. If a package will not install on your Python version, use `python=3.11` instead.

```bash
conda create -n in2se3 python=3.13 -y
conda activate in2se3
```

<a id="gpu-support"></a>**GPU support.** If you have an NVIDIA GPU, install the GPU build of PyTorch first. Go to <https://pytorch.org/get-started/locally/>, choose your operating system, pip and your CUDA version, and run the command it gives you. It looks like this (the CUDA version in the address will differ):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Skip that step on a CPU-only computer; the next command installs the CPU build of PyTorch.

Then install everything else:

```bash
pip install "torch<2.10" atomap atomai hyperspy tifffile scipy pandas matplotlib scikit-image six tqdm ipykernel
```

The same packages are listed in `requirements.txt`, so `pip install -r requirements.txt` also works inside any Python 3.11+ environment.

### Register the Jupyter kernel

```bash
python -m ipykernel install --user --name in2se3 --display-name in2se3
```

### Verify the installation

```bash
python -c "import atomap.api, atomai, hyperspy.api, torch; print('AtomAI', atomai.__version__, '| PyTorch', torch.__version__, '| GPU:', torch.cuda.is_available())"
```

The setup step of the code prints the same line. `GPU: True` means PyTorch found a GPU. `GPU: False` is fine on a CPU-only computer, but if you do have an NVIDIA GPU it means the CPU build of PyTorch was installed; reinstall it with the command from pytorch.org.

## Quick start

1. Create the `in2se3` conda environment (see [Installation](#installation)), or open the code on Google Colab with a GPU runtime.
2. Download the dataset zip (`datasets_In2Se3.zip`).
3. From the tetrapod folder, run a quick trial to check that everything works:
   `python docs/source/run_pipeline.py --data path/to/datasets_In2Se3.zip --quick-test`
4. Run the real analysis: `python docs/source/run_pipeline.py --data path/to/datasets_In2Se3.zip`
5. Go through the [validation checks](#validating-results), then read `comparison_table_<run>.csv` and `comparison_<run>.png`.

`run_pipeline.py` runs the parts in the order listed in [How it works](#how-it-works). To run a single part, import its file (see [Picking only the parts you need](#picking-only-the-parts-you-need)).

## Usage

### Running locally

From a terminal:

```bash
conda activate in2se3
python docs/source/run_pipeline.py --data path/to/datasets_In2Se3.zip              # add --quick-test, --retrain or --skip-unet as needed
```

Or from Jupyter (choose the **in2se3** kernel), to see the figures inline:

```python
import sys; sys.path.insert(0, "path/to/tetrapod/docs/source")     # not needed if Jupyter was started in docs/source
import run_pipeline
results = run_pipeline.main("path/to/datasets_In2Se3.zip", quick_test=True)
```

Outputs are written to the **current working folder** (the folder Jupyter or Python was started from), so start it in the folder where you want the results to go. Tables show as rich tables in Jupyter and as plain text in a terminal; with plain `python` the figures are saved and closed instead of shown.

### Running on Google Colab

Colab needs no local install and gives you a free GPU, which makes U-Net training take minutes instead of hours.

1. Upload `datasets_In2Se3.zip` to your Google Drive, for example to `MyDrive/`.
2. Open a new Colab notebook and choose **Runtime → Change runtime type → GPU** (for example T4).
3. Run these cells (allow the Drive access when asked):

   ```python
   !git clone <this-repository-url> tetrapod
   !pip install -q -r tetrapod/requirements.txt
   from google.colab import drive; drive.mount("/content/drive")
   ```
4. If Colab asks you to **restart the session** after the install, do so and run the last line again.
5. Run the pipeline, changing the path if your zip is somewhere else in Drive:

   ```python
   !cd /content && python tetrapod/docs/source/run_pipeline.py --data /content/drive/MyDrive/datasets_In2Se3.zip
   ```
6. Check that training prints `training on cuda`.

**Save your outputs.** Colab's working folder (`/content`) is deleted when the session ends. Before you close it, copy the results to Drive, for example:

```python
!mkdir -p /content/drive/MyDrive/in2se3_results
!cp /content/*.csv /content/*.png /content/*.json /content/*.pt /content/*.txt /content/drive/MyDrive/in2se3_results/
```

Copying the `.pt` U-Net weights and the coordinate files back into the working folder in a later session lets the code reuse them instead of training and fitting again.

## Data

### `DATA_PATH`

`DATA_PATH` points at **either** the dataset zip **or** the unzipped folder. A zip is read directly, without unpacking it. Give it as `--data` to `run_pipeline.py`, or as the first argument of `run_pipeline.main()` or `data.load_datasets()`:

```bash
python docs/source/run_pipeline.py --data "C:\path\to\datasets_In2Se3.zip"      # Windows: keep the quotes
python docs/source/run_pipeline.py --data /home/you/data/datasets_In2Se3.zip      # macOS or Linux
```

In Python, write a Windows path as `r"C:\path\to\datasets_In2Se3.zip"`; the `r` keeps the backslashes.

### Layout the code expects

The code searches the whole zip or folder for **sets**. A set is any folder that holds a `labels.csv`:

```
datasets_In2Se3.zip  (or an unzipped folder)
└── N1000_clean10_low0_high90/        <- one set; the name is only an example
    ├── labels.csv                    <- known positions, required
    ├── recipe.json                   <- how the set was made, optional but recommended
    ├── img_0001.tif
    ├── img_0002.tif
    └── ...
```

- **Images**: `.tif` or `.tiff`, one 2D image per file. The TIFF description holds a JSON header with `image_id`, `pixel_A` (pixel size in Å), `thickness_nm` and `group` (dose group, for example clean or noisy). If the header is missing, the image number is taken from the last number in the file name and the pixel size from `recipe.json`.
- **`labels.csv`**: one row per known atomic column, with the columns `image_id`, `x_px`, `y_px`, `type` (`In` or `Se`) and `layer` (`L1` to `L5`). Positions are in pixels: whole numbers are pixel centres, `x` runs right and `y` runs down.
- **`recipe.json`**: how the set was made, for example its `kind`, the structure file it came from and the simulated cell size (`source_cell_A`). The code prints it so you can check that the images are a multislice simulation (see [Validating results](#validating-results)).

### How the images are divided

- **One set** (the normal case): the images are shuffled with `SPLIT_SEED`, `N_TEST` of them (200) are held back for testing and never used for training or tuning, and the rest are split 80% training / 20% validation.
- **Two sets**: the set whose `recipe.json` says `"kind": "training"` is used for training and validation, and the other one is used for testing.

### Set A and set B

Every method is scored on the same test images in two versions:

- **Set A** uses a simple probe model. The code renders it from the known positions: a 200 kV probe is placed at each known column and scaled by the column's intensity, so the probe tails overlap but there is no channeling. The probe width and In/Se ratio ranges are measured on the training images, and noise is matched to the matching dataset image, so A and B differ only in the imaging physics. The diffuse background between columns in set B (thermal diffuse scattering) is left out of set A on purpose; the U-Net input is scaled so that every image's floor sits near 0 instead.
- **Set B** is the dataset's own images, a multislice simulation (20 frozen phonons, 10 to 50 nm thick) that includes channeling.

The U-Net is trained **only** on set-A-style images. A separate check network (`U-Net B-trained 1`) is trained on the dataset's own training images; if it does well on set B while the set-A networks don't, the loss comes from the training images, not from the U-Net. The main question is which method loses more accuracy going from A to B, and the main comparison is made on set B.

## Configuration

### `DATA_PATH`

See [Data](#data).

### `--quick-test`

`--quick-test` (or `main(..., quick_test=True)`) runs a small trial to check that the whole pipeline works from start to finish. It uses only a few hundred images, 24 test images, one U-Net (seed 1), one set-A rendering per image, at most 10 training passes (stopping after 2 without improvement) and a batch size of 8. Its file names end in `_quicktest`, so they never overwrite a full run. **Never report numbers from a quick test.**

Run once with it, fix anything that breaks, then run again without it.

### `SETTINGS`

Every other parameter lives in one dictionary, `SETTINGS`, in `in2se3/config.py`. Every file reads that same dictionary, so change a value **inside `SETTINGS`**, either by editing `config.py` or in your own script before running anything (for example `from in2se3.config import SETTINGS; SETTINGS["MIN_LINE"] = 3`), never by creating a new variable with the same name.

Each value is tagged in the code: `[Doc ...]` means it comes from the challenge document, `[Data]` from the dataset's files, and `[Choice]` means it was decided here.

**The settings are fixed before the test images are looked at.** The first time the test images are used, `SETTINGS` is saved to `fixed_settings_<run>.json`. On later runs the code compares the current settings with that file and prints a warning listing any keys that changed, so you can report the change. It cannot stop you changing a setting. To start over cleanly with new settings, delete `fixed_settings_<run>.json` (and the saved coordinates and weights; see [Outputs](#outputs)).

The main groups:

| Group | Keys | What they control |
|---|---|---|
| Dividing the images | `N_TEST`, `VAL_FRACTION`, `SPLIT_SEED` | number of test images, validation share, repeatable shuffle |
| Geometry | `DERIVE_GEOMETRY`, `LAYER_BREAK_A`, `GAP_MIN_A`, `GAP_MAX_A`, `MIN_LINE`, `EDGE_A` | how columns are grouped into layers, which steps count as a vdW gap, the minimum atoms per fitted line, the border that is not scored. With `DERIVE_GEOMETRY=True` the three thresholds are measured from the known layers of the training images, so you normally don't set them by hand |
| Atomap starting points | `SMOOTH_PX`, `ATOMAP_SEP_A`, `ATOMAP_PERCENT_NN` | Gaussian smoothing, minimum peak separation, centre-of-mass circle size. The first two are tuned automatically on 40 training images |
| Gaussian fits | `RULE_BASED_FITS`, `GAUSSIAN_FIT_METHOD`, `MPFIT_*` | which rule-based fits are run and scored, which one is shown in the step-by-step plots, and MPFIT's window, tolerance and background |
| U-Net | `CLASSES`, `DISK_A`, `LEARNING_RATE`, `THRESHOLD`, `PATCH_PX`, `TILE_OVERLAP_PX`, `BATCH`, `PATIENCE`, `MAX_EPOCHS`, `SEEDS`, `UNET_TRAIN_ON`, `UNET_CHECK_ON_DATASET`, `UNET_CHECK_SEEDS`, `NORMALIZE_PERCENTILES`, `NORMALIZE_SMOOTH_PX` | label disks, training, early stopping, number of networks, whether to train on set-A renderings (`"simple model"`, the default) or on the dataset's own images (`"dataset"`), the extra check network trained on the dataset's images, and how images are scaled to 0 to 1 |
| Set A model | `SIM_KV`, `SIM_CONVERGENCE_MRAD`, `DERIVE_SIM_MODEL`, `SIM_PROBE_FWHM_A`, `SIM_IN_SE_RATIO`, `SIM_COPIES`, `SIM_MATCH_NOISE`, `SIM_SEED` | the probe, the random ranges of probe size and In/Se brightness ratio (measured on the training images when `DERIVE_SIM_MODEL` is on), how many renderings per image, and noise matching |
| Scoring | `MATCH_A`, `CONFIDENCE` | match distance to the known positions (0.5 Å) and confidence level (95%) |

Settings you are most likely to change:

- `BATCH`: lower it (for example to 8 or 4) if you run out of GPU or CPU memory during training.
- `SEEDS`: `(1,)` trains one U-Net instead of three, which saves time but no longer shows run-to-run variation.
- `RULE_BASED_FITS`: remove `"mpfit"` to skip the slower MPFIT fit.

### `--retrain`

Trained U-Net weights are saved as `unet_<run>_<setA|dataset>_seed<n>.pt` and reused on the next run. Use `--retrain` (or `main(..., retrain=True)`) to ignore them and train again, for example after changing a U-Net or set-A setting. The file name records whether the network was trained on set-A renderings or on the dataset's images, so the wrong kind is never loaded by mistake.

The Atomap and MPFIT coordinates are cached the same way: they are saved, with a small `.txt` stamp of the settings and images used, and reloaded only when the stamp still matches. Change a setting and they are fitted again automatically.

## How it works

`run_pipeline.py` runs these parts in order. The file of each part is in its heading; every figure is drawn by `plotting.py`.

### 1. Setup

Install the packages (see [Installation](#installation)) and check them with the one-line test there. AtomAI and PyTorch are imported only by `unet.py`, so the other parts run without them.

### 2. Path and settings (`config.py`, `run_pipeline.py`)

`config.py` defines `SETTINGS` and the function that saves and checks the fixed settings; `run_pipeline.py` takes the data path and the quick-test switch.

### 3. Load the data (`data.py`)

Finds every set (folder with `labels.csv`), reads the images and their headers, the known positions and `recipe.json`, and divides the images into training, validation and test. A plot shows the known positions on three training images as a check by eye.

### 4. Shared geometry, distance and scoring code (`geometry.py`, `structure.py`, `stats.py`)

All methods use exactly these functions.

- **Layer direction.** The image is never rotated, because interpolation would blur and shift the columns. The coordinates are rotated instead. The code looks at directions between columns about 3.45 Å apart and picks the one where every row is evenly bright (In) or evenly dim (Se), since each layer holds a single element. A line fit through all layers refines the angle and sets the in-plane axis and the c-axis.
- **Spacings.** In-plane spacings are between neighbours in the same layer. Out-of-plane spacings go from each atom to the closest atom in the next layer, keeping only the part along c. The four spacings inside a QL are kept separate.
- **vdW gap checks.** A step only counts as a vdW gap if its size is in the gap range, the layers on both sides are dim (Se), and every lane between gaps has exactly five layers. The lane check matters most: a missed In layer leaves two Se layers that look like a gap in both size and intensity. Steps that fail are called doubtful and left out.
- **Atom to atom vs. line to line.** Atom to atom uses the actual pair of atoms, so each value reflects that spot in the crystal. Line to line uses the best-fit line through each layer (its mean position along c), so random errors average out and the spread shrinks, but it assumes flat, parallel layers and cannot remove a bias that shifts a whole layer. Atom to atom is the main result and line to line is the check.
- **Layer thresholds from the known layers.** With `DERIVE_GEOMETRY=True`, the gap and layer-break thresholds are measured from the known positions of the training and validation images only. The run stops with a message if the vdW gap is not clearly wider than every spacing inside a QL.
- **Symmetry check.** The four out-of-plane spacings are measured from the known positions and compared within each image, to test rather than assume that the structure is symmetric.

### 5. Calibration by FFT (`calibration.py`)

Measures the in-plane repeat and the QL repeat from each image's Fourier transform and compares the average with the known lattice. On this simulated data the true pixel size is in every header, so nothing later depends on this step; on real data this is how you would calibrate the pixel size.

### 6. Set A rendering (`simple_model.py`)

Renders the set-A images from the known positions: an aberration-free 200 kV probe convolved with a Gaussian source, one probe per column, In scaled by a random In/Se ratio and a random probe size. With `DERIVE_SIM_MODEL=True` both ranges are the 5th to 95th percentiles measured by fitting a Gaussian to the known columns of the training images (on the In2Se3 dataset: probe 0.89 to 1.57 Å, In/Se 1.46 to 2.28; the old fixed 0.6 to 1.0 Å made set-A columns too sharp). Noise is shot noise plus read noise, matched to the dataset image. A table then compares set A and set B on column width, In/Se ratio, background floor and noise. It produces the U-Net's training images (`SIM_COPIES` renderings of every training and validation image) and the test images of set A. It also prints `recipe.json`, so you can confirm that set B is a multislice simulation.

### 7. Atomap and Atomap + MPFIT (`atomap_finder.py`, `mpfit.py`)

1. **Smoothing.** A Gaussian filter (`SMOOTH_PX`, 1.5 px to start) cuts noise without blending In and Se together. It is used only to find starting points.
2. **Peak detection.** Local maxima at least `ATOMAP_SEP_A` (0.6 Å to start) apart are kept.
3. **Centre of mass.** Each peak moves to the intensity-weighted centre inside a circle of radius 40% of the nearest-neighbour distance, using the **original, unsmoothed** image from here on.
4. **2D Gaussian fit.** Each column is fitted with a 2D Gaussian (height, two widths, centre and rotation angle).
   - *Atomap's own fit* subtracts the background inside the centre-of-mass circle. If a fit fails, it retries with a smaller circle and falls back to the centre of mass.
   - *MPFIT* fits the Gaussian together with a constant background as a free parameter, in a square window 0.35 times the median column spacing on each side, and reports a position uncertainty per column.
5. **In or Se.** Columns are labelled by brightness, with Otsu's threshold splitting bright (In) from dim (Se).

The smoothing and separation are tuned on 40 training images, then the settings are locked, and only then are both fits run on every test image of set A and set B. Each fit is scored as its own method.

### 8. Distances from the Atomap positions (`distances.py`)

Walks through one test image step by step (layer angle, pairs, sorting into in-plane / out-of-plane / vdW gap, the gap checks), then draws colour maps and histograms of each distance type over all test images, both atom to atom and line to line. It uses only the found coordinates, never the known ones.

### 9. The U-Net (`unet.py`)

1. **Labels.** Class maps (background, In, Se) with disks of radius 0.4 Å at each known column, for the training and validation images only.
2. **Training.** Images are scaled to 0 to 1 (the smoothed 1st and 99th percentiles go to 0 and 1, so the background floor is near 0 in both sets) and fed in as 256 × 256 px patches with random crops and flips. Cross-entropy loss, Adam with learning rate 10⁻³, stopping after five passes without a lower validation loss (100 at most), keeping the best weights. Three networks with different seeds are trained on set A to show run-to-run variation, plus one check network trained on the dataset's own images (`UNET_CHECK_ON_DATASET`).
3. **Prediction.** An image is split into overlapping 256 px patches, each is predicted, and they are stitched back with less weight near the edges.
4. **Coordinates.** Each class map is thresholded at 0.5, and the probability-weighted centre of each connected region gives a sub-pixel position; the element comes from the map it came from.
5. **Distances.** The same steps as part 8, on the U-Net's positions.

### 10. Comparison on sets A and B (`scoring.py`)

Found columns are matched to the known positions within 0.5 Å. Position and distance errors use only columns that **every** method found, so the comparison is fair. Every error is found minus known, in pm, with 95% confidence intervals built from one mean per image.

- **Level 1, detection:** missed columns, false columns, and In/Se labels correct. Read this first, since a method that skips hard columns can look more accurate than it is.
- **Gap checks** on each method's own layers.
- **Level 2, position error per layer:** bias and spread in-plane and along c for each of the five layers, including the pull of outer Se toward In.
- **Level 3, distance error:** atom to atom and line to line, for in-plane, each out-of-plane spacing and the vdW gap.
- **Symmetry of errors:** whether a method treats both sides of a QL alike.
- **Set A to set B:** which method loses more accuracy, measured within each image.
- **Thickness and noise** (set B): how the errors change with sample thickness and dose group.
- **The comparison table and figure**, the final deliverable.

A method is only called better when the confidence intervals don't overlap.

## Outputs

Everything is written to the current working folder. `<run>` is the name of the training set folder plus `_v6`, and `_quicktest` for a quick test. (v6 changed set A and the U-Net input scaling, so weights and coordinates saved by v5 are not reused.) `<set>` is `A` or `B`.

**Main results**

| File | Contents |
|---|---|
| `comparison_table_<run>.csv` | the final comparison: one row per set and method, with the headline number of each level |
| `comparison_<run>.png` | the same comparison as a figure |

**Detailed tables and figures**

| File | Contents |
|---|---|
| `level1_detection_<run>.csv` | missed, false and In/Se-correct rates per method and set |
| `gap_checks_<run>.csv` | doubtful gaps, lanes without five layers and wrong gaps accepted, per method |
| `level2_localization_<run>.csv`, `.png` | position bias and spread per layer, in-plane and along c |
| `level3_distance_<run>.csv` | distance errors, atom to atom |
| `level3_line_to_line_<run>.csv` | distance errors, line to line vs. atom to atom |
| `symmetry_of_errors_<run>.csv` | errors on the two sides of a QL compared |
| `set_A_to_B_<run>.csv` | change in accuracy from set A to set B, per method |
| `thickness_<run>.csv`, `.png` | errors by thickness and dose group (set B) |
| `maps_<run>_set<set>_<method>.png` | colour maps and histograms of each distance type |
| `line_maps_<run>_set<set>_<method>.png` | line-to-line histograms |
| `layer_distances_<run>_set<set>_<method>.csv` | every measured distance |

**Saved so they can be reused**

| File | Contents |
|---|---|
| `fixed_settings_<run>.json` | the settings as they were when the test images were first used |
| `coordinates_<run>_set<set>_atomap_<atomap\|mpfit>.csv` + `.txt` | found columns from the two rule-based fits, and a stamp of the settings used |
| `coordinates_<run>_set<set>_U-Net_<n>_<tag>.csv` | found columns from each U-Net (`U-Net_B-trained_<n>_dataset` for the check network) |
| `unet_<run>_<setA\|dataset>_seed<n>.pt` | trained U-Net weights |

To force everything to be recomputed, delete the coordinate files and weights, or use `--retrain` for the U-Nets.

## Testing the code

`test/test_modules.py` makes a small synthetic dataset in the same format as the real one (60 images of round Gaussian columns, not a multislice simulation), runs **each file on its own in a fresh Python process**, so a missing variable can't hide, and then runs the whole pipeline with tiny settings:

```bash
python test/test_modules.py               # about 5 minutes on a laptop CPU
python test/test_modules.py --skip-unet   # without PyTorch / AtomAI
```

It checks only that the code runs and finds the columns, not the physics. To try the pipeline by hand on the same data, run `python test/make_synthetic_dataset.py synthetic_data` and then `python docs/source/run_pipeline.py --data synthetic_data`.

## Validating results

Go through these in order on a full run (without `--quick-test`). If one fails, fix it before reading the comparison.

1. **The known positions line up with the image.** When the data loads, the known-position marks should sit on the bright columns in the three example images, and the brightness ratio in each title should be well above 1. If the marks are off, the coordinate convention or the image files are wrong.
2. **The layer direction is right.** The geometry check should report the layer direction correct in nearly every training and validation image. It lists any images where it is wrong.
3. **The vdW gap is clearly wider than the spacings inside a QL.** The run stops with a message if it isn't, when the thresholds are measured from the known layers.
4. **The data is a multislice simulation.** The `recipe.json` printed in the set-A step should say the dataset is a multislice (channeling) simulation. Only then does the A → B comparison measure the effect of channeling.
5. **The FFT calibration agrees on average.** Single images were stretched and sheared by up to about 2% on purpose, so they can disagree individually; the average should agree with the known lattice.
6. **Atomap misses or invents few columns.** The Atomap checkpoint reports missed and false columns for both fits on both sets; both should be low.
7. **Doubtful gaps are near zero, and almost every lane has five layers.** Checked first on the walkthrough image, then on all test images, then per method. If there are many doubtful gaps, the maps and histograms only describe the parts of the crystal that were found cleanly, and spreads will look smaller than they are.
8. **The U-Net trained properly.** The run **stops on its own** if a trained U-Net misses more than 20% of the columns on set A, the kind of image it was trained on. On set B a high miss rate is a result, not an error, and is reported.
9. **The settings did not change.** You should see `Settings unchanged since they were fixed`, not a warning. If you see a warning, say so when you report the results.
10. **Read detection before accuracy.** In the comparison, look at missed columns first: a method that skips hard columns can look more accurate than it is.

MPFIT's per-column uncertainty reflects only fit statistics, not bias, so judge accuracy from the errors against the known positions, not from that uncertainty.

## Performance

These depend heavily on your hardware. The code prints its own estimates as it goes (minutes per test set for the Gaussian fits, minutes per pass for training), so watch the first ones.

| Step | Laptop CPU | Colab GPU |
|---|---|---|
| Training three U-Nets (about 1,900 training images) | **hours** | **minutes** |
| Atomap and MPFIT fits on the test images of both sets | CPU only; see the printed estimate | CPU only; a GPU does not speed this up |
| Set A rendering | CPU only; the code prints how long it took | CPU only |
| `--quick-test` | much shorter than a full run (one small U-Net, 24 test images) | much shorter than a full run |

Ways to save time:

- Saved U-Net weights and fitted coordinates are reused on the next run, so only the first full run is slow.
- `SEEDS=(1,)` trains one U-Net instead of three.
- Remove `"mpfit"` from `RULE_BASED_FITS` to skip the MPFIT fit.
- Use Colab with a GPU for training.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Nothing found at ... Change DATA_PATH` | `DATA_PATH` is wrong. Check the path and, on Windows, keep the `r` before the string. |
| `No labels.csv found` | `DATA_PATH` points at the wrong zip or folder, or the set folders lack `labels.csv`. |
| `ModuleNotFoundError` | The wrong kernel is selected. Pick **in2se3**, or run the `pip install` line in the environment and restart the kernel. |
| `GPU: False` on a computer with an NVIDIA GPU | The CPU build of PyTorch is installed. Reinstall it with the command from pytorch.org. |
| Out of memory during training | Lower `SETTINGS["BATCH"]`. |
| A U-Net "missed over 20% of the columns" | It is not trained well enough to compare. Run with `--retrain` and a higher `MAX_EPOCHS`, or use more images (not `--quick-test`). |
| `WARNING: [...] changed since the test images were first examined` | A setting changed after the test images were used. Report it, or delete `fixed_settings_<run>.json` and the cached results to start again cleanly. |
| `ModuleNotFoundError: No module named 'in2se3'` | Run from `docs/source`, or add it to the path: `import sys; sys.path.insert(0, "path/to/tetrapod/docs/source")`. |
| `AttributeError: module 'torch.jit' has no attribute 'script'` when importing AtomAI | The newest PyTorch is too new for AtomAI's dependencies. Install `pip install "torch<2.10"` (2.9.1 is tested). |
| `No module named 'six'` when importing Atomap | `pip install six`. |
| Colab results disappeared | `/content` is wiped when the session ends. Copy outputs to Drive before closing. |
| Colab asks to restart after installing | Restart, then run the setup step again. |

## Limitations

- **Distance, not force.** The vdW results are distances across the gap; they do not measure how strong the attraction is.
- **Doubtful steps are left out.** If a method has many, its maps and histograms show only part of the crystal.
- **One simulated crystal.** All images come from one In₂Se₃ structure, changed by tilt, stretching, blur, noise and thickness. This does not show that the U-Net works on a different structure or on experimental images.
- **Set A is rendered here** from the dataset's own known positions, because the dataset has one kind of image.
- **Single-column fits are biased.** Each column is fitted on its own, so the tail of a bright In column can pull a nearby outer Se centre toward it, making vdW gaps come out larger than they are. A constant background cannot follow intensity changes across a layer.
- **The U-Net only knows set-A physics.** Differences in noise, thickness, channeling or distortion can hurt it on set B and on real data, and two neighbouring regions of the same class can merge above the threshold and be counted as one column.
- **Other error sources** include tilt and drift, overlapping In and Se intensity, and the uncalibrated scale of experimental images.

## References

If you use this code, please cite the methods it builds on:

- Nord, M., Vullum, P. E., MacLaren, I., Tybell, T. & Holmestad, R. (2017). Atomap: a new software tool for the automated analysis of atomic resolution images using two-dimensional Gaussian fitting. *Adv. Struct. Chem. Imaging* 3, 9. doi:10.1186/s40679-017-0042-5
- Mukherjee, D., Miao, L., Stone, G. & Alem, N. (2020). mpfit: a robust method for fitting atomic resolution images with multiple Gaussian peaks. *Adv. Struct. Chem. Imaging* 6, 1. doi:10.1186/s40679-020-0068-y
- Ronneberger, O., Fischer, P. & Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015*, LNCS 9351, 234–241. doi:10.1007/978-3-319-24574-4_28
- Ziatdinov, M., Ghosh, A., Wong, C. Y. & Kalinin, S. V. (2022). AtomAI framework for deep learning analysis of image and spectroscopy data in electron and scanning probe microscopy. *Nat. Mach. Intell.* 4, 1101–1112. doi:10.1038/s42256-022-00555-8
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. Syst. Man Cybern.* 9, 62–66. doi:10.1109/TSMC.1979.4310076
- Kingma, D. P. & Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR 2015*, arXiv:1412.6980
- Pennycook, S. J. & Jesson, D. E. (1990). High-resolution incoherent imaging of crystals. *Phys. Rev. Lett.* 64, 938–941. doi:10.1103/PhysRevLett.64.938
- Pennycook, S. J. & Jesson, D. E. (1991). High-resolution Z-contrast imaging of crystals. *Ultramicroscopy* 37, 14–38. doi:10.1016/0304-3991(91)90004-P
- Kirkland, E. J. (2010). *Advanced Computing in Electron Microscopy*, 2nd ed., Springer.

## Acknowledgments

- The analysis follows the SKKU hackathon challenge document, *Measuring Interatomic Distances in STEM Images of Quintuple-Layer Materials*.
- The MPFIT fitting code is adapted from a labmate's implementation of Mukherjee *et al.* (2020).
- Column finding relies on [Atomap](https://atomap.org), [HyperSpy](https://hyperspy.org) and [AtomAI](https://github.com/pycroscopy/atomai).

## License

No license file has been added to this repository yet.
