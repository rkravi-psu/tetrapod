# tetrapod: atomic column finding in In₂Se₃ STEM images

Find the atomic columns in HAADF-STEM images of quintuple-layer In₂Se₃ with a U-Net and with Atomap + MPFIT, and compare how accurately each method measures the interatomic distances (in-plane, out-of-plane and the van der Waals gap) against the known positions.

## Layout

```
tetrapod/
├── docs/source/                       ALL functions
│   ├── in2se3/                        the in2se3 package, one module per step (data, geometry, mpfit, atomap_finder, unet, scoring, plotting, ...)
│   ├── run_pipeline.py                the whole comparison from the command line
│   └── README.md                      the method reference: how every step works, settings, outputs, validation
├── test/
│   ├── 1_unet_training.ipynb          notebook 1: build and train the U-Net, check the accuracy, save the model
│   ├── 2_unet_vs_atomap_mpfit.ipynb   notebook 2: compare the U-Net with Atomap + MPFIT
│   ├── test_modules.py                checks every module on a small synthetic dataset
│   ├── make_synthetic_dataset.py      the synthetic dataset for those checks
│   └── hackathon_2026_challenge_1_20.ipynb   the earlier hackathon notebook
├── requirements.txt                   packages for pip
└── in2se3_environment.yml             conda environment "in2se3"
```

## Setup

```bash
conda env create -f in2se3_environment.yml        # or: pip install -r requirements.txt
conda activate in2se3
python -m ipykernel install --user --name in2se3 --display-name in2se3
```

You also need the dataset, `datasets_In2Se3.zip` (the zip or the unzipped folder).

## The two notebooks

Open them from the `test` folder with the **in2se3** kernel, and set `DATA_PATH` at the top of each one.

1. **`1_unet_training.ipynb`** trains the U-Net (AtomAI) on simple-probe-model renderings of the training images. It then checks the training on the validation images: loss curves, pixel accuracy (confusion matrix, IoU per class), missed and false columns, In/Se labels and the position error. It saves the network as **`test/unet_in2se3_atom_position.pth`**. The file holds the weights, all settings, the image split, the loss history and the accuracy scores.
2. **`2_unet_vs_atomap_mpfit.ipynb`** loads that file and checks that its test images are the ones held back in notebook 1. It runs Atomap + MPFIT and the U-Net on the same test images, in two versions: set A (simple probe model) and set B (the dataset's multislice images). It scores both methods with identical code: detection, position error per layer, distance errors, set A → B. It also shows how closely the two methods agree with each other.

Run notebook 1 first. Try `QUICK_TEST = True` in notebook 1 first to check that everything runs (a few minutes). Then set it back to `False`, restart the kernel and run all cells. Notebook 2 automatically uses the same mode as the saved model. Full U-Net training takes hours on a CPU and minutes on a GPU. Tables, figures and cached weights and fits go to `test/results/`.

## Other ways to run it

```bash
python docs/source/run_pipeline.py --data path/to/datasets_In2Se3.zip --quick-test   # the whole comparison, incl. Atomap's own fit and 3 U-Nets
python test/test_modules.py                                                          # check every module (about 5 minutes on a CPU)
```

See [docs/source/README.md](docs/source/README.md) for how each step works, every setting, the output files and the validation checks.
