"""
Check that every module runs ON ITS OWN, the way a user who picks only one
piece would use it, on the small synthetic dataset.

Each check runs in a FRESH Python process, so it can only use what it
imports itself: a variable that exists only because an earlier step created
it would fail here. Then the whole pipeline is run once with tiny settings.

    python test/test_modules.py                 # every module, then the whole pipeline
    python test/test_modules.py --skip-unet     # without PyTorch / AtomAI
    python test/test_modules.py --modules-only  # only the one-module checks

Run it from any folder. Outputs go to a temporary folder.

Needs: everything in requirements.txt.
"""
import argparse                                    # command-line options
import os                                          # environment of the child processes
import subprocess                                  # fresh Python process per check
import sys
import tempfile                                    # a folder for the test data and outputs
import textwrap                                    # tidy code snippets
import time
from pathlib import Path

TEST_FOLDER = Path(__file__).resolve().parent                      # this folder: make_synthetic_dataset.py
REPOSITORY = TEST_FOLDER.parent / "docs" / "source"                # the code: the in2se3 package and run_pipeline.py

PREAMBLE = """
import warnings; warnings.filterwarnings("ignore")
import numpy as np
DATA = r"{data}"
"""

CHECKS = {
    "mpfit (standalone, no other repository file)": """
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("mpfit_copy", r"{repo}/in2se3/mpfit.py")   # loaded as a lone file, as if copied elsewhere
        mpfit_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(mpfit_module)
        assert not any(name.startswith("in2se3") for name in sys.modules), "mpfit.py imported other repository files"
        rows, cols = np.mgrid[0:120, 0:120]
        true_yx = np.array([(y, x) for y in range(20, 101, 20) for x in range(20, 101, 20)], float) + 0.37
        image = sum(np.exp(-((cols - x) ** 2 + (rows - y) ** 2) / (2 * 3.0 ** 2)) for y, x in true_yx) + 0.1
        refined_yx, fit_stats = mpfit_module.mpfit(image, true_yx + 0.8, return_stats=True)
        error = np.abs(refined_yx - true_yx).max()                                   # no window touches the edge, so every column is kept
        peaks_table, runs_table = mpfit_module.stats_to_dataframe(fit_stats)
        assert error < 0.05, error
        print(f"largest position error {{error:.4f}} px, {{len(peaks_table)}} columns")
    """,
    "config + data": """
        from in2se3.config import SETTINGS
        from in2se3 import data
        SETTINGS["N_TEST"] = 8
        datasets = data.load_datasets(DATA)
        split = data.divide_images(datasets, DATA)
        known = data.known_columns(split["train_set"], split["train_ids"][0])
        assert len(split["test_ids"]) == 8 and len(known) > 50
        print(split["run_name"], len(known), "known columns in the first training image")
    """,
    "geometry (distances from known positions)": """
        from in2se3 import data, geometry
        dataset = next(iter(data.load_datasets(DATA).values()))
        known = geometry.known_geometry(dataset, 1)
        pairs = known["pairs"]
        means = pairs.groupby("layer_pair").distance_A.mean().round(3).to_dict()
        assert abs(means["L5-L1"] - 2.979) < 0.01 and abs(means["L1"] - 3.447) < 0.01, means
        print(means)
    """,
    "stats": """
        import pandas as pd
        from in2se3 import stats
        values, images = np.r_[np.full(10, 1.0), np.full(10, 3.0)], np.repeat([1, 2], 10)
        result = stats.confidence_interval(values, images)
        assert result["mean"] == 2.0 and result["images"] == 2
        print(stats.compare_within_images(pd.Series([1.0, 2.0, 3.0]), pd.Series([0.9, 1.9, 2.9]), "test", unit_factor=1))
    """,
    "structure (4b thresholds and symmetry)": """
        from in2se3 import data, structure
        from in2se3.config import SETTINGS
        dataset = next(iter(data.load_datasets(DATA).values()))
        geometry_by_image = structure.known_geometry_by_image(dataset, range(1, 21))
        assert not structure.check_layer_angles(geometry_by_image)
        spacings, geometry_by_image = structure.derive_geometry_thresholds(dataset, geometry_by_image)
        summary, symmetry = structure.symmetry_test(structure.known_distances(geometry_by_image))
        assert 1.6 < SETTINGS["GAP_MIN_A"] < 2.979 < SETTINGS["GAP_MAX_A"]
        print(symmetry)
    """,
    "calibration": """
        from in2se3 import data, structure, calibration
        dataset = next(iter(data.load_datasets(DATA).values()))
        summary = calibration.calibrate(dataset, structure.known_geometry_by_image(dataset, range(1, 6)))
        assert summary["average difference (%)"].abs().max() < 1, summary
    """,
    "simple_model (set A)": """
        from in2se3 import data, simple_model
        dataset = next(iter(data.load_datasets(DATA).values()))
        rendered = simple_model.render_set(dataset, [1, 2], copies=2, seed=0)
        assert len(rendered["images"]) == 4 and 1 + simple_model.SIM_ID_STEP in rendered["known_by_image"]
        print(rendered["info"].round(3).to_string())
    """,
    "atomap_finder (Atomap and Atomap + mpfit on one image)": """
        from in2se3 import data, atomap_finder, geometry
        dataset = next(iter(data.load_datasets(DATA).values()))
        image, pixel_size_A = dataset["images"][3], dataset["info"].pixel_size_A[3]
        known = data.known_columns(dataset, 3)
        for fit in ("atomap", "mpfit"):
            columns = atomap_finder.run_atomap(image, pixel_size_A, fit)
            partner = geometry.match_to_known(columns[["x", "y"]].to_numpy(), known[["x", "y"]].to_numpy(), pixel_size_A)
            scored = geometry.away_from_border(known[["x", "y"]].to_numpy(), image.shape, pixel_size_A)
            missed = ((partner < 0) & scored).sum()
            assert missed == 0, (fit, missed)
            print(fit, len(columns), "columns,", missed, "missed")
    """,
    "distances + scoring + plotting (from saved coordinates only)": """
        import pandas as pd
        from in2se3 import data, atomap_finder, distances, scoring, plotting
        dataset = next(iter(data.load_datasets(DATA).values()))
        set_b = scoring.make_eval_set("B", dataset)
        set_b["found"]["my method"] = {{image_id: atomap_finder.run_atomap(dataset["images"][image_id], dataset["info"].pixel_size_A[image_id], "atomap")
                                       for image_id in (1, 2, 3)}}
        scoring.add_known_geometry(set_b, [1, 2, 3])
        print(scoring.detection(set_b, "my method", [1, 2, 3]).to_string())
        walk = distances.walkthrough(set_b, "my method", 1)
        distances.print_walkthrough(walk, "my method", 1)
        plotting.plot_walkthrough(walk, "my method")
        steps, lanes = distances.measured_steps(set_b, "my method", [1, 2, 3])
        assert (steps.kind == "vdW gap").sum() > 0
    """,
    "unet (train one tiny network, find columns)": """
        from in2se3.config import SETTINGS
        from in2se3 import data, unet, geometry
        SETTINGS.update(MAX_EPOCHS=1, BATCH=4)
        dataset = next(iter(data.load_datasets(DATA).values()))
        arrays = unet.training_arrays(dataset, list(range(1, 9)), [9, 10])
        model = unet.train_unet(1, arrays, "tiny_unet.pt")
        columns = unet.run_unet(model, dataset["images"][11])
        assert set(columns.columns) == {{"x", "y", "element"}}
        print(len(columns), "columns found after one pass (not expected to be good)")
    """,
    "simple_model (render_test_set equals build_set_a's set A)": """
        from in2se3 import data, simple_model
        dataset = next(iter(data.load_datasets(DATA).values()))
        whole = simple_model.build_set_a(dataset, dataset, [1, 2], [3], [4, 5])
        alone = simple_model.render_test_set(dataset, [4, 5])
        assert all(np.array_equal(whole["set_a"]["images"][image_id], alone["images"][image_id]) for image_id in (4, 5))
    """,
    "unet (accuracy checks, save_model / load_model, notebook 1 and 2 helpers)": """
        from in2se3.config import SETTINGS, restore_settings, settings_snapshot
        from in2se3 import data, unet, scoring
        SETTINGS.update(MAX_EPOCHS=2, BATCH=4)
        dataset = next(iter(data.load_datasets(DATA).values()))
        arrays = unet.training_arrays(dataset, list(range(1, 9)), [9, 10])
        model = unet.train_unet(1, arrays, "tiny_unet.pt")
        assert len(model.history) == 2 and list(model.history.columns) == ["epoch", "training_loss", "validation_loss", "best"]
        assert len(unet.train_unet(1, arrays, "tiny_unet.pt").history) == 2           # reloaded weights bring their history
        confusion, per_class = unet.segmentation_scores(model, dataset, [9, 10])
        assert confusion.to_numpy().sum() == 2 * dataset["images"][9].size and "all" in per_class.index
        per_image, summary, found = unet.column_scores(model, dataset, [9, 10])
        assert len(per_image) == 2 and {{"missed (%)", "c-axis RMS (pm)"}} <= set(summary.index)
        unet.save_model(model, "tiny.pth", run_name="tiny", train_ids=np.arange(1, 9), validation_ids=[9, 10], test_ids=[11, 12],
                        quick_test=True, scores=per_class.to_dict(orient="index"))
        reloaded, checkpoint = unet.load_model("tiny.pth")
        image = dataset["images"][11]
        assert np.abs(unet.predict_probabilities(reloaded, image) - unet.predict_probabilities(model, image)).max() < 1e-5
        unet.check_test_images(checkpoint, "tiny", np.array([12, 11]))
        try:
            unet.check_test_images(checkpoint, "tiny", np.array([10, 11])); raise AssertionError("overlap not caught")
        except ValueError:
            pass
        SETTINGS["BATCH"] = 99
        assert restore_settings(checkpoint["settings"]) == ["BATCH"] and SETTINGS["BATCH"] == 4
        assert isinstance(SETTINGS["CLASSES"], tuple)
        sets = {{"A": scoring.make_eval_set("A", dataset), "B": scoring.make_eval_set("B", dataset)}}
        for eval_set in sets.values():
            eval_set["found"]["one"] = {{image_id: data.known_columns(dataset, image_id)[["x", "y", "element"]] for image_id in (11, 12)}}
            eval_set["found"]["two"] = {{image_id: table.assign(x=table.x + 0.1) for image_id, table in eval_set["found"]["one"].items()}}   # 0.1 px = 1 pm here
            scoring.add_known_geometry(eval_set, [11, 12])
        agreement = scoring.method_agreement(sets, "two", "one", [11, 12])
        print(agreement.to_string())
        assert abs(agreement.loc[("B", "all"), "RMS difference (pm)"] - 0.1 * dataset["info"].pixel_size_A[11] * 100) < 0.01
        print(scoring.distance_agreement(scoring.collect_errors(sets, ("one", "two"), [11, 12]), "two", "one").to_string())
    """,
}
NEEDS_UNET = {"unet (train one tiny network, find columns)", "unet (accuracy checks, save_model / load_model, notebook 1 and 2 helpers)"}


def run_check(name, code, data_folder, work_folder):
    """Run one check in a fresh Python process. Returns (passed, seconds, output)."""
    script = PREAMBLE.format(data=data_folder) + textwrap.dedent(code).format(repo=REPOSITORY)
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY), MPLBACKEND="Agg")
    start = time.time()
    result = subprocess.run([sys.executable, "-c", script], cwd=work_folder, env=environment, capture_output=True, text=True)
    return result.returncode == 0, time.time() - start, (result.stdout + result.stderr).strip()


def main():
    parser = argparse.ArgumentParser(description="Test every module on its own, then the whole pipeline.")
    parser.add_argument("--skip-unet", action="store_true", help="leave out everything that needs PyTorch / AtomAI")
    parser.add_argument("--modules-only", action="store_true", help="skip the whole-pipeline run")
    options = parser.parse_args()
    sys.path.insert(0, str(TEST_FOLDER))
    from make_synthetic_dataset import make_dataset

    with tempfile.TemporaryDirectory() as work_folder:
        data_folder = Path(work_folder) / "synthetic_data"
        make_dataset(data_folder, n_images=60)
        failures = []
        for name, code in CHECKS.items():
            if options.skip_unet and name in NEEDS_UNET:
                continue
            passed, seconds, output = run_check(name, code, data_folder, work_folder)
            print(f"{'PASS' if passed else 'FAIL'}  {name}  ({seconds:.0f} s)")
            if not passed:
                failures.append(name); print(textwrap.indent(output[-3000:], "      "))
        if not options.modules_only:
            pipeline_code = f"""
                from in2se3.config import SETTINGS
                SETTINGS.update(N_TEST=8, SIM_COPIES=2, SEEDS=(1,), MAX_EPOCHS=12, PATIENCE=3, BATCH=8)
                import run_pipeline
                results = run_pipeline.main(DATA, skip_unet={options.skip_unet})
                assert len(results["comparison"]) == 2 * {2 if options.skip_unet else 4}
            """
            passed, seconds, output = run_check("whole pipeline", pipeline_code, data_folder, work_folder)
            print(f"{'PASS' if passed else 'FAIL'}  whole pipeline (run_pipeline.main)  ({seconds:.0f} s)")
            if not passed:
                failures.append("whole pipeline"); print(textwrap.indent(output[-3000:], "      "))
        print("\nAll checks passed." if not failures else f"\n{len(failures)} check(s) failed: {failures}")
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
