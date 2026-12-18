"""
Run the whole comparison, start to finish: Atomap, Atomap + mpfit and U-Net
on sets A and B. The same steps, in the same order, as the v5 notebook.

Usage
-----
    python run_pipeline.py --data path/to/datasets_In2Se3.zip --quick-test   # a short trial. NOT for results
    python run_pipeline.py --data path/to/datasets_In2Se3.zip                # the real analysis
    python run_pipeline.py --data ... --skip-unet                            # rule-based methods only (no PyTorch needed)

Outputs are written to the CURRENT working folder, so start it in the folder
where you want the results to go. To change a setting, edit SETTINGS in
in2se3/config.py, or import this file and call main() after changing
SETTINGS yourself:

    from in2se3.config import SETTINGS
    import run_pipeline
    SETTINGS["SEEDS"] = (1,)
    run_pipeline.main("datasets_In2Se3.zip")

Each step below says which module it comes from, so you can run any part on
its own; see the README, "Repository structure".
"""
import argparse                                    # command-line options
import warnings                                    # silences harmless library messages

warnings.filterwarnings("ignore")                  # set before the imports below, which raise some

import numpy as np
import pandas as pd

from in2se3.config import RULE_BASED_NAME, SETTINGS, set_lattice_from_recipe, show, use_quick_test
from in2se3 import (atomap_finder, calibration, data, distances, plotting, scoring, simple_model, structure)


def main(data_path, quick_test=False, retrain=False, skip_unet=False):
    """
    Run every step of the pipeline. [Notebook sections 3-10]

    Parameters
    ----------
    data_path : str or Path, the dataset zip or unzipped folder.
    quick_test : bool, True = a short trial with few images. NOT for results.
    retrain : bool, True = ignore saved U-Net weights and train again.
    skip_unet : bool, True = score only the rule-based methods (PyTorch and
        AtomAI are then never imported).

    Returns
    -------
    dict with every main table, keyed by name ("level1", "comparison", ...).
    """
    if quick_test:
        use_quick_test()                                                       # smaller sizes for a quick trial

    # --- 3. Load the data (data.py) ---
    datasets = data.load_datasets(data_path)
    split = data.divide_images(datasets, data_path, quick_test)
    train_set, test_set, run_name = split["train_set"], split["test_set"], split["run_name"]
    train_ids, validation_ids, test_ids = split["train_ids"], split["validation_ids"], split["test_ids"]
    plotting.plot_known_positions(train_set, train_ids[:3])                    # marks should sit on the bright spots

    # --- 4. Known geometry, 4b thresholds and 5 symmetry (structure.py) ---
    set_lattice_from_recipe(train_set["recipe"])
    check_ids = np.concatenate([train_ids, validation_ids])                    # never the test images
    geometry_check = structure.known_geometry_by_image(train_set, check_ids)
    structure.check_layer_angles(geometry_check)
    _, geometry_check = structure.derive_geometry_thresholds(train_set, geometry_check)
    known_distance_table = structure.known_distances(geometry_check)
    known_summary, symmetry_results = structure.symmetry_test(known_distance_table)
    show(known_summary)                                                        # compare with the document's table in §2 p.2
    show(pd.DataFrame(symmetry_results).T)
    plotting.plot_known_spacings(known_distance_table)

    # --- 6. Stage 1: calibration by FFT (calibration.py) ---
    show(calibration.calibrate(train_set, geometry_check))

    # --- 6b. Set A, the simple imaging model (simple_model.py) ---
    simple_model.derive_simple_model_ranges(train_set, check_ids)              # probe width and In/Se ratio from the training images
    set_a_parts = simple_model.build_set_a(train_set, test_set, train_ids, validation_ids, test_ids)
    eval_sets = {"A": scoring.make_eval_set("A", set_a_parts["set_a"]), "B": scoring.make_eval_set("B", test_set)}
    show(simple_model.compare_appearance(set_a_parts["set_a"], test_set, test_ids[:40]))   # width, ratio and noise should overlap
    plotting.plot_set_a_example(set_a_parts["set_a"], test_set, test_ids[0])

    # --- 7. Stage 2: Atomap and Atomap + mpfit (atomap_finder.py) ---
    demo_image_id = train_ids[0]                                               # a training image: test images stay unseen until the settings are locked
    demo_image, demo_pixel_size_A = train_set["images"][demo_image_id].astype(float), train_set["info"].pixel_size_A[demo_image_id]
    demo_smoothed = atomap_finder.smooth_image(demo_image)
    demo_peaks_xy = atomap_finder.find_peaks(demo_smoothed, demo_pixel_size_A)
    demo_com_xy = atomap_finder.refine_center_of_mass(demo_image, demo_peaks_xy)
    demo_fitted_xy, _, demo_suspect, _ = atomap_finder.refine_gaussian(demo_image, demo_com_xy)
    plotting.plot_atomap_steps(demo_image, demo_smoothed, demo_peaks_xy, demo_com_xy, demo_fitted_xy, demo_suspect)
    atomap_finder.search_starting_settings(train_set, train_ids[:40], geometry_check)
    atomap_finder.run_rule_based_fits(eval_sets, test_ids, run_name)          # locks the settings first
    for eval_set in eval_sets.values():
        scoring.add_known_geometry(eval_set, test_ids)                         # used only for scoring
    scoring.checkpoint_2(eval_sets, test_ids)

    # --- 8. Stage 3: distances from the Atomap positions, set B (distances.py) ---
    set_b, example_image_id = eval_sets["B"], test_ids[0]
    walkthrough_method = RULE_BASED_NAME[SETTINGS["GAUSSIAN_FIT_METHOD"] if SETTINGS["GAUSSIAN_FIT_METHOD"] in SETTINGS["RULE_BASED_FITS"] else SETTINGS["RULE_BASED_FITS"][0]]
    walk = distances.walkthrough(set_b, walkthrough_method, example_image_id)
    distances.print_walkthrough(walk, walkthrough_method, example_image_id)
    plotting.plot_walkthrough(walk, walkthrough_method)
    print(f"CHECKPOINT 3: mean distance and spread from {walkthrough_method}, set B. The out-of-plane row mixes four spacings; line to line and Level 3 separate them.")
    show(plotting.maps_and_histograms(set_b, walkthrough_method, example_image_id, test_ids, run_name))
    show(plotting.line_maps_and_histograms(set_b, walkthrough_method, example_image_id, test_ids, run_name))

    # --- 9. Stage 5: the U-Net (unet.py) ---
    models = {}
    if not skip_unet:
        from in2se3 import unet                                                # PyTorch and AtomAI are imported only here
        if SETTINGS["UNET_TRAIN_ON"] == "simple model":                       # [Doc §5 p.5 "U-Net training data"]
            unet_train_set, unet_train_ids, unet_validation_ids, training_tag = (set_a_parts["sim_train_set"], set_a_parts["sim_train_ids"],
                                                                                 set_a_parts["sim_validation_ids"], "setA")
        else:                                                                  # the v4 way, for comparison
            unet_train_set, unet_train_ids, unet_validation_ids, training_tag = train_set, train_ids, validation_ids, "dataset"
        arrays = unet.training_arrays(unet_train_set, unet_train_ids, unet_validation_ids)
        plotting.plot_training_labels(arrays, unet_train_ids)
        models = unet.train_unets(arrays, run_name, training_tag, retrain)
        unet_name = f"U-Net {SETTINGS['SEEDS'][0]}"                            # the first network, used in the walkthrough
        plotting.plot_unet_prediction(set_b["data"]["images"][example_image_id],
                                      unet.predict_probabilities(models[unet_name], set_b["data"]["images"][example_image_id]))
        unet.run_unets_on_sets(models, eval_sets, test_ids, run_name, training_tag)
        if SETTINGS["UNET_CHECK_ON_DATASET"] and SETTINGS["UNET_TRAIN_ON"] == "simple model":   # the check: same network, set-B-style training images
            check_arrays = unet.training_arrays(train_set, train_ids, validation_ids)
            check_models = unet.train_unets(check_arrays, run_name, "dataset", retrain, seeds=SETTINGS["UNET_CHECK_SEEDS"], name="U-Net B-trained {seed}")
            unet.run_unets_on_sets(check_models, eval_sets, test_ids, run_name, "dataset", training_like_set="B")
            models.update(check_models)
        show(plotting.maps_and_histograms(set_b, unet_name, example_image_id, test_ids, run_name))
        walk_unet = distances.walkthrough(set_b, unet_name, example_image_id)   # 9.7-9.11: the same steps on the U-Net's positions
        distances.print_walkthrough(walk_unet, unet_name, example_image_id)
        plotting.plot_walkthrough(walk_unet, unet_name)

    # --- 10. Compare the methods on sets A and B (scoring.py) ---
    methods = scoring.check_results(eval_sets, test_ids)                       # "atomap", "atomap + mpfit", then every U-Net
    gap_table, gap_histograms = distances.gap_summary(set_b, methods, test_ids)
    show(gap_table); plotting.plot_gap_histograms(gap_histograms)
    results = dict(level1=scoring.level1_table(eval_sets, methods, test_ids, run_name))
    show(results["level1"])
    results["gap_checks"] = scoring.gap_check_table(eval_sets, methods, test_ids, run_name)
    show(results["gap_checks"])
    errors = scoring.collect_errors(eval_sets, methods, test_ids)
    results["level2"] = scoring.level2_table(errors, methods, run_name)
    show(results["level2"]); plotting.plot_level2(errors["position"], methods, run_name)
    results["level3"] = scoring.level3_table(errors, methods, results["level1"], run_name)
    show(results["level3"])
    results["level3_lines"], line_bias = scoring.line_vs_atom_table(errors, methods, run_name)
    show(results["level3_lines"]); show(line_bias)
    results["sides"] = scoring.sides_table(errors, methods, run_name)
    show(results["sides"])
    results["a_to_b"] = scoring.a_to_b_table(errors, methods, results["level1"], run_name)
    show(results["a_to_b"])
    plotting.plot_thickness(errors["position"], methods, run_name)
    results["thickness"], results["noise"] = scoring.thickness_tables(errors, methods, set_b, test_ids, run_name)
    show(results["thickness"]); show(results["noise"])
    results["comparison"], plot_table = scoring.comparison_table(errors, methods, results["level1"], tuple(eval_sets), run_name)
    show(results["comparison"]); plotting.plot_comparison(plot_table, methods, tuple(eval_sets), run_name)
    scoring.print_answers(errors, methods, results["gap_checks"], results["a_to_b"], len(models), symmetry_results, quick_test)
    results["errors"] = errors
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True, help="the dataset zip or unzipped folder (DATA_PATH)")
    parser.add_argument("--quick-test", action="store_true", help="a short trial with few images. NOT for results")
    parser.add_argument("--retrain", action="store_true", help="ignore saved U-Net weights and train again")
    parser.add_argument("--skip-unet", action="store_true", help="score only Atomap and Atomap + mpfit")
    options = parser.parse_args()
    main(options.data, options.quick_test, options.retrain, options.skip_unet)
