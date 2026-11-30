# Reproduction

## Inspect the saved results first

Only Python's standard library is needed:

```powershell
python scripts/report_results.py
```

This reads the two saved experiment reports, checks coordinate metric consistency and disjoint location splits, and prints a comparison. It does not load a model or reproduce predictions.

## Python experiments

Use a separate environment. Install a PyTorch build suitable for your machine, then install `requirements.txt`. Dependency versions are not locked because the complete original environment has not been exported; a fresh-install reproduction is still pending. The original rendering notes report Mitsuba 3.8.0 / mitransient 1.3.0, but this is not a verified lock file.

Keep the repository layout: `render_new`, `denali-main` and `chrono-main` are siblings; the dataset tools and labels live in `render_new/data/my-data`. Training imports the DENALI benchmark source subset; rendering imports the custom scene helpers under `chrono-main/src/demos/vehicle/crossroads`.

The full dataset and pretrained weights are not bundled. For the saved 36,000-sample experiment, restore the author's generated data to `render_new/data/my-data/data`, or pass `--data-dir` to the training command. `render_new/data/my-data/assets/bike_positions.json` contains the 100 position labels. Generating the full dataset requires CUDA rendering and can be expensive; use `python render_new/data/my-data/generate_dataset.py --help` to inspect available controls first.

For fine-tuning, obtain a trusted DENALI `reg_1dcnn.pth` checkpoint from the upstream project or your own previous run, then pass its path:

```powershell
python render_new/finetune_my_data_denali0917.py --init-ckpt PATH_TO_CHECKPOINT --out-dir outputs/finetune
```

For direct transfer:

```powershell
python render_new/eval_pretrained_on_mydata.py --init-ckpt PATH_TO_CHECKPOINT --out outputs/zero_shot/metrics.json
```

Checkpoint loading follows the original experiment's PyTorch loading method. Only use weights from a trusted source. Different dependency versions, hardware and random effects can change numerical results. The saved reports are historical evidence, not a promise of identical rerun values.

## Chrono scene

Install Chrono with Vehicle and Irrlicht. The root CMake file uses Chrono's external-project integration pattern, replacing the previous incomplete upstream root build:

```powershell
cmake -S . -B build -DChrono_DIR=PATH_TO_CHRONO_CONFIG_DIRECTORY
cmake --build build --config Release
```

The target is `demo_VEH_Crossroads`. Vehicle resources must be available from the linked Chrono installation. This external build has not yet been compiled in a clean environment. The original in-tree scene was copied without changing physics or algorithm behavior.

## Data and results scope

`render_new/data/denali0917/` contains JSON reports, training histories and location splits only. Machine-specific workspace prefixes were removed from metadata paths; metric values were preserved. No captured data, full dataset, checkpoint, DOCX report or unrelated local project was uploaded.

Light conditions in the main dataset are post-processing approximations, not independent lighting renders. Three Poisson repeats share a clean rendered signal. The 30 object identifiers encode yaw/reflective configurations, not 30 semantic classes. The train/validation/test grouping holds out locations within one scene; it does not demonstrate generalization to a new scene or real hardware.

The local `render_new/data/denali0917/` directory is a training-output directory (checkpoint, reports and sample-index lists). The histogram arrays are stored under `render_new/data/my-data/data/*_NLOSdata/spad_histogram/*.npy`. A raw file stores three repeats; the loader expands these into individual inputs.
