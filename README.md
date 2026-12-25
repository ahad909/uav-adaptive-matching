# Quality-Aware Adaptive Feature Matching for Robust UAV Image Registration

CS867 Computer Vision · NUST SEECS  
Abdul Ahad

GF-AFM estimates a homography from a sensed UAV image to a reference image. It starts with strong SIFT features. When geometric support is weak, it matches more descriptors and tries enhancements selected from the image's brightness, contrast, sharpness and noise. It returns a matrix or explicitly rejects the alignment.

The repository contains the Python source, frozen settings, tests and experiment instructions. The accompanying course ZIP contains the demonstration images, measured results, report and slides. Read the [report](docs/final_report.md). See also the [method](docs/method.md), [evaluation protocol](docs/protocol.md) and [literature review](docs/literature.md).

## Quick start

Tested on Ubuntu 22.04 with Python 3.10.12. Run these commands from a terminal.

```bash
git clone https://github.com/ahad909/uav-adaptive-matching.git
cd uav-adaptive-matching
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider
```

The tests include a generated image pair with a known translation, a textureless pair that should be rejected, and checks of transform direction. Two dataset checks skip when SUIRD is absent.

## Reproduce the classroom demonstration

Copy the entire `Code/demo_inputs` directory from the extracted submission ZIP to the repository root. It should contain `sensed.png` and `reference.png`. With SUIRD installed as described below, you can instead run `python demo.py --prepare` to reconstruct the images.

```bash
python demo.py
python main.py demo_inputs/sensed.png demo_inputs/reference.png
python main.py demo_inputs/sensed.png demo_inputs/reference.png --exhaustive
```

Open `demo_output/registration.jpg`. Yellow lines show sampled inlier matches. The lower row compares red and cyan overlays before and after alignment. The noisy development example is pair 41. With the study environment, the adaptive run selected denoising after three stages with 11, 21 and 45 supporting matches.

For another pair, replace the two image paths, sensed first. The JSON output gives the attempts and a sensed-to-reference matrix. Exit code 0 indicates a returned transform, 1 indicates a rejected registration with a null matrix, and 2 indicates an input error. Passing the image-only checks does not guarantee accurate registration.

## Check the submitted measurements

Copy the `Code/results` directory from the submission ZIP into the repository root, or run these commands directly inside its extracted `Code` directory. The check reads the original measurements and run manifests. The following two commands regenerate the summary tables and figures.

```bash
python -m experiments.verify
python -m experiments.report
python -m experiments.figures
```

The 35-pair SUIRD v1.0 benchmark was previously examined. The ten new v2.2 pairs were evaluated after freezing the configuration. Balanced success requires at least 90% of positive checkpoints within five pixels, with equal weight for each degradation family and severity. The [protocol](docs/protocol.md) explains the separate synthetic matching-precision experiment.

## Run a fresh benchmark on Linux

Use a fresh clone to keep the supplied results separate. The code uses the native RGB frames in the [SUIRD dataset](https://github.com/yyangynu/SUIRD). Keep the laptop plugged in during timing and run each command in sequence.

```bash
git clone --filter=blob:none --sparse https://github.com/yyangynu/SUIRD.git datasets/SUIRD
git -C datasets/SUIRD sparse-checkout set SUIRD_v1.0 SUIRD_v2.2
git -C datasets/SUIRD checkout --detach 12fd259ee216498c4b8b05edd90a2fc6a5dc856f
mkdir -p results/metrics
python -m experiments.inventory
python -m experiments.tune
python -m experiments.benchmark
python -m experiments.report
python -m experiments.timing
python -m experiments.figures
python -m experiments.verify
```

The inventory and frozen settings are included. Skip inventory generation and tuning to use the supplied configuration directly. An interrupted benchmark can resume by repeating the command with the same environment, code, inputs and settings. The scripts check saved case identities and checksums.

## Source guide

- [main.py](main.py) and [demo.py](demo.py) run the combined matcher and visual demonstration.
- [src/fusion.py](src/fusion.py) implements the retry order, pooling, geometric checks, early stopping and rejection.
- [src/controls.py](src/controls.py) runs fixed methods and the two previous implementations. The second implementation lives in [legacy](legacy).
- [configs](configs) contains the study inventory, scene split and frozen parameters.
- [experiments](experiments) contains the benchmark, analysis and timing programs. Use the commands above for the combined study.
- [tests](tests) covers the registration algorithm, evaluation and command-line interface.
