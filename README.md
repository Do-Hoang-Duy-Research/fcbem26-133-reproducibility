# FCBEM26_133 — Reproducibility materials

Materials accompanying **Recovery Lag in Freight Travel Time Reliability after Adverse Weather and the Limits of Risk-Adaptive Buffering on the Hanoi-Hai Phong Corridor**.

Authors: **Đỗ Hoàng Duy**, **Phạm Thị Lan**, in that order. Corresponding author: Đỗ Hoàng Duy. Software release: 1.0.0.

This repository contains analysis functions, synthetic examples, tests, software requirements, non-identifying aggregate results and five figures. The confidential operational dataset and trip-level predictions are not distributed. Synthetic examples demonstrate execution; they do not regenerate the empirical estimates.

## Quick start

The public examples were tested with Python 3.12.14. Use a dedicated environment and the exact requirements below. Python 3.13.5 was used for the recorded sensitivity analysis; that historical environment is described separately.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-public.txt
bash run_public_tests.sh
python -P code/run_synthetic_demo.py
python -P code/verify_aggregates.py
```

On Windows, activate with `.venv\Scripts\activate`; run the Python commands above and the unittest commands listed in `docs/EXECUTION.md`.

## Contents

| Directory | Contents |
|---|---|
| `code/analysis` | Main explanatory and policy functions |
| `code/sensitivity` | Wild-cluster bootstrap, unpenalized unconditional dummy-variable logit and LPM policy sensitivity |
| `code/run_synthetic_demo.py` | Runnable synthetic examples, including model fitting |
| `code/verify_aggregates.py` | Checks relationships in the published aggregate tables |
| `synthetic_data` | Reproducible generator and small synthetic CSV |
| `tests` | Unit and synthetic integration tests |
| `results/main`, `results/sensitivity` | Frozen, non-identifying aggregate scientific outputs |
| `figures` | Conceptual and quantitative figures |
| `docs`, `environment` | Definitions, methods, execution and environment information |

## What can be checked

Readers can inspect the code, run it on synthetic data, regenerate the three figures supported by the included plotting script, and check consistency between aggregate tables. Reconstructing the empirical sample or independently re-estimating its coefficients requires the confidential operational data, which are unavailable under the current agreement. The aggregate checker does not authenticate the underlying observations or prove empirical validity.

The sensitivity analyses are post hoc checks; they do not replace the main analysis. Some interfaces enforce the study's fixed sample dimensions. The demonstration generates wholly synthetic inputs that satisfy those dimensions and uses fewer bootstrap repetitions for speed. Those synthetic outputs are not empirical findings.

See `docs/METHODS.md`, `docs/RESULT_DEFINITIONS.md`, `docs/DATA_AVAILABILITY.md`, `docs/EXECUTION.md` and `environment/ENVIRONMENT.json`. Cite the accompanying study and this software release using `CITATION.cff`. Rights are described in `LICENSE`; this release does not grant an open-source reuse license.

Verify downloaded file integrity with `sha256sum -c MANIFEST_SHA256.txt`. The manifest detects changes relative to the manifest; it is not a publisher signature.
