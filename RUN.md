# Signo · Short run guide

Use the [single notebook](Signo.ipynb) to view the saved figures and results. Its default mode replays the recorded experiment. The two routes below run the actual tests against the versioned checkpoints.

## 1. CI configuration

The [GitHub Actions workflow](.github/workflows/release.yml) runs on pushes, pull requests and manual dispatch. On GitHub, open **Actions → Signo robustness → Run workflow**, select **main** and run it. The Linux runner installs Python 3.12 CPU dependencies from [requirements.txt](requirements.txt), downloads the pinned GTSRB archive, verifies SHA-256 and prepares the splits. No account key is required for the public dataset.

Open the run summary for both models and download **evaluation** for the report, charts, JSON and policy. An input or unit-test error stops scoring. A completed evaluation writes evidence even when the release fails. Only a successful main run outside a pull request creates the app package. See [a passing run](https://github.com/BHAGATBHAGYASHREE/Signo/actions/runs/49384760671) and [a historical baseline rejection](https://github.com/BHAGATBHAGYASHREE/Signo/actions/runs/49382365089).

## 2. Test suite

Use a fresh checkout on macOS or Linux. Place the extracted GTSRB folder named `archive (8)` next to `data.py` with Train.csv, Test.csv, Train/ and Test/ inside. Alternatively set `GTSRB` to that folder's absolute path. Run from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data.py
python -m unittest -v
python -u evaluate.py test
```

The [data checks](data.py) verify 43 classes, image dimensions, track separation and duplicate handling. The [unit suite](test_signo.py) checks input and output shape, uploads, drift, checkpoint identity, notebook consistency and release boundaries. The [evaluator](evaluate.py) defines transformation levels and scores the held-out split. Training is unnecessary.

The [frozen policy](models/policy.json) contains the selected model, hashes and per-condition minimums. An exit status of 0 approves the selected candidate. A score below any minimum returns 1. To demonstrate rejection in a disposable checkout, run `python evaluate.py test baseline`. This intentionally returns 1 for the supplied baseline and replaces the report. Run `python evaluate.py test` again to restore the selected-candidate report. Keep the original policy fixed during evaluation.

## 3. Inspect the evidence

Open [the dashboard and interpretation](reports/evaluation.md#degradation-dashboard) and [the evaluation report](reports/evaluation.md). The table records accuracy and the decision for every test level. The [raw results](reports/test.json) contain unrounded scores and are refreshed on each evaluation. The [submission reference](reports/submission.json) preserves the original notebook scores. The Python 3.12 repeat run matched the clean accuracy and all gate decisions. Rotation and scale results differed by up to 0.20 percentage points from the archived experiment. Use the run-specific report for exact CI values. The [method notes](METHOD.md) document the design choices used to generate the report.
