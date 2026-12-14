# Signo · Recognize. Test. Trust.

Signo is an academic prototype for studying traffic sign classification and robustness in driver assistance research. Small changes to the apparent size, orientation or sharpness of a sign can change a classifier’s decision. This project measures those effects on cropped images. **It is unsuitable for driving decisions or safety-critical deployment.**

## Submission materials

| Deliverable | Files |
|---|---|
| CI configuration | [Workflow](.github/workflows/release.yml) · [Run guide](RUN.md#1-ci-configuration) |
| Test suite | [Tests](test_signo.py) · [Evaluator](evaluate.py) · [Policy](models/policy.json) · [Run guide](RUN.md#2-test-suite) |
| Degradation curves | [Dashboard and interpretation](reports/evaluation.md#degradation-dashboard) |
| Evaluation report | [Scores, gate rates and design rationale](reports/evaluation.md) |

## Start here

Open **Signo.ipynb** to read the complete experiment with saved outputs. The notebook uses the latest completed run (98.65% clean accuracy). The app and CI use the same optimized checkpoint, version `725878292072`. Viewing and running the saved report require no dataset or training. Set retrain = True to run a new experiment with the dataset.

- To try Signo, run `python app.py` in the project environment. The saved model is ready.
- To learn how it works, open `Signo.ipynb` and follow the numbered sections.
- To understand training, read `data.py` for image loading, `net.py` for the CNN and `train.py` for learning. The other files handle the app, evaluation and checks.

## Run the saved model

From this folder on Python 3.12, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [Signo](http://127.0.0.1:5055). The bundled checkpoints and policy work offline after installation. Upload a tight crop of a single German sign or try a sample derived from the supplied GTSRB Meta icons. Positive angles rotate counterclockwise. A scale over 100% zooms in. Blur is Gaussian sigma measured at 32 pixels wide. Confidence change compares the two leading scores in percentage points, even when the labels differ.

The Flask endpoint decodes and orients the image with Pillow, composites transparency on gray and limits the preview to 768 pixels. OpenCV resizes to 32 × 32. Both the browser experiment and benchmark transform the model input at this resolution, using replicated edges. The larger preview illustrates the equivalent transform at display resolution. It can show detail unavailable to the network.

## Reproduce the experiment

Use a fresh copy to preserve the included models and evidence. Keep the supplied `archive (8)` folder beside `data.py`. For Colab, upload `archive (8).zip` in the Files panel and run the notebook. No Meta files are used for training. The equivalent Colab workflow is in Signo.ipynb.

```sh
python data.py
python train.py
python evaluate.py calibrate
python -m unittest -v
python evaluate.py test
```

1. **Data quality** checks record counts, unique paths, successful decoding, image dimensions, class coverage, and cross-partition image duplication. The archive contains 39,209 training rows. Within each class, whole tracks are assigned to validation using seed 42, yielding 33,629 fitting and 5,580 validation images. Eight of 12,630 official test records duplicate training-source pixels and are excluded. The benchmark is therefore not directly interchangeable with the official score.
2. **Feature design** replaces raw BGR with contrast-normalized mean intensity and two independent color differences. The third difference is redundant because the three sum to zero. A variance floor limits noise amplification. Six convolution layers with batch normalization learn edges and shape features. Pooling reduces spatial dimensions to 4 × 4, followed by a 256-unit representation and 43 logits.
3. **Optimization** compares two recipes. Both use AdamW, cosine decay, dropout, mild inverse-frequency weighting and best clean validation checkpointing with six-epoch patience. The baseline starts at 0.002 for up to eight epochs. The second starts at 0.003 for up to 22 epochs with random rotations, zoom and blur. Differences reflect the whole recipe, so the experiment cannot isolate the effect of augmentation. See [epoch history](reports/epochs.jsonl). Seeded runs may differ across accelerators.
4. **Selection** ranks checkpoints by equally weighted mean validation accuracy over clean inputs and ten stress conditions. A grid search minimizes validation cross-entropy for softmax temperature. The fourth percentile of validation cosine similarity to true class centroids sets an unfamiliarity cutoff. Confidence below 80%, insufficient similarity or luminance standard deviation below 6 triggers abstention. These heuristics cannot guarantee rejection. Accuracy counts every top-1 prediction, including abstentions, to avoid inflating performance.
5. **Performance tests** evaluate both frozen checkpoints at identical levels. Each mandatory minimum is the selected validation accuracy minus three percentage points, rounded to four decimals, with minimum floors of 95% clean and 50% stressed. The margin is a preselected tolerance for track and split variation, not a statistical guarantee. Policy values and model SHA-256 hashes are frozen in models/policy.json before test scoring. Configure floors or margin in evaluate.py before calibration. Test data must never be used to loosen thresholds. Pass and failure rates count the 11 conditions equally. A single failed selected-model condition exits nonzero after writing evidence. Baseline failures are diagnostic when the optimized model is selected.

## Validation comparison

Run `python compare.py` after preparing the splits to reproduce the [architecture and channel tests](reports/comparison.json). A dense network with 399,147 parameters achieved 91.04% validation accuracy in eight epochs. The 609,419-parameter baseline CNN reached 98.84% with the same initial rate and epoch budget. The optimized CNN classified 5,553 of 5,580 validation images correctly. Keeping only brightness reduced that count to 5,101. These channel tests measure sensitivity of frozen weights, not the best possible performance after retraining.

## Measured results

The optimized checkpoint from epoch 15 passed 11/11 conditions (100% pass, 0% fail). The baseline from epoch 8 passed 3/11 (27.27% pass, 72.73% fail). The largest gain was at 30° rotation. Strong blur passed by only 0.34 percentage points. Results apply to the duplicate-filtered test population.

| Condition | Optimized validation | Minimum | Baseline test | Optimized test | Optimized drop (pp) |
|---|---:|---:|---:|---:|---:|
| clean | 99.52% | 96.52% | 98.45% | 98.65% | 0.00 |
| angle 10 | 99.48% | 96.48% | 96.42% | 98.27% | 0.37 |
| angle 20 | 98.66% | 95.66% | 87.16% | 96.88% | 1.77 |
| angle 30 | 86.45% | 83.45% | 51.23% | 86.21% | 12.43 |
| scale 0.7 | 96.42% | 93.42% | 84.19% | 94.17% | 4.48 |
| scale 0.85 | 99.27% | 96.27% | 96.10% | 97.57% | 1.08 |
| scale 1.15 | 99.37% | 96.37% | 97.69% | 98.65% | -0.01 |
| scale 1.3 | 99.07% | 96.07% | 92.16% | 98.26% | 0.39 |
| blur 0.6 | 99.50% | 96.50% | 97.69% | 98.53% | 0.12 |
| blur 1.2 | 98.69% | 95.69% | 91.55% | 96.82% | 1.83 |
| blur 1.8 | 93.57% | 90.57% | 72.52% | 90.91% | 7.73 |

![Accuracy by transformation](reports/curves.png)

[Validation results](reports/validation.json) and [test results](reports/test.json) include full precision. The frozen classifier uses temperature 1.25. [App probes](reports/probes.json) used eight Meta icons rotated 5° and encoded at JPEG quality 78. Six accepted predictions were correct. The 30 km/h icon was misclassified as 80 km/h and flagged as uncertain. Roadworks also triggered a warning. Blank and striped controls were rejected. These are synthetic probes.

## Delivery and monitoring

**Earlier single-candidate runs** · [Main passed](https://github.com/BHAGATBHAGYASHREE/Signo/actions/runs/49382364105) and the [baseline branch failed at the release check](https://github.com/BHAGATBHAGYASHREE/Signo/actions/runs/49382365089). The optimized model cleared every minimum. The comparison branch evaluated the baseline against exactly the same policy. A failure stops packaging even when clean accuracy passes.

Data checks ask whether the inputs are complete and independent. Performance checks ask whether the frozen model is accurate enough on those inputs. This distinction matters because removing eight duplicates fixes leakage but does not correct the baseline's 51.23% accuracy at 30° rotation. The 83.45% minimum at that angle follows from 86.45% validation accuracy less the three-point allowance. Equality passes. The unit suite checks a 0.01 percentage point shortfall at each boundary.

The [workflow](.github/workflows/release.yml) retrieves the public GTSRB archive, checks its integrity, prepares all splits and tests the app, drift alert and release gate. It recomputes both models’ held-out scores. Only a passing main branch run packages the app. Download the commit-named artifact from [Actions](https://github.com/BHAGATBHAGYASHREE/Signo/actions) and use the launch commands above. Both branches compare the baseline and optimized scores in the Actions summary. Only the validation-selected checkpoint determines the job outcome. The baseline-demo branch cannot publish an app. Run `python evaluate.py test baseline` locally to reproduce the expected rejection. Preserve the policy throughout CI. Repeated CI evaluation is regression testing. Reserve a fresh independent set for future research claims.

New uploads from the UI append local prediction metadata to monitor.jsonl. The log contains no image bytes. Each worker compares its last 100 original-image brightness values against eight validation bins using total variation distance. After 50 observations, values above 0.25 trigger a warning. This is an operational heuristic. Investigate persistent drift, increases in abstention or labeled errors. Review representative, consented examples, label new tracks and rerun training and gates on a versioned dataset before replacing a model. Retain previous artifacts for rollback.

## Limits and deployment constraints

- Only 43 German classes are represented. Full road scenes need a detector, and unfamiliar signs can receive high scores.
- The transformations approximate in-plane viewpoint changes. They do not establish perspective, nighttime, weather or occlusion invariance. Low-resolution digits can be ambiguous.
- Confidence and brightness drift do not establish correctness. Validation tracks are limited, especially for rare classes.
- Accepts JPG, PNG or WebP up to 12 MB, 16 MP, minimum side 16 px and aspect ratio up to 4:1. Large images need client-side cropping.
- Requires compatible PyTorch CPU wheels and writable local logging storage. Rotate logs and set a retention policy before sustained operation.
- Flask's local server is for demonstration. Network deployment needs a production WSGI server, request limits, transport security and centralized monitoring. No real-time latency or automotive certification has been established.

Future work includes a sign detector, perspective and weather benchmarks, independent out-of-distribution calibration and per-class field testing.

## Course evidence

| Semester VII subject | CO3 | CO4 |
|---|---|---|
| Feature Engineering and MLOps | Architecture and feature comparison, training cost, tracking and packaging | Validation, CI gates, API deployment, monitoring and retraining decisions |
| Applied Data Science and Emerging Technology | Classification, hyperparameter comparison and viewpoint tests | Interpretation of errors, confidence, deployment impact and ethical limitations |

This mapping uses the course topic plans and assignment brief. The notebook contains the experiment, evidence and viva demonstration.
