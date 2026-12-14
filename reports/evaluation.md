# Signo · Evaluation report

The test measures how much a camera transformation changes top-1 accuracy on cropped German road signs. This is an academic regression test, not an automotive safety certification.

## Held-out GTSRB results

| Model | Role | Checks passed | Pass rate | Fail rate | Decision |
|---|---|---:|---:|---:|---|
| baseline | Comparison | 3/11 | 27.27% | 72.73% | Rejected |
| optimized | Release candidate | 11/11 | 100.00% | 0.00% | Approved |

Only **optimized** determines release eligibility.
Checkpoint SHA-256 `725878292072a2bc70fa616f8a43390a60a4406ec6ff8833cfdca7b4e368f7ea`

| Condition | Minimum | Baseline | Optimized |
|---|---:|---:|---:|
| clean | 96.52% | 98.45% PASS | 98.65% PASS |
| angle_10 | 96.48% | 96.42% FAIL | 98.27% PASS |
| angle_20 | 95.66% | 87.16% FAIL | 96.88% PASS |
| angle_30 | 83.45% | 51.23% FAIL | 86.21% PASS |
| scale_0.7 | 93.42% | 84.19% FAIL | 94.17% PASS |
| scale_0.85 | 96.27% | 96.10% FAIL | 97.57% PASS |
| scale_1.15 | 96.37% | 97.69% PASS | 98.65% PASS |
| scale_1.3 | 96.07% | 92.16% FAIL | 98.26% PASS |
| blur_0.6 | 96.50% | 97.69% PASS | 98.53% PASS |
| blur_1.2 | 95.69% | 91.55% FAIL | 96.82% PASS |
| blur_1.8 | 90.57% | 72.52% FAIL | 90.91% PASS |

## Degradation dashboard

![Accuracy loss in percentage points for rotation, scale and Gaussian blur](degradation.png)

The largest optimized loss occurred at Rotation 30°. Accuracy fell from 98.65% to 86.21%, a decline of 12.43 percentage points. At that level the baseline lost 47.22 points. The smallest margin against a release minimum occurred at Gaussian blur 1.8 px (+0.34 points). Prioritize that condition for additional field testing because even a small regression could change the decision.

The horizontal axes show counterclockwise rotation in degrees, magnification as a factor and Gaussian sigma in pixels at 32 × 32 resolution. The vertical axis shows clean accuracy minus transformed accuracy in percentage points (pp). Zero means no change. Negative values indicate a gain. Lines connect measured points only.

| Condition | Baseline loss (pp) | Optimized loss (pp) | Optimized margin (pp) |
|---|---:|---:|---:|
| Clean | 0.00 | 0.00 | +2.13 |
| Rotation 10° | 2.03 | 0.37 | +1.79 |
| Rotation 20° | 11.29 | 1.77 | +1.22 |
| Rotation 30° | 47.22 | 12.43 | +2.76 |
| Scale 0.7× | 14.25 | 4.48 | +0.75 |
| Scale 0.85× | 2.35 | 1.08 | +1.30 |
| Scale 1.15× | 0.75 | -0.01 | +2.28 |
| Scale 1.3× | 6.28 | 0.39 | +2.19 |
| Gaussian blur 0.6 px | 0.75 | 0.12 | +2.03 |
| Gaussian blur 1.2 px | 6.90 | 1.83 | +1.13 |
| Gaussian blur 1.8 px | 25.92 | 7.73 | +0.34 |

## Design choices

| Decision | Justification |
|---|---|
| GTSRB and 43 classes | Labeled sign crops give a controlled automotive classification task. A full road scene would also need a detector. |
| Split by track within each class | Adjacent photos can show the same sign. Seed 42 reserves about 14% of training tracks while retaining all classes. The recorded split has 33,629 training and 5,580 validation images. |
| Validate inputs before inference | Check CSV counts, paths, decoded dimensions, labels and overlap. Removing eight exact copies from 12,630 test rows leaves 12,622 test records without exact training matches. The score therefore differs in scope from the official full test set. |
| 32 × 32 input and contrast normalization | A small fixed size limits inference cost. Normalized intensity highlights shape under exposure changes. Two color residuals retain sign color because the third is mathematically redundant. |
| CNN with regularization | Convolution preserves spatial patterns. A dense model scored 91.04% on validation versus 98.84% for the baseline CNN. Dropout limits co-adaptation, batch normalization stabilizes training and mild inverse-frequency weights reduce majority-class dominance. |
| Two training recipes | AdamW and cosine decay reduce the update size as training progresses. Compare 0.002 for eight clean epochs with 0.003 for up to 22 augmented epochs. Save the best clean validation checkpoint and stop after six stagnant epochs to limit overfitting. The comparison cannot isolate the effect of one hyperparameter. |
| Augment only training images | Apply random rotation within ±17°, zoom from 0.79× to 1.22× and occasional blur up to 1.25 px. Preserve some clean inputs and test beyond the training range to expose failure modes. |
| One change per test | Rotation at 10°, 20°, 30° models tilt. Scale at 0.70×, 0.85×, 1.15×, 1.30× models changes in distance. Blur at 0.6, 1.2, 1.8 px models lost detail. Replicated edges avoid artificial black borders. Joint effects, perspective and weather remain untested. |
| Score every image | Top-1 accuracy includes uncertain predictions so warnings cannot inflate performance. Report the drop from each model’s own clean score. Compute both models on identical inputs. |
| Select before testing | Equal weight across the 11 validation conditions prevents the clean score alone from deciding the winner. Freeze the model hashes and minimums before scoring test images. |
| Require every minimum | Subtract 3 percentage points from each selected validation score and round to four decimals, with floors of 95% clean and 50% stressed. This project allows up to three additional errors per hundred relative to validation, an engineering tolerance without a safety guarantee. A larger tolerance accepts more errors. A smaller one is more sensitive to track variation. |
| Report pass and failure rates | Divide passed or failed conditions by 11. Equality passes. Even one shortfall blocks a candidate because an average could mask severe degradation. Baseline failures stay visible. Only the chosen release candidate controls exit status. |
| Deliver and monitor | Package only successful main builds to keep unapproved weights out of delivery. Track model version, confidence and brightness drift to identify inputs for labeled review. A drift alert alone cannot establish a model error. |

## Reproduction

Use the repository run guide to regenerate this report. The evaluation artifact includes the frozen policy, full-precision scores and both figures. Minor pixel interpolation differences across platforms can affect rounded scores. The release decision uses unrounded accuracy.
