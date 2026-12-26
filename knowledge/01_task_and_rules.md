# Task Overview
AI CUP 2026: solar panel defect detection and root cause analysis, combining few-shot learning, data generation and multimodal vision-language models (VLM).
The input is visible (EO, called RGB on the rules page) and thermal infrared (IR) images of solar panels.
The output is a polygon and a class for every module in each image. Abnormal modules also need a root-cause description, `reason`, in Chinese.
This is per-module instance detection plus text. It is not semantic segmentation that only outputs a class per pixel.

# Timeline
The training set opened on 2026/09/16 and the test set on 09/30. Registration was extended to 11/30. Submissions closed on 2026/12/04 at 23:59:59.
The Private Leaderboard was announced on 12/09. Reports and code were due by 2026/12/17 23:59 (notified, qualifying teams only).
Final rankings are announced on 2027/01/13. The official announcements take precedence.

# Evaluation Metric
Total score = 0.7 x F1_TIoU (localization) + 0.3 x F1_TEXT (root-cause text), from 0 to 1. The official baseline is 0.6523.
The leaderboard shows five columns: F1_TIoU, F1_TEXT, TIoU_solar_panel, TIoU_hotspot and TIoU_crack.

# How F1_TIoU Is Computed
F1 is computed separately for solar_panel, hotspot and crack, then averaged. There are few cracks, but they strongly affect the score: each class is one third of the localization score, about 0.233 of the total. crack matters as much as solar_panel.
The unit is an object (polygon), not a pixel. Partial credit depends on the overlap between the prediction and the ground truth (GT).
The recall denominator is the number of GT objects in the whole subset. The precision denominator is the number of predictions in the whole subset.
There is no confidence field: every submitted box counts in the denominator. Extra and duplicate boxes score 0 but still count, so thresholds matter.

# F1_TEXT and BERTScore
Only matched abnormal boxes get a text score: same image, same class, IoU >= 0.5, one to one. solar_panel is not included.
A sentence score is the highest BERTScore F1 between `reason` and the hidden Traditional Chinese references (bert-base-chinese, layer 8, rescaled).
Scores are averaged within each cause category, then combined with a harmonic mean to give raw. F1_TEXT = (raw - 0.30) / 0.40, clipped to 0 to 1.

# Why F1_TEXT Can Be 0
No abnormal box was matched; or one cause category has no matched GT at all; or one category average is <= 0 (for example, an English or empty reason); or raw <= 0.30.
A TIoU above 0 does not mean a match, because matching requires IoU >= 0.5.

# Submission Format
A single JSON file, UTF-8 without BOM. Keys are test image paths, such as test/EO/image/test_001.jpg, and must be identical to test_images.csv.
Each value is an array of objects with `label` (solar_panel / hotspot / crack, lowercase) and `points` ([x, y] pixel coordinates, origin at the top left, 2 to 100 points).
hotspot and crack also need `reason` (Chinese, at most 500 characters). Two points mean a diagonal rectangle. Use an empty array when nothing is detected.
Before uploading, run: python make_submission.py --check my_submission.json. Passing only means the format is valid, not that the score is high.

# Submission Limit and Ranking
Each team can upload at most 3 times per calendar day. The final ranking uses the Private score of the LAST valid submission before the deadline, not the best one.
Public scores are only a reference during the competition. Repeatedly tuning to the Public leaderboard can lower the Private score.

# Rules
Teams have 1 to 5 members. Multiple accounts are not allowed, and neither is privately sharing code or model weights between teams.
External data and pretrained models are allowed, but the final report must state their name, source, license and purpose.
Test data and predictions must not be manually labeled, edited, corrected or adjusted. Submissions must be produced automatically by your own model.
The code must run and reproduce the result. The course also states that AI may help with learning and debugging, but predictions must come from your own model.
