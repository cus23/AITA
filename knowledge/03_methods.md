# Two-stage Baseline
Stage one finds the polygon of every module (for example, with YOLO segmentation). Stage two crops each module and classifies it as normal or abnormal.
There are many modules, so stage one is easy to learn. Abnormal modules are rare, and this design lets you handle the imbalance separately.

# Hotspot Classification
Use brightness statistics of the module (mean, maximum, high percentiles) and their difference or z-score against other modules in the same image as features, or train a CNN on crops.

# Crack Classification
Cracks are thin and there are few independent samples (the same module is photographed repeatedly), so overfitting is easy. Downscaling removes detail; compare several crop resolutions.

# Handling Class Imbalance
Options include class weights, oversampling, focal loss, data augmentation and synthetic data. Do not oversample the validation or test set.

# Choosing a Threshold
Scan thresholds with the official formula on a validation set split by group, and plot how precision and recall change.
Each extra box increases the precision denominator. It raises F1 only if it is likely enough to be correct. Do not use the Public leaderboard as a validation set.

# Data Augmentation
Apply flips, rotations and scaling to the image and its polygons together. Color augmentation suits EO; do not apply it directly to IR.

# Pseudo Labeling
Retrain on high-confidence predictions for unlabeled data. The risk is that the model reinforces its own mistakes (confirmation bias), so confirm the effect on a validation set.

# Reason Generation
Write a short cause in Traditional Chinese, following the wording of the training reasons. You can generate it with a VLM, fill a template after classification, or choose from training reasons.
Unrelated content usually lowers BERTScore. Use the bert-score package to estimate it on the validation set.

# Debugging
When a score is abnormally low, check in order: are the coordinates in pixels, are x and y swapped, are EO and IR swapped, does the box cover the whole module, and is one module submitted twice?
Draw predictions on the image to find pipeline errors, but never edit test predictions by hand.

# Review
For every submission, record what changed, the validation score and each Public column. Change one variable at a time so you know the cause.
A large gap between Public and Private may come from overfitting to Public, leakage in the validation split, or a scene difference between training and test data.
