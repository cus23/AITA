# Dataset Overview
The training set has 1046 image pairs. Each pair has one EO (visible) and one IR (thermal) image, each with its own JSON annotation.
The test set has 696 pairs, 1392 images in total, without annotations. Everything outside the labeled area is filled with black in both train and test.

# Classes
solar_panel is a normal module. hotspot is an overheated module and appears only in IR. crack is a cracked module and appears only in EO.

# Class Distribution and Imbalance
Training polygons in EO: 29553 solar_panel and 352 crack (in 258 images).
Training polygons in IR: 26257 solar_panel and 444 hotspot (in 428 images).
Abnormal modules are only about 1% to 2%, a severe class imbalance. Accuracy alone means little; look at precision, recall and F1 per class.

# EO and IR Alignment
EO and IR images with the same file name were taken at the same moment, but resolution and viewpoint differ, so pixels are not guaranteed to align.
Each annotation uses the coordinates of its own image. Never apply EO coordinates directly to IR. They are also scored as two separate images.
Stacking RGB and thermal into 4 channels therefore causes misalignment. Align them first, or train one model per modality.

# Polygon Label Format
labelme JSON. Each object in `shapes` has label, points ([x, y] pixel coordinates), shape_type (always polygon) and reason.
The reason of solar_panel is null. Reasons for abnormal modules are short Chinese sentences.

# Labeling Convention
An abnormal label covers the WHOLE module, not just the crack or the hot area. Boxing only the local defect usually gives IoU below 0.5, so it is not matched and its text is not scored.
A module normally has only one class: if it is labeled hotspot or crack, it is not also labeled solar_panel.

# Train / Validation Split
Do not split the validation set randomly (for example, a random 20%), because that leaks data. Split by the `group` column in train_groups.csv. One group is one continuous capture, so its images look very similar.
Putting one group on both sides causes data leakage and inflates the validation score. The test set has no group information.

# Thermal Images
Compute normalization parameters from the training set, not the test set. 200 of the 696 test IR images use pseudo-color, while no training image does. This is a domain shift.
To find hotspots, "hotter than the other modules in the same image" usually transfers across sites better than absolute brightness.
