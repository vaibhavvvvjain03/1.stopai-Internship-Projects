# Project 1: Face Mask Detection & Bounding-Box Localization

Dual-head Convolutional Neural Network built with TensorFlow/Keras to simultaneously classify mask usage (`No Mask`, `Mask`, `Incorrect`) and regress face bounding-box coordinates `[ymin, xmin, ymax, xmax]`.

## Architecture & Pipeline
- **Dataset:** `853` images & Pascal VOC `.xml` annotations (`80%` train / `20%` validation split)
- **Preprocessing:** Grayscale conversion (`75 × 75 × 1`), `[0, 1]` normalization, `tf.data.Dataset` with batch size `32`
- **Model (`426,638` params):**
  - 3× `Conv2D(16 → 32 → 64, kernel_size=3, relu)` + `AveragePooling2D((2, 2))`
  - `Flatten` → `Dense(128, relu)`
  - Classification head: `Dense(10, softmax)` (`categorical_crossentropy`)
  - Bounding-box head: `Dense(4)` (`mse`)
- **Results (10 Epochs):**
  - Validation Classification Accuracy: **85.38%**
  - Validation Bounding-Box MSE Loss: **0.0405**
- **Saved Artifact:** [`face_mask_detector.h5`](./face_mask_detector.h5) (`4.94 MB`)

## Sample Output
![Local Mask Detection Demo](../assets/project1/local_mask_detection.png)

## Local Setup to Re-Train
Extract `archive.zip` (Face Mask Detection Pascal VOC dataset) so that `images/` and `annotations/` sit inside this folder, then run [`project 1.ipynb`](./project%201.ipynb).
