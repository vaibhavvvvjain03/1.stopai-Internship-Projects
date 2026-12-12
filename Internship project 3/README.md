# Project 3: Global Monuments & Landmarks Recognition (VGG19)

Transfer learning classifier built with **VGG19** to recognize **35 iconic global and Indian monuments** across **7,512 images**.

## Architecture & Pipeline
- **Dataset:** `7,512` images across `35` monument classes (`6,023` training / `1,489` validation via `80/20` split)
- **Augmentation:** `224 × 224 × 3`, `vgg19.preprocess_input`, `rotation_range=20`, `width_shift_range=0.2`, `height_shift_range=0.2`, `horizontal_flip=True`
- **Model:** Frozen `VGG19(include_top=False, weights='imagenet')` → `GlobalAveragePooling2D()` → `Dense(512, relu)` → `Dropout(0.3)` → `Dense(35, softmax)`
- **Training:** `Adam(lr=0.0005)` + `EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True)` for `15` epochs
- **Best Performance (Epoch 12):**
  - Validation Accuracy: **93.08%** (`val_loss: 0.3001`)
  - Final Training Accuracy: **95.53%**

## Sample Output
![Live Internet Taj Mahal Prediction](../assets/project3/internet_tajmahal_demo.png)

## Local Setup to Re-Train
Place the monument class folders under `./Landmarks/images/train/` within this directory and execute [`project 3.ipynb`](./project%203.ipynb).
