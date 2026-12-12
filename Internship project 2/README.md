# Project 2: Multi-Class Pet Breed Classifier (ResNet50)

Fine-grained image classification across **37 dog and cat breeds** using **ResNet50** ImageNet transfer learning on **14,780 images**.

## Architecture & Pipeline
- **Dataset:** `14,780` `.jpg`/`.jpeg` images across `37` classes (`12` cat breeds, `25` dog breeds)
- **Split:** `60%` Train (`8,868`) / `20%` Validation (`2,956`) / `20%` Test (`2,956`)
- **Augmentation:** `224 × 224 × 3`, `resnet50.preprocess_input`, `horizontal_flip=True`, `rotation_range=20`
- **Model:** Frozen `ResNet50(include_top=False, pooling='avg', weights='imagenet')` → `Dropout(0.2)` → `Dense(37, softmax)`
- **Training:** `Adam(lr=0.001)` + `EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)`
- **Best Performance (Epoch 10 restored):**
  - Validation Accuracy: **95.81%** (`val_loss: 0.1512`)
  - Training Accuracy: **97.85%**

## Sample Output
![Live Internet Beagle Prediction](../assets/project2/internet_beagle_demo.png)

## Local Setup to Re-Train
Place the 37-breed pet images inside `./images/` within this directory and execute [`project 2.ipynb`](./project%202.ipynb).
