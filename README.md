<div align="center">

# 🤖 1Stop.ai — Artificial Intelligence Internship Projects

### *3-Month Artificial Intelligence Course & Project-Based Internship (`1Stop.ai` / Personifwy)*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![1Stop.ai](https://img.shields.io/badge/1Stop.ai-AI%20Internship-FF6B00?style=for-the-badge)](https://1stop.ai/)

**Three end-to-end Computer Vision & Deep Learning systems built during my 3-month Artificial Intelligence internship with 1Stop (`1Stop.ai` / Personifwy) — progressing from a custom dual-head CNN to ImageNet transfer learning (`ResNet50` & `VGG19`) across 23,000+ images.**

[Projects at a Glance](#-projects-at-a-glance) •
[Project 1: Face Mask Detection](#-project-1-face-mask-detection--bounding-box-localization) •
[Project 2: Pet Breed Classifier](#-project-2-multi-class-pet-breed-classifier-resnet50) •
[Project 3: Global Monuments](#-project-3-global-monuments--landmarks-recognition-vgg19) •
[Certificates](#-certificates--credentials) •
[Setup](#-getting-started)

</div>

---

## 🎯 Program Progression

Over the 3-month Artificial Intelligence training and project-based internship at **1Stop (`1Stop.ai` / Personifwy)**, each project scaled up in dataset size, model architecture, and evaluation rigor:

```
Project 1: Custom Dual-Head CNN         ──▶  Multi-task learning (Class + Bounding Box) on Pascal VOC XMLs
Project 2: ResNet50 Transfer Learning   ──▶  Fine-grained 37-class classification on 14,780 pet images (95.81% val acc)
Project 3: VGG19 Transfer Learning      ──▶  Imbalanced 35-class architectural recognition on 7,512 monument images (93.08% val acc)
```

---

## 📊 Projects at a Glance

| # | Project | Task Type | Dataset | Architecture | Input Shape | Best Val Accuracy | Extras |
|:-:|:---|:---|:---|:---|:---:|:---:|:---|
| **01** | [**Face Mask Detection**](./Internship%20project%201/) | Multi-Task Classification + Bounding-Box Regression | `853` images & XML annotations (`3` mask states) | Custom 3-Block CNN + Dual Heads (`426,638` params) | `75 × 75 × 1` | **85.38%** | Custom IoU metric + Saved [`.h5` model](./Internship%20project%201/face_mask_detector.h5) (`4.94 MB`) |
| **02** | [**Pet Breed Classifier**](./Internship%20project%202/) | Fine-Grained Multi-Class Classification | `14,780` images (`37` dog & cat breeds) | **ResNet50** (ImageNet) + `Dropout(0.2)` + Softmax | `224 × 224 × 3` | **95.81%** | 60/20/20 split, EarlyStopping, Top-3 Confidence + Live URL Tester |
| **03** | [**Global Monuments AI**](./Internship%20project%203/) | Architectural & Heritage Classification | `7,512` images (`35` global & Indian monuments) | **VGG19** (ImageNet) + `GAP` + `Dense(512)` + `Dropout(0.3)` | `224 × 224 × 3` | **93.08%** | Spatial augmentations, 35×35 Confusion Matrix + Live URL Tester |

---

## 😷 Project 1: Face Mask Detection & Bounding-Box Localization

> **Notebook:** [`Internship project 1/project 1.ipynb`](./Internship%20project%201/project%201.ipynb) &nbsp;|&nbsp; **Saved Model:** [`face_mask_detector.h5`](./Internship%20project%201/face_mask_detector.h5) (`4.94 MB`) &nbsp;|&nbsp; **Details:** [Project 1 README](./Internship%20project%201/README.md)

A custom **dual-head Convolutional Neural Network** built from scratch in TensorFlow/Keras that simultaneously predicts **mask compliance** (`No Mask`, `Mask`, `Incorrect`) and regresses normalized **face bounding-box coordinates** `[ymin, xmin, ymax, xmax]`.

### ✨ Highlights & Pipeline
- **Pascal VOC XML Ingestion:** Custom parser using `xml.etree.ElementTree` + `OpenCV` handling `853` images and `.xml` annotations, normalizing bounding boxes relative to original image dimensions (`80/20` train/val split).
- **Dual-Output Architecture (`426,638` trainable parameters):**
  - *Feature Extractor:* `3 × [Conv2D(16 → 32 → 64, 3×3, ReLU) + AveragePooling2D(2×2)]`
  - *Shared Dense Trunk:* `Flatten(3136) → Dense(128, ReLU)`
  - *Head 1 (`classification`):* `Dense(10, softmax)` optimized with `categorical_crossentropy`
  - *Head 2 (`bounding_box`):* `Dense(4)` optimized with `mse` + custom `intersection_over_union()` metric
- **Hybrid Inference:** Real-time prediction helper supporting both random local dataset images and live internet image URLs via `requests` + `PIL`.

### 📸 Visual Results

<table>
  <tr>
    <td align="center" width="38%">
      <img src="./assets/project1/local_mask_detection.png" alt="Project 1 Mask Detection Demo" height="290"/>
      <br/><sub><b>Bounding-Box &amp; Mask Inference</b> on <code>maksssksksss852.png</code></sub>
    </td>
    <td align="center" width="62%">
      <img src="./assets/project1/training_curves.png" alt="Project 1 Training Curves" height="290"/>
      <br/><sub><b>10-Epoch Training Curves:</b> Val Acc <code>85.38%</code> &amp; Box MSE <code>0.0405</code></sub>
    </td>
  </tr>
</table>

<details>
<summary><b>🔍 View Validation Batch Grid, Confusion Matrix &amp; Engineering Notes</b></summary>
<br/>

<table>
  <tr>
    <td align="center" width="60%">
      <img src="./assets/project1/val_predictions_grid.png" alt="Validation Batch Grid"/>
      <br/><sub>Validation Batch Bounding-Box Predictions</sub>
    </td>
    <td align="center" width="40%">
      <img src="./assets/project1/confusion_matrix.png" alt="Project 1 Confusion Matrix"/>
      <br/><sub>Validation Confusion Matrix</sub>
    </td>
  </tr>
</table>

- **Engineering Observation:** In the validation split (`171` images), class distribution is heavily skewed (`146` `with_mask` vs. `25` `without_mask` for primary objects), causing the lightweight CNN trained for `10` epochs to favor the majority `Mask` class. Future iterations can address this with class weighting / Focal Loss, multi-object anchor detection (YOLO/SSD), and RGB transfer learning.

</details>

---

## 🐾 Project 2: Multi-Class Pet Breed Classifier (`ResNet50`)

> **Notebook:** [`Internship project 2/project 2.ipynb`](./Internship%20project%202/project%202.ipynb) &nbsp;|&nbsp; **Details:** [Project 2 README](./Internship%20project%202/README.md)

A fine-grained image classification pipeline distinguishing **37 dog and cat breeds** across **14,780 images** using **ResNet50** transfer learning, achieving **95.81% validation accuracy** with strong generalization thanks to `EarlyStopping` and augmentation.

### ✨ Highlights & Pipeline
- **Automated Label Parsing & Split:** Dynamically extracts breed labels from filenames via `glob` + `pandas`, splitting cleanly into **60% Train (`8,868`) / 20% Val (`2,956`) / 20% Test (`2,956`)**.
- **Data Augmentation:** `ImageDataGenerator` with `resnet50.preprocess_input`, `horizontal_flip=True`, and `rotation_range=20` on `224 × 224` RGB inputs.
- **Transfer Learning Backbone:** Frozen **ResNet50** (`weights='imagenet'`, `include_top=False`, `pooling='avg'`) → `Dropout(0.2)` → `Dense(37, softmax)`.
- **Smart Training Control:** `Adam(lr=0.001)` + `EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)` — automatically halted at Epoch 13 and restored **Epoch 10** best weights (`val_accuracy: 95.81%`, `val_loss: 0.1512`).

### 📸 Visual Results

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/project2/internet_beagle_demo.png" alt="Live Internet Beagle Prediction" height="260"/>
      <br/><sub><b>Live Internet Tester:</b> Real-world Unsplash photo classified as <b>Beagle</b> (~99% confidence)</sub>
    </td>
    <td align="center" width="50%">
      <img src="./assets/project2/training_curves.png" alt="ResNet50 Training Curves" height="260"/>
      <br/><sub><b>ResNet50 Convergence:</b> Peak Val Accuracy <code>95.81%</code> (Epoch 10)</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>🔍 View Test-Set Top-3 Confidence Breakdown, Class Distribution &amp; 37×37 Confusion Matrix</b></summary>
<br/>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/project2/test_predictions.png" alt="Sample Test Predictions"/>
      <br/><sub>Test Set Top-3 Probability Breakdown (Persian, Basset Hound, Newfoundland)</sub>
    </td>
    <td align="center" width="50%">
      <img src="./assets/project2/confusion_matrix.png" alt="37x37 Pet Confusion Matrix"/>
      <br/><sub>37×37 Test-Set Confusion Matrix (<code>2,956</code> samples)</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="./assets/project2/class_distribution.png" alt="Pet Breed Class Distribution" width="95%"/>
  <br/><sub>Exploratory Data Analysis: Near-uniform ~400 images per breed across all 37 classes</sub>
</p>

</details>

---

## 🏛️ Project 3: Global Monuments & Landmarks Recognition (`VGG19`)

> **Notebook:** [`Internship project 3/project 3.ipynb`](./Internship%20project%203/project%203.ipynb) &nbsp;|&nbsp; **Details:** [Project 3 README](./Internship%20project%203/README.md)

An architectural landmark classifier trained on **7,512 images** spanning **35 iconic world & Indian heritage monuments** (Taj Mahal, Eiffel Tower, Roman Colosseum, Pyramids of Giza, Great Wall of China, Machu Picchu, Chichen Itza, Ajanta & Ellora Caves, Sun Temple Konark, Qutub Minar, and more) using **VGG19** transfer learning.

### ✨ Highlights & Pipeline
- **Directory-Streamed Pipeline (`80/20` Split):** `6,023` training images and `1,489` validation images streamed via `flow_from_directory` across `35` monument categories.
- **Robust Spatial Augmentation:** `vgg19.preprocess_input` paired with `rotation_range=20`, `width_shift_range=0.2`, `height_shift_range=0.2`, and `horizontal_flip=True` to handle diverse camera angles and framing.
- **Custom VGG19 Head:** Frozen **VGG19** (`include_top=False`) → `GlobalAveragePooling2D()` → `Dense(512, ReLU)` → `Dropout(0.3)` → `Dense(35, softmax)`.
- **Performance:** Trained for `15` epochs with `Adam(lr=0.0005)` and `EarlyStopping(patience=4)` — reaching **93.08% validation accuracy** (`val_loss: 0.3001`) at Epoch 12 and `95.53%` training accuracy.

### 📸 Visual Results

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/project3/internet_tajmahal_demo.png" alt="Live Internet Taj Mahal Prediction" height="260"/>
      <br/><sub><b>Live Internet Tester:</b> Framed archway photograph accurately predicted as <b>Tajmahal</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="./assets/project3/training_curves.png" alt="VGG19 Training Curves" height="260"/>
      <br/><sub><b>VGG19 Training Curves:</b> Peak Val Accuracy <code>93.08%</code> (Epoch 12)</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>🔍 View Landmark Top-3 Predictions, Dataset Imbalance EDA &amp; 35×35 Confusion Matrix</b></summary>
<br/>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/project3/val_predictions.png" alt="Monument Validation Predictions"/>
      <br/><sub>Validation Predictions: Pyramids of Giza, Great Wall of China, Chichen Itza, Machu Picchu</sub>
    </td>
    <td align="center" width="50%">
      <img src="./assets/project3/confusion_matrix.png" alt="35x35 Monument Confusion Matrix"/>
      <br/><sub>35×35 Validation Confusion Matrix across Global Monuments</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="./assets/project3/class_distribution.png" alt="Monument Class Distribution" width="95%"/>
  <br/><sub>Exploratory Data Analysis: Real-world class distribution across 35 monument categories</sub>
</p>

</details>

---

## 📜 Certificates & Credentials

Official documentation issued by **1Stop (`1Stop.ai` / Personifwy)** & **Kshitij, IIT Kharagpur** for the Artificial Intelligence program and internship (verifiable at `1stop.ai/verify-certificate`):

| Document | Program / Role | Organization | Period / Issue Date | File |
|:---|:---|:---|:---|:---|
| **Certificate of Participation** | Artificial Intelligence | 1Stop × Kshitij, IIT Kharagpur | 01 Dec 2025 – 31 Jan 2026 *(Issued 06 Feb 2026)* | [View PDF](./certificates/Certificate_of_Participation%20-%20Vaibhav_A_Jain.pdf) |
| **Certificate of Project Completion** | Industrial Program on Artificial Intelligence | 1Stop / Personifwy | 01 Dec 2025 – 31 Jan 2026 *(Issued 08 Feb 2026)* | [View PDF](./certificates/Project_Completion_Certificate%20-%20Vaibhav_A_Jain.pdf) |
| **Internship Offer Letter** | Artificial Intelligence Intern (Project-Based) | 1Stop.ai / Personifwy | Joining 01 Feb 2026 *(59 days)* | [View PDF](./certificates/Offer-Letter-69721.pdf) |
| **Internship Certificate** | Artificial Intelligence Internship | 1Stop / Personifwy | 01 Feb 2026 – 01 Apr 2026 | [View PDF](./certificates/Internship_Certificate%20-%20Vaibhav_A_Jain.pdf) |

---

## 🗂️ Repository Structure

```text
1.stopai-Internship-Projects/
├── README.md                              # Repository overview and project showcase
├── requirements.txt                       # Core Python dependencies across all 3 projects
├── .gitignore                             # Excludes multi-GB raw image datasets & archives
├── certificates/                          # Official 1Stop.ai / Personifwy & Kshitij certificates
│   ├── Certificate_of_Participation - Vaibhav_A_Jain.pdf
│   ├── Internship_Certificate - Vaibhav_A_Jain.pdf
│   ├── Offer-Letter-69721.pdf
│   └── Project_Completion_Certificate - Vaibhav_A_Jain.pdf
├── assets/                                # Extracted training plots, confusion matrices & inference demos
│   ├── project1/
│   ├── project2/
│   └── project3/
├── Internship project 1/
│   ├── README.md
│   ├── project 1.ipynb                    # Dual-head Face Mask Detection + Bounding-Box CNN
│   └── face_mask_detector.h5              # Trained Keras model weights (4.94 MB)
├── Internship project 2/
│   ├── README.md
│   └── project 2.ipynb                    # 37-Class Pet Breed Classifier (ResNet50)
└── Internship project 3/
    ├── README.md
    └── project 3.ipynb                    # 35-Class Global Monuments Classifier (VGG19)
```

> **Note on Datasets:** Raw datasets (`~3.64 GB` across 25,000+ images and `archive.zip`) are excluded via `.gitignore` to keep this repository fast and within GitHub limits. Each project's subfolder README documents the expected local folder layout to re-run training.

---

## 🚀 Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/vaibhavvvvjain03/1.stopai-Internship-Projects.git
   cd 1.stopai-Internship-Projects
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run any notebook**
   - Place the corresponding dataset in the project directory (see each project's `README.md`), or load [`face_mask_detector.h5`](./Internship%20project%201/face_mask_detector.h5) directly for Project 1 inference.
   - Launch Jupyter / VS Code and open `project 1.ipynb`, `project 2.ipynb`, or `project 3.ipynb`.

---

## 🛠️ Tech Stack & Key Learnings

- **Deep Learning Frameworks:** TensorFlow 2.x, Keras Functional API, Multi-Output Models, Transfer Learning (`ResNet50`, `VGG19`)
- **Computer Vision & Preprocessing:** OpenCV, Pillow, `tf.data.Dataset`, `ImageDataGenerator`, Pascal VOC `.xml` bounding-box parsing
- **Model Diagnostics & Evaluation:** Custom IoU calculation, Confusion Matrices (`seaborn`), Top-K confidence bar breakdowns, `EarlyStopping`
- **Inference & Serialization:** Saved Keras model weights (`.h5`) and live remote URL inference pipelines (`requests` + `BytesIO`)

---

<div align="center">

**Built by [Vaibhav A Jain](https://github.com/vaibhavvvvjain03)** during the Artificial Intelligence Internship at **1Stop (`1Stop.ai` / Personifwy)**  
⭐ *If you found these computer vision projects helpful, consider giving the repository a star!*

</div>
