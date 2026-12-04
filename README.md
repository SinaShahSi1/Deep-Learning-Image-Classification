# Deep Learning Image Classification

A deep learning project focused on image classification using custom Convolutional Neural Networks (CNNs) implemented with TensorFlow and Keras. This project consists of two phases, covering multi-class natural image classification and binary breast histopathology image classification.

Both models are trained from scratch without using pretrained networks or transfer learning. The project explores data preprocessing, augmentation, CNN architecture design, model training, performance evaluation, and visualization techniques.

## Table of Contents

- [Project Overview](#project-overview)
- [Project Phases](#project-phases)
  - [Phase 1: CIFAR-10 Image Classification](#phase-1-cifar-10-image-classification)
  - [Phase 2: Breast Histopathology Image Classification](#phase-2-breast-histopathology-image-classification)
- [Technologies and Libraries](#technologies-and-libraries)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Results Summary](#results-summary)
- [Notes and Limitations](#notes-and-limitations)

---

## Project Overview

The main objective of this project is to investigate how deep learning techniques, particularly Convolutional Neural Networks, can be applied to different image classification problems.

The project is divided into two independent phases:

| Phase | Task | Dataset | Classification Type |
|---|---|---|---|
| Phase 1 | Natural image classification | CIFAR-10 | Multi-class (10 classes) |
| Phase 2 | Breast histopathology image classification | Breast Histopathology Images | Binary (Non-IDC / IDC) |

Each phase includes dataset preparation, preprocessing, data augmentation, CNN architecture implementation, model training, and quantitative evaluation.

---

## Project Phases

### Phase 1: CIFAR-10 Image Classification

**Objective:** Develop a custom deep residual CNN to classify images into the ten categories of the CIFAR-10 dataset.

#### Dataset

CIFAR-10 contains 60,000 color images with a resolution of `32 × 32 × 3`, distributed equally across ten classes:

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, and `truck`.

The original training set is divided into training and validation subsets using stratified sampling.

| Dataset Split | Number of Images |
|---|---:|
| Training | 40,000 |
| Validation | 10,000 |
| Testing | 10,000 |
| **Total** | **60,000** |

#### Preprocessing and Data Augmentation

- Convert images to `float32`.
- Normalize pixel values to the `[0, 1]` range.
- Apply random horizontal flipping.
- Apply random translation to training images.
- Use TensorFlow's `tf.data` pipeline for batching, shuffling, parallel processing, and prefetching.

#### Model Architecture

A custom ResNet-inspired CNN is implemented from scratch.

Main architectural components:

- Initial convolutional layer with 64 filters.
- Three residual stages with 64, 128, and 256 filters.
- Three residual blocks in each stage.
- Batch Normalization and ReLU activations.
- Residual shortcut connections, including projection shortcuts when required.
- Global Average Pooling.
- Dropout regularization.
- A final Dense layer with 10 output units and Softmax activation.

The baseline model contains **4,334,026 parameters**.

#### Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow 2.10.0 / Keras |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Loss Function | Sparse Categorical Cross-Entropy |
| Batch Size | 128 |
| Maximum Epochs | 100 |
| L2 Regularization | 0.0001 |
| Dropout | 0.30 |

The training process uses `ModelCheckpoint`, `ReduceLROnPlateau`, and `EarlyStopping` to save the best model, adjust the learning rate, and reduce unnecessary training.

#### Regularization Experiment

A second model is trained using stronger regularization to investigate its effect on overfitting.

| Configuration | Baseline | Regularized |
|---|---:|---:|
| L2 Regularization | 0.0001 | 0.0002 |
| Dropout | 0.30 | 0.45 |
| Test Accuracy | **90.42%** | 90.00% |
| Test Loss | 0.6243 | **0.6104** |

The baseline model is selected because it achieves higher validation and test accuracy.

#### Evaluation and Results

The selected baseline model achieves the following results on the test set:

| Metric | Result |
|---|---:|
| Test Accuracy / Top-1 Accuracy | **90.42%** |
| Top-5 Accuracy | **99.57%** |
| Macro Precision | 90.38% |
| Macro Recall | 90.42% |
| Macro F1-Score | 90.38% |
| Test Loss | 0.6243 |

The model successfully exceeds the required test accuracy of 80%.

#### Visualization

The notebook includes several visual analysis techniques:

- Training and validation accuracy and loss curves.
- Comparison of baseline and regularized learning curves.
- Test-set confusion matrix.
- Visualization of the initial convolutional filters.
- Visualization of selected filters from residual stages.
- Extraction and visualization of intermediate feature maps.

---

### Phase 2: Breast Histopathology Image Classification

**Objective:** Develop a custom CNN to distinguish between breast histopathology image patches with and without invasive ductal carcinoma (IDC).

#### Dataset

The Breast Histopathology Images dataset contains 555,048 image patches from 279 patient identifiers.

The classification task consists of two categories:

- **Non-IDC (Class 0):** Image patches without invasive ductal carcinoma.
- **IDC (Class 1):** Image patches containing invasive ductal carcinoma.

| Class | Number of Images | Distribution |
|---|---:|---:|
| Non-IDC | 397,476 | 71.61% |
| IDC | 157,572 | 28.39% |
| **Total** | **555,048** | **100%** |

The dataset is imbalanced, with Non-IDC samples representing the majority class.

A patient-wise splitting strategy using `GroupShuffleSplit` is employed to reduce the risk of data leakage between training, validation, and test sets.

| Dataset Split | Number of Images | Distribution |
|---|---:|---:|
| Training | 384,314 | 69.24% |
| Validation | 86,162 | 15.52% |
| Testing | 84,572 | 15.24% |
| **Total** | **555,048** | **100%** |

#### Preprocessing and Data Augmentation

All images are resized to `50 × 50 × 3` and normalized to the `[0, 1]` range.

Training-time augmentation includes:

- Random horizontal and vertical flipping.
- Random rotation.
- Random translation.
- Random zoom.

Augmentation is applied only to the training set.

To address class imbalance, class weights are calculated and incorporated into model training.

#### Model Architecture

A custom Sequential CNN is designed and trained from scratch.

| Stage | Architecture |
|---|---|
| Block 1 | Conv2D (32) → Batch Normalization → ReLU → MaxPooling |
| Block 2 | Conv2D (64) → Batch Normalization → ReLU → MaxPooling |
| Block 3 | Conv2D (128) → Batch Normalization → ReLU → MaxPooling |
| Block 4 | Conv2D (256) → Batch Normalization → ReLU |
| Feature Aggregation | Global Average Pooling |
| Dense Block | Dense (128) → Batch Normalization → ReLU → Dropout (0.5) |
| Output | Dense (1) → Sigmoid |

The final Sigmoid output represents the predicted probability of an image patch belonging to the IDC class.

#### Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow 2.10.1 / Keras |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 32 |
| Maximum Epochs | 30 |
| Input Image Size | 50 × 50 |
| Class Imbalance Handling | Class Weights |

The training process uses `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`.

#### Evaluation and Results

The classification threshold is selected using the validation set by searching for the threshold that maximizes the F1-score. The selected threshold is **0.35**.

The final model is evaluated on the independent test set.

| Metric | Test Result |
|---|---:|
| Accuracy | **86.05%** |
| IDC Precision | 70.26% |
| IDC Recall | 89.31% |
| IDC F1-Score | 78.65% |
| ROC-AUC | **93.69%** |

The model achieves a high IDC recall, indicating that it identifies a large proportion of IDC patches. However, its precision is lower, reflecting the presence of false-positive predictions.

**Note:** The target F1-score of greater than 90% was not achieved in this experiment. The obtained IDC F1-score is 78.65%.

#### Visualization and Explainability

The notebook provides the following visualizations:

- Training and validation accuracy curves.
- Training and validation loss curves.
- Training and validation precision and recall curves.
- Test-set confusion matrix.
- Grad-CAM heatmaps for selected IDC and Non-IDC samples.

Grad-CAM is implemented to highlight image regions that contribute to the model's predictions. Both the original images and their corresponding heatmaps and overlays are displayed.

These visualizations provide qualitative insight into the model's behavior and should not be interpreted as medical segmentation results or clinical evidence.

---

## Technologies and Libraries

The project uses the following tools and libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | CNN implementation and training |
| NumPy | Numerical operations |
| Pandas | Dataset organization and analysis |
| Matplotlib | Data and training visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Dataset splitting and evaluation metrics |
| OpenCV | Image processing |
| Jupyter Notebook | Development and experimentation |

Both phases use TensorFlow 2.10.x, although the recorded notebook environments use different patch versions:

- Phase 1: TensorFlow 2.10.0
- Phase 2: TensorFlow 2.10.1

GPU acceleration is supported when a compatible NVIDIA driver and CUDA/cuDNN environment are available.

---

## Repository Structure

The repository contains the notebooks and documentation for the two project phases.

```text
Deep-Learning-Image-Classification/
│
├── Phase1.ipynb
├── Phase2.ipynb
│
├── README.md
│
├── README_Phase1.md
├── README_Phase2.md
│
└── Reports/
    ├── Phase1_Report.pdf
    └── Phase2_Report.pdf
```

*Note: The structure above illustrates the suggested organization. Update the filenames and folder names if the actual repository layout differs.*

---

## Installation

Clone the repository:

```bash
git clone https://github.com/SinaShahSi1/Deep-Learning-Image-Classification.git
```

Navigate to the project directory:

```bash
cd Deep-Learning-Image-Classification
```

Install the required libraries:

```bash
pip install numpy==1.23.5 pandas matplotlib seaborn scikit-learn opencv-python jupyter
```

For TensorFlow, use a compatible environment. The notebooks were tested with TensorFlow 2.10.0 and 2.10.1 respectively.

For example:

```bash
pip install tensorflow==2.10.0
```

For Phase 2, the recorded environment used:

```bash
pip install tensorflow==2.10.1
```

GPU execution requires compatible NVIDIA drivers and CUDA/cuDNN dependencies for the installed TensorFlow version.

---

## How to Run

1. Clone the repository.
2. Install the required dependencies.
3. Open the desired notebook using Jupyter Notebook, JupyterLab, or VS Code.
4. Configure dataset paths where required.
5. Ensure that the GPU environment is configured if GPU acceleration is desired.
6. Run the notebook cells sequentially.

### Phase 1

CIFAR-10 is loaded directly through TensorFlow/Keras, so no separate dataset download is required.

### Phase 2

The Breast Histopathology Images dataset must be downloaded separately. It is not included in this repository.

Update the dataset directory variable in `Phase2.ipynb` to point to the extracted dataset location on your machine.

---

## Results Summary

The following table summarizes the main results obtained in each phase.

| Metric | Phase 1: CIFAR-10 | Phase 2: Breast Histopathology |
|---|---:|---:|
| Classification Type | Multi-class | Binary |
| Number of Classes | 10 | 2 |
| Test Accuracy | **90.42%** | 86.05% |
| Precision | 90.38% (Macro) | 70.26% (IDC) |
| Recall | 90.42% (Macro) | 89.31% (IDC) |
| F1-Score | 90.38% (Macro) | 78.65% (IDC) |
| Additional Metric | Top-5: 99.57% | ROC-AUC: 93.69% |

Phase 1 demonstrates strong multi-class classification performance using a residual CNN architecture. Phase 2 explores binary classification in medical histopathology images, with additional emphasis on class imbalance, patient-wise data splitting, and model explainability through Grad-CAM.

---

## Notes and Limitations

- All CNN architectures are trained from scratch; no pretrained models or transfer learning are used.
- Training duration and GPU performance depend on the local hardware and software environment.
- The Breast Histopathology dataset is not included in this repository and must be obtained separately.
- Phase 2 performs patch-level classification and should not be considered a complete patient-level diagnostic system.
- Class imbalance remains an important challenge in Phase 2 despite the use of class weights.
- Grad-CAM visualizations provide qualitative explanations and are not clinical validation.
- The reported results correspond to the specific dataset splits and experimental configurations documented in the notebooks.

**This project is developed for educational and research purposes only and is not intended for clinical decision-making.**

---

## Author

**AliSina Shahmohammadi**

GitHub: [@SinaShahSi1](https://github.com/SinaShahSi1)

**Repository:** [Deep-Learning-Image-Classification](https://github.com/SinaShahSi1/Deep-Learning-Image-Classification)
