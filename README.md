# 🌾 Rice Leaf Disease Detection

Classifying three major rice leaf diseases from photos using image feature extraction, classical machine learning, and a transfer-learning CNN (MobileNetV2).

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-red)

---

## 📌 Overview

Rice farmers lose a large part of their harvest to leaf diseases, and spotting the disease early decides which treatment to use. This project builds a model that looks at a photo of a rice leaf and predicts which disease it has.

**The notebook covers 5 deliverables in one place:**

1. Data analysis report (EDA)
2. A model that classifies the 3 diseases
3. Report on data augmentation and other techniques
4. Model comparison report with a production recommendation
5. Report on challenges faced

## 🦠 Classes

| Class | Images |
|---|---|
| Bacterial leaf blight | 40 |
| Brown spot | 40 |
| Leaf smut | 39 |

## 📂 Dataset

- **Source:** PRCP-1001 Rice Leaf dataset, provided as part of the capstone project ([download link](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1001-RiceLeaf.zip))
- **Size:** 119 readable JPG images (the project brief mentions 120), 3 classes, nearly balanced
- **Image sizes:** 34 different sizes, so every image is resized before modelling
- **Quality checks:** 0 unreadable files, 0 duplicate images

The notebook downloads and extracts the dataset automatically.

## 🔍 Key findings from the data analysis

- Classes are almost balanced (40 / 40 / 39), so macro F1 is reported next to accuracy.
- Image sizes vary a lot, from 250 px to 3081 px wide, so resizing is required.
- **Brown spot and Leaf smut look most alike in colour**, so they are the most likely to be confused.
- With only 119 images, **overfitting is the main risk**. This drives the choices of cross-validation, augmentation and simple models.

## 🛠️ Method

```
Images → Resize (128×128) → Feature extraction → Train/Test split → 
Cross-validation + Augmentation → Compare 8 models → Tune best → Evaluate on test set
```

**1. Feature extraction (75 features per image)**
- Mean and standard deviation of RGB and HSV channels
- HSV colour histograms (16 bins per channel)
- LBP texture histogram
- GLCM texture values (contrast, homogeneity, energy, correlation)
- Edge density (Canny)

**2. Data augmentation** (training data only)
Flip, rotation (±30°), zoom (1.0 to 1.3×), brightness change, slight blur. Five augmented copies were created for every training image.

**3. Honest evaluation setup**
- 80/20 stratified split: **95 training and 24 test images**. The test set is not touched until the end.
- 5-fold stratified cross-validation on the training set
- Augmented copies are added to training folds only, so there is **no data leakage**

**4. Models compared**
Logistic Regression, KNN, SVM (RBF), Naive Bayes, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, and MobileNetV2 (transfer learning with Keras augmentation layers).

## 📊 Results

### Model comparison

| Model | CV Acc (no aug) | CV Acc (aug) | Test Acc | Test F1 |
|---|---|---|---|---|
| **Random Forest** | 0.821 | 0.832 | **0.875** | **0.872** |
| Gradient Boosting | 0.768 | 0.821 | 0.875 | 0.872 |
| SVM (RBF) | 0.779 | 0.779 | 0.833 | 0.817 |
| MobileNetV2 (transfer learning) | n/a | n/a | 0.833 | 0.829 |
| Extra Trees | 0.853 | 0.811 | 0.792 | 0.777 |
| Logistic Regression | 0.832 | 0.747 | 0.750 | 0.737 |
| KNN | 0.674 | 0.716 | 0.750 | 0.742 |
| Decision Tree | 0.716 | 0.737 | 0.583 | 0.553 |
| Naive Bayes | 0.642 | 0.547 | 0.583 | 0.523 |

### Final model: Random Forest (200 trees)

| Metric | Score |
|---|---|
| Test accuracy | **87.5%** |
| Macro precision | 87.4% |
| Macro recall | 87.5% |
| Macro F1 | 87.2% |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Bacterial leaf blight | 0.89 | 1.00 | 0.94 |
| Brown spot | 0.86 | 0.75 | 0.80 |
| Leaf smut | 0.88 | 0.88 | 0.88 |

The cross-validation score (83.2%) and test score (87.5%) are close, so there is no sign of overfitting. The most common mistake was one Brown spot image predicted as Bacterial leaf blight.

### Augmentation study (Random Forest, 5-fold CV)

| Technique | CV Accuracy |
|---|---|
| No augmentation | 0.821 |
| Flip only | 0.842 |
| **Rotation only** | **0.853** |
| Zoom only | 0.842 |
| Blur only | 0.821 |
| All together | 0.832 |
| Brightness only | 0.789 |

**Takeaway:** 4 of 6 techniques gave a small improvement. Rotation helped most, and brightness change slightly hurt, probably because colour is a key signal for these diseases. The differences are small compared with the fold-to-fold variation, so they point to a trend but are not proof.

## 🧗 Challenges faced

| Challenge | How it was handled |
|---|---|
| Very small dataset (119 images) | Augmentation, cross-validation, transfer learning |
| Risk of overfitting | Simple models, CV tuning, comparing CV and test scores, dropout and early stopping in the CNN |
| Data leakage risk | Test set split first, augmentation on training folds only |
| Different image sizes and lighting | Resize, colour statistics, brightness augmentation |
| Similar-looking diseases | Colour + texture + edge features, plus a CNN |
| Tiny test set (24 images) | Reported CV and test results together, macro F1, confusion matrix |
| Class names in the brief differ from the dataset | Class names are read from the dataset folders |

## ⚠️ Limitations

- The test set has only 24 images, so **one wrong prediction changes accuracy by about 4%**.
- The data comes from one small collection, so results on new field photos may be lower.
- Random Forest and Gradient Boosting tied on the test set. Random Forest was chosen because it had the better cross-validation score.
- **Next step:** collect more images from different fields, seasons and cameras.

## 🚀 How to run

```bash
# 1. Clone the repository
git clone https://github.com/vivinmanoharan797-ops/rice-leaf-disease-detection.git
cd rice-leaf-disease-detection

# 2. Install the libraries
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook PRCP_1001_RiceLeaf_Disease_Detection_.ipynb
```

Run all cells from top to bottom. The dataset downloads automatically. The MobileNetV2 section needs TensorFlow, and it skips itself if TensorFlow is not installed.

**Predict on a new image** (after running the notebook, which saves `rice_leaf_model.joblib`):

```python
print(predict_disease("path/to/leaf.jpg"))
```

## 📁 Project structure

```
rice-leaf-disease-detection/
├── PRCP_1001_RiceLeaf_Disease_Detection_.ipynb   # full analysis and models
├── README.md
├── requirements.txt
└── .gitignore
```

## 🧰 Tech stack

Python · Pandas · NumPy · OpenCV · scikit-image · scikit-learn · TensorFlow / Keras · Matplotlib · Seaborn · Joblib

## 👤 Author

**Vivin**
GitHub: [@vivinmanoharan797-ops](https://github.com/vivinmanoharan797-ops)
