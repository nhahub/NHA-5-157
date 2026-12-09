# 🩺 Diabetes Risk Prediction (End-to-End ML Project)

An end-to-end Machine Learning classification project that predicts the risk of diabetes based on clinical and demographic patient data, deployed as an interactive **Streamlit** screening web application.

---

## 📊 Project Infographic
![Project Infographic](Info-graphic.jpeg)

---

## 📌 Project Overview & Pipeline
* **Dataset:** 100,000 patient records with 8 clinical/demographic features and 1 binary target (`diabetes`), showing a class imbalance of 91.2% non-diabetic vs. 8.8% diabetic.
* **Data Cleaning:** Removed 3,854 exact duplicates, dropped 18 rows with `"Other"` gender, and medically capped 198 extreme BMI outliers to the `[12, 60]` range—resulting in **96,128 clean records**.
* **Preprocessing:** Binary encoding for `gender`, grouped `smoking_history` from 6 categories into 4 (one-hot encoded), applied an **80/20 stratified split**, and used **SMOTE** strictly inside cross-validation training folds to prevent data leakage.
* **Modeling & Tuning:** Evaluated Random Forest, XGBoost, and **LightGBM** using 5-fold stratified CV with `RandomizedSearchCV`.

---

## 🏆 Model Comparison (Test Set - Default 0.5 Threshold)

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Selected)** | **0.9765** | **0.9755** | **0.8738** | **96.7%** | **0.880** | 0.719 | **0.791** |
| XGBoost | 0.9762 | 0.9754 | 0.8733 | 96.6% | 0.877 | 0.719 | 0.790 |
| Random Forest | 0.9702 | 0.9702 | 0.8580 | 94.5% | 0.660 | **0.773** | 0.712 |

> **Screening Threshold Tuning:** Because missing a diabetic patient is more costly than a false alarm, the decision threshold was tuned to prioritize **Recall (~85%)** (set to `0.30` in the deployed Streamlit app).

---

## 📂 Repository Contents
* `Notebooks/`: Jupyter Notebook (`depi.project.ipynb`) and Streamlit screening app (`app.py`).
* `Project source code/`: Training and testing datasets (`.csv`).
* `presentation/`: Full project slide deck (`Diabetes Risk Prediction Project.pptx`).
* `project Documentation/`: Full detailed project report (`Diabetes Risk Prediction.pdf`).

---

## 🚀 How to Run the Screening App Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt

   cd Notebooks
streamlit run app.py
```
*Disclaimer: This tool is developed for educational and screening support purposes only and is not a substitute for professional medical diagnosis.*
