# 🎓 Student Dropout Prediction using Logistic Regression

## 📌 Project Overview
This project aims to predict whether a student is likely to **drop out** or **continue** their studies using machine learning.  
It demonstrates an **end-to-end classification pipeline** including data cleaning, feature engineering, logistic regression modeling, and evaluation using industry-standard metrics.

The focus of this project is **clarity, correctness, and reproducibility**, rather than unnecessary complexity.

---

## 🎯 Problem Statement
Student dropout is a major concern for educational institutions.  
Early identification of at-risk students enables timely academic and psychological interventions.

**Objective:**  
Predict whether a student will **drop out (1)** or **not drop out (0)** based on academic and demographic features.

---

## 📊 Dataset
- **Dataset Name:** Student Dropout Dataset
- **Type:** Survey-based academic dataset
- **Target Variable:**
  - Original: Multi-class (Dropout / Graduate / Enrolled)
  - Final: Binary target (`dropout_binary`)
    - `1` → Dropout  
    - `0` → Graduate / Enrolled

📌 Raw data is **not included** in this repository for privacy reasons.

---

## 🏗️ Project Structure

student-dropout-prediction/
│
├── data/
│ ├── raw/ # Raw dataset (excluded from GitHub)
│ └── processed/ # Cleaned dataset
│
├── notebooks/
│ └── eda.ipynb # Exploratory Data Analysis
│
├── src/
│ ├── clean_data.py # Data cleaning & target encoding
│ ├── features.py # Feature engineering
│ └── train_model.py # Logistic Regression training & evaluation
│
├── requirements.txt
├── README.md
└── .gitignore


## ✅ Results Summary
- Logistic Regression successfully identified students at risk of dropping out.
- Recall was prioritized for the dropout class to minimize false negatives.
- ROC–AUC confirmed the model’s ability to separate dropout and non-dropout students.

📌 These results demonstrate that even a simple, interpretable model can provide valuable insights in academic risk prediction.
