# Fake News Detection System

## 📌 Project Description

This project implements a Machine Learning-based Fake News Detection system using Natural Language Processing (NLP) techniques.

The model classifies news articles as **REAL** or **FAKE** using:

- Text preprocessing
- TF-IDF feature extraction
- Logistic Regression classifier

---

## 🧠 Technologies Used

- Python
- Pandas
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn

---

## 📊 Dataset

The dataset used contains the following columns:

- `title`
- `text`
- `subject`
- `date`
- `class` (label → FAKE / REAL)

Source: Kaggle Fake News Dataset

---

## ⚙ Project Pipeline

1. Load dataset (`News.csv`)
2. Combine `title` + `text`
3. Text preprocessing:
   - Lowercasing
   - Removing URLs
   - Removing punctuation
   - Removing stopwords
   - Lemmatization
4. Convert text to numerical features using TF-IDF
5. Train Logistic Regression model
6. Evaluate model
7. Generate predictions for the full dataset

---

## 📈 Model Performance

- Accuracy: ~99%
- Precision: ~0.99
- Recall: ~0.99
- F1-score: ~0.99

Confusion matrix and classification report are generated for evaluation.

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
gh repo clone andreasliakos/fake-news-detection
cd fake-news-detection