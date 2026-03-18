# Lung Cancer and NSCLC Subtype Prediction

Code for **A Comparative Study on Data Mining Classifiers to Predict Lung Cancer and Types of NSCLC** (IEEE IBSSC 2022).

Two classification tasks: (1) binary lung cancer prediction from symptom/risk-factor data, (2) 3-class NSCLC pathological subtype classification.

---

## Citation

```bibtex
@inproceedings{lungcancer2022,
  title={A Comparative Study on Data Mining Classifiers to Predict Lung Cancer and Types of NSCLC},
  booktitle={2022 IEEE Bombay Section Signature Conference (IBSSC)},
  year={2022},
  publisher={IEEE}
}
```

---

## Repository Structure

```
LungCancer/
├── README.md
├── requirements.txt
├── data/
│   ├── lung_cancer.csv       # Task 1: binary classification
│   └── lung.txt              # Task 2: NSCLC subtypes (obtain from UCI)
└── notebooks/
    ├── LUNGCancer.ipynb      # Task 1 experiments
    └── Lung_cancer_uic.ipynb # Task 2 experiments
```

---

## Datasets

| Task | File | Instances | Attributes | Target |
|------|------|-----------|------------|--------|
| 1 | `lung_cancer.csv` | 284 | 16 (15 features + class) | LUNG_CANCER (YES/NO) |
| 2 | `lung.txt` | 170 | 57 (56 features + class) | 3 pathological NSCLC types |

**Task 1 features:** GENDER, AGE, SMOKING, YELLOW_FINGERS, ANXIETY, PEER_PRESSURE, CHRONIC DISEASE, FATIGUE, ALLERGY, WHEEZING, ALCOHOL CONSUMING, COUGHING, SHORTNESS OF BREATH, SWALLOWING DIFFICULTY, CHEST PAIN.

**Task 2:** Nominal attributes (0–3). Source: UCI. `lung.txt` not included; obtain separately.

---

## Methodology

1. Dataset description  
2. Preprocessing (categorical encoding, minority upsampling for Task 1, StandardScaler)  
3. Correlation matrix analysis  
4. Train-test split (80/20)  
5. Model implementation  
6. Comparison and best-model selection  

**Task 1 preprocessing:** Minority upsampling to 269 samples, `random_state=4`.

---

## Models and Hyperparameters

| Model | Key Hyperparameters |
|-------|---------------------|
| Logistic Regression | solver=`lbfgs`, max_iter=200 |
| SVC | C=1, gamma=1, kernel=`rbf` |
| Random Forest | max_depth=5 |
| Decision Tree | criterion=`entropy` |
| KNN | n_neighbors=7 |
| Gradient Boosting | learning_rate=0.01, random_state=1 |
| XGBoost | learning_rate=0.01, random_state=1 |
| MLP | 800 hidden units, random_state=50 |
| Voting Classifier | Decision Tree + SVC |

**Models compared:** LDA, Logistic Regression, AdaBoost, SVC, Random Forest, Decision Tree, Gaussian NB, KNN, Gradient Boosting, XGBoost, Voting Classifier, MLP.

---

## Results

**Task 1 (binary):** SVM best. 4-fold CV accuracy 98.6%. Precision 96.3%, recall 100%, F1 98.1%.

**Task 2 (NSCLC subtypes):** XGBoost best. Test accuracy 85.71%.

| Task 1 (test accuracy) | Task 2 (test accuracy) |
|------------------------|------------------------|
| LDA: 87.96% | LDA: 71.43% |
| Logistic Reg: 87.04% | Logistic Reg: 57.14% |
| AdaBoost: 92.59% | AdaBoost: 42.86% |
| SVC: best | SVC: 57.14% |
| Random Forest: 91.67% | Random Forest: 57.14% |
| Decision Tree: 95.37% | Decision Tree: 57.14% |
| Gaussian NB: 88.89% | Gaussian NB: 28.57% |
| KNN: 85.19% | KNN: 71.43% |
| Gradient Boosting: 86.11% | Gradient Boosting: 71.43% |
| XGBoost: 86.11% | XGBoost: **85.71%** |
| Voting: 95.37% | Voting: 71.43% |
| MLP: 91.67% | MLP: 71.43% |

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run `LUNGCancer.ipynb` from project root so `../data/lung_cancer.csv` resolves. For Task 2, place `lung.txt` in `data/`.

---