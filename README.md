# Intelligent Cybersecurity Labs

Machine learning applied to security problems: malware classification, cyber risk scoring, NLP-based threat hunting, adversarial attacks on neural networks, and phishing URL detection.

All labs are written in Python with scikit-learn, pandas and matplotlib. Lab 7 also uses PyTorch.

## Labs

| Lab | Topic | Method | Dataset |
|---|---|---|---|
| [Task 2](Task2_SVM_Malware) | Malware classification | SVM (linear, polynomial, RBF) + GridSearchCV | Synthetic static malware features |
| [Lab 5](Lab5_Risk_Scoring) | Cyber risk scoring | Random Forest regressor and classifier | [Cybersecurity Intrusion Detection](https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset) (Kaggle) |
| [Lab 6](Lab6_NLP_Anomaly_Detection) | Unsupervised threat hunting | TF-IDF + cosine similarity | [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |
| [Lab 7](Lab7_FGSM_Adversarial_Training) | Adversarial machine learning | CNN, FGSM attack, adversarial training | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) |
| [Lab 8](Lab8_RF_Phishing_Detection) | Phishing URL detection | URL feature engineering + Random Forest | [Real-World Phishing URL Classification](https://www.kaggle.com/datasets/dhrubangtalukdar/real-world-phishing-url-classificationdata) (Kaggle) |

### Task 2: SVM malware classification
Compares three SVM kernels with default parameters, then tunes them with 5-fold GridSearchCV scored by F1. Features are scaled inside a pipeline so no information leaks from the validation folds.
**Result:** the tuned RBF kernel (C=1, gamma=0.1) reaches 95.7% accuracy and 0.952 F1 on the test set.

### Lab 5: Cyber risk scoring
The dataset has no risk label, so the script builds a transparent `Risk_Score` (0 to 100) from weighted features such as failed logins, IP reputation and encryption type, then splits it into Low, Medium and High levels. A Random Forest regressor predicts the score and a classifier predicts the level; both are compared with naive baselines.
**Result:** MAE 0.78 against 8.06 for the mean baseline (90% lower error); risk-level accuracy 93% against 59% for the majority class.

### Lab 6: NLP threat hunting
Each network flow becomes a short text document (`proto_tcp service_http state_FIN`). TF-IDF is fitted on normal traffic only, and every new flow is scored by its cosine similarity to the normal baseline. The threshold is chosen without labels (5th percentile of baseline similarity). The script also analyses the most anomalous flows and checks three proposed IDS signature rules.
**Result:** precision 0.90 and recall 0.42 for attacks; the rule `udp + dns + state INT` matches 18,249 flows with a 99.9% attack rate.

### Lab 7: FGSM attack and adversarial training
Trains a small CNN on Fashion-MNIST, attacks it with the Fast Gradient Sign Method across several epsilon values, then retrains it on mixed clean and adversarial batches.

| Epsilon | 0 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|---|---|
| Baseline CNN | 0.85 | 0.51 | 0.24 | 0.12 | 0.05 | 0.01 |
| Adversarially trained | 0.76 | 0.69 | 0.62 | 0.55 | 0.45 | 0.17 |

### Lab 8: Phishing URL detection
Extracts nine numeric features from each raw URL (length, IP host, dots, hyphens, digits, HTTPS, `@`, suspicious keywords, path length) and trains a Random Forest on an 80/20 stratified split. Includes feature importance and error analysis.
**Result:** 99.97% accuracy, precision 1.00, recall 0.9994. The score is inflated by the dataset: all legitimate URLs are bare homepages without a path, so `path_length` dominates. The three missed URLs look exactly like normal domains, which shows the limits of URL-only features.

## How to run

```bash
pip install numpy pandas scikit-learn matplotlib scipy
pip install torch torchvision   # only for Lab 7
```

Put the dataset CSV in the same folder as the script (see the table above), then run it:

```bash
cd Lab8_RF_Phishing_Detection
python lab8_rf_phishing.py
```

Task 2 generates its own data, and Lab 7 downloads Fashion-MNIST automatically. Each script prints its results to the console and saves its plots as PNG files.
