# SEC6233 Lab 8 - Random Forest phishing URL detection
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)

CSV_PATH = "phishing_url_dataset_unique.csv"
URL_COL = "url"
LABEL_COL = "label"
RS = 42
pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 90)

SUSPICIOUS_KEYWORDS = ["login", "signin", "verify", "account", "update", "secure", "bank",
                       "confirm", "password", "paypal", "webscr", "ebayisapi", "free",
                       "lucky", "bonus", "suspend", "wallet", "billing"]
FEATURES = ["url_length", "has_ip", "num_dots", "num_hyphens", "num_digits",
            "has_https", "has_at", "suspicious_keyword", "path_length"]


def title(t):
    print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70)


# Part A(i)
df = pd.read_csv(CSV_PATH)
title("PART A(i) - LOAD AND INSPECT")
print(df.head())
print("\nShape:", df.shape)
print("\nData types:\n" + df.dtypes.to_string())
print("\nBasic statistics:\n" + df.describe(include="all").T.to_string())
print("\nMissing values:\n" + df.isna().sum().to_string())

df = df.dropna(subset=[URL_COL, LABEL_COL]).drop_duplicates(subset=[URL_COL]).reset_index(drop=True)
df[URL_COL] = df[URL_COL].astype(str).str.strip()
y = df[LABEL_COL].astype(int)
print("\nAfter removing missing and duplicate URLs:", df.shape)
print("Class counts (1 = phishing, 0 = legitimate):", y.value_counts().sort_index().to_dict())


# Part A(ii)
def extract_features(url):
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.hostname or ""
    low = url.lower()
    return {
        "url_length": len(url),
        "has_ip": int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": sum(c.isdigit() for c in url),
        "has_https": int(low.startswith("https")),
        "has_at": int("@" in url),
        "suspicious_keyword": int(any(k in low for k in SUSPICIOUS_KEYWORDS)),
        "path_length": len(parsed.path),
    }


X = pd.DataFrame([extract_features(u) for u in df[URL_COL]])
title("PART A(ii) - EXTRACTED FEATURES")
print(pd.concat([df[URL_COL], X], axis=1).head().to_string(index=False))

# Part A(iii)
title("PART A(iii) - EXAMPLE URLS")
print("Phishing:")
for u in df.loc[y == 1, URL_COL].sample(3, random_state=RS):
    print("  ", u)
print("Legitimate:")
for u in df.loc[y == 0, URL_COL].sample(3, random_state=RS):
    print("  ", u)

# Part A(iv)
title("PART A(iv) - MEAN FEATURE VALUES PER CLASS")
means = X.groupby(y).mean().T.rename(columns={0: "Legitimate", 1: "Phishing"})
means["Difference"] = means["Phishing"] - means["Legitimate"]
print(means.round(3).to_string())

# Part B(i)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
rf = RandomForestClassifier(n_estimators=200, random_state=RS, n_jobs=-1)
rf.fit(X_train_s, y_train)
pred = rf.predict(X_test_s)
title("PART B(i) - TRAIN/TEST SPLIT")
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# Part B(ii)
title("PART B(ii) - TEST METRICS (positive class = phishing)")
print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
print(f"Precision: {precision_score(y_test, pred):.4f}")
print(f"Recall   : {recall_score(y_test, pred):.4f}")
print(f"F1-score : {f1_score(y_test, pred):.4f}")

# Part B(iii)
cm = confusion_matrix(y_test, pred)
title("PART B(iii) - CONFUSION MATRIX")
print("[[TN FP]\n [FN TP]]\n", cm)

# Part B(iv)
imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
title("PART B(iv) - FEATURE IMPORTANCE (most to least important)")
for rank, (name, value) in enumerate(imp.items(), 1):
    print(f"{rank}. {name:<20} {value:.4f}")

# Part B(v)
test = df.loc[X_test.index, [URL_COL]].assign(true=y_test.values, predicted=pred)
wrong = test[test["true"] != test["predicted"]]
fp = wrong[wrong["true"] == 0]
fn = wrong[wrong["true"] == 1]
title("PART B(v) - MISCLASSIFIED URLS")
print(f"Total misclassified: {len(wrong)} | False positives: {len(fp)} | False negatives: {len(fn)}")
print("\nFalse positives (legitimate flagged as phishing):")
print(fp.head(10).to_string(index=False))
print("\nFalse negatives (phishing missed):")
print(fn.head(10).to_string(index=False))
print("\nMean features of missed phishing vs all phishing:")
print(pd.DataFrame({"missed_phishing": X.loc[fn.index].mean(),
                    "all_phishing": X[y == 1].mean()}).round(3).to_string())
wrong.to_csv("misclassified_urls.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Phishing"]).plot(ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Random Forest confusion matrix (test set)")
imp[::-1].plot.barh(ax=ax[1], color="#3182bd")
ax[1].set_title("Feature importance")
ax[1].set_xlabel("Importance")
plt.tight_layout()
plt.savefig("lab8_results.png", dpi=150)
plt.show()
