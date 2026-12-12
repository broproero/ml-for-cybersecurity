# =====================================================================
# SEC6233 Lab 5 - Cyber Attack Detection & Predicting Cyber Risk Scores
# =====================================================================
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, accuracy_score,
                             precision_score, recall_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

CSV_PATH = "cybersecurity_intrusion_data.csv"   # Kaggle file, same folder as this script
RS = 42
LEVELS = ["Low", "Medium", "High"]


class Tee:  # print to the console and to lab5_output.txt at the same time
    def __init__(self, *s): self.s = s
    def write(self, x): [f.write(x) for f in self.s]
    def flush(self): [f.flush() for f in self.s]


log = open("lab5_output.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log)
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def title(t):
    print("\n" + "=" * 65 + "\n" + t + "\n" + "=" * 65)


# =====================================================================
# TASK 1 - Load, inspect, construct Risk_Score and Risk_Level
# =====================================================================
# keep_default_na=False: the text "None" in encryption_used means "no encryption",
# so it must stay a category and not be turned into a missing value
df = pd.read_csv(CSV_PATH, keep_default_na=False, na_values=[""])

title("TASK 1.2 - DATASET STRUCTURE")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nData types:\n" + df.dtypes.to_string())
print("\nSummary statistics:\n" + df.describe().T.round(3).to_string())
print("\nMissing values per column:\n" + df.isna().sum().to_string())

title("TASK 1.3 - TARGET CHECK")
print("Risk_Score column present:", "Risk_Score" in df.columns)
print("Risk_Level column present:", "Risk_Level" in df.columns)
print("Only labelled target: attack_detected ->",
      df["attack_detected"].value_counts().sort_index().to_dict())

# ---- Task 1.4: transparent weighted formula (weights add up to 100) ----
# every part is scaled to 0-1, so the final score is always between 0 and 100
WEIGHTS = {"failed_logins": 25, "ip_reputation_score": 25, "login_attempts": 15,
           "unusual_time_access": 15, "weak_encryption": 10, "session_duration": 10}
enc_risk = {"AES": 0.0, "DES": 0.5, "None": 1.0}       # no encryption = highest risk
dur_cap = df["session_duration"].quantile(0.99)          # cap long outliers

parts = pd.DataFrame({
    "failed_logins": df["failed_logins"] / df["failed_logins"].max(),
    "ip_reputation_score": df["ip_reputation_score"],   # already 0-1 (higher = worse)
    "login_attempts": df["login_attempts"] / df["login_attempts"].max(),
    "unusual_time_access": df["unusual_time_access"],   # already 0/1
    "weak_encryption": df["encryption_used"].map(enc_risk),
    "session_duration": df["session_duration"].clip(upper=dur_cap) / dur_cap,
})
df["Risk_Score"] = sum(WEIGHTS[c] * parts[c] for c in WEIGHTS).round(2)
# fixed cut-offs: Low < 30, Medium 30-45, High >= 45
df["Risk_Level"] = pd.cut(df["Risk_Score"], bins=[-np.inf, 30, 45, np.inf],
                          labels=LEVELS, right=False).astype(str)

title("TASK 1.4 - RISK SCORE FORMULA")
print("Risk_Score = " + " + ".join(f"{w}*{c}" for c, w in WEIGHTS.items()))
print("Each feature scaled to 0-1 | encryption: AES=0, DES=0.5, None=1")
print(f"Risk_Level: Low < 30 <= Medium < 45 <= High")

title("TASK 1.5 - DISTRIBUTION OF CONSTRUCTED TARGETS")
print("Risk_Score summary:\n" + df["Risk_Score"].describe().round(2).to_string())
lvl = df["Risk_Level"].value_counts().reindex(LEVELS)
print("\nRisk_Level counts:")
for name, n in lvl.items():
    print(f"  {name:<7} {n:>5}  ({n / len(df) * 100:.1f}%)")
print("\nSanity check - attack rate per Risk_Level:")
print((df.groupby("Risk_Level")["attack_detected"].mean().reindex(LEVELS) * 100).round(1)
      .astype(str).add("%").to_string())

# ---- Task 1.6: plots ----
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].hist(df["Risk_Score"], bins=40, density=True, color="#9ecae1", edgecolor="white", label="Histogram")
xs = np.linspace(0, 100, 300)
ax[0].plot(xs, gaussian_kde(df["Risk_Score"])(xs), color="#08519c", lw=2, label="KDE")
for t in (30, 45):
    ax[0].axvline(t, color="grey", ls="--", lw=1)
ax[0].set_title("Distribution of Risk_Score"); ax[0].set_xlabel("Risk_Score (0-100)")
ax[0].set_ylabel("Density"); ax[0].set_xlim(0, 100); ax[0].legend()
bars = ax[1].bar(LEVELS, lvl.values, color=["#74c476", "#fd8d3c", "#de2d26"])
ax[1].bar_label(bars)
ax[1].set_title("Class distribution of Risk_Level"); ax[1].set_ylabel("Number of sessions")
plt.tight_layout(); plt.savefig("task1_risk_distribution.png", dpi=150)

# =====================================================================
# TASK 2 - Predict Risk_Score (regression) and Risk_Level (classification)
# =====================================================================
# ---- Task 2.1: feature matrix (one-hot encode the categorical columns) ----
X = pd.get_dummies(df.drop(columns=["session_id", "attack_detected", "Risk_Score", "Risk_Level"]),
                   columns=["protocol_type", "encryption_used", "browser_type"], dtype=int)
y_score, y_level = df["Risk_Score"], df["Risk_Level"]
title("TASK 2.1 - FEATURE MATRIX")
print("X shape:", X.shape)
print("Features:", list(X.columns))

# ---- Task 2.2-2.3: Random Forest Regressor ----
Xtr, Xte, ytr, yte = train_test_split(X, y_score, test_size=0.2, random_state=RS)
reg = RandomForestRegressor(n_estimators=200, oob_score=True, random_state=RS, n_jobs=-1)
t0 = time.time()
reg.fit(Xtr, ytr)
title("TASK 2.3 - RANDOM FOREST REGRESSOR")
print(f"Train: {len(Xtr)} | Test: {len(Xte)}")
print(f"Training log: 200 trees fitted in {time.time() - t0:.2f}s | OOB R^2 = {reg.oob_score_:.4f}")
pred_score = reg.predict(Xte)
mae_rf = mean_absolute_error(yte, pred_score)
rmse_rf = np.sqrt(mean_squared_error(yte, pred_score))
print(f"Random Forest  MAE = {mae_rf:.3f}   RMSE = {rmse_rf:.3f}")

# ---- Task 2.4-2.5: mean baseline and comparison ----
base = np.full(len(yte), ytr.mean())
mae_b = mean_absolute_error(yte, base)
rmse_b = np.sqrt(mean_squared_error(yte, base))
print(f"Mean baseline  MAE = {mae_b:.3f}   RMSE = {rmse_b:.3f}   (predicts {ytr.mean():.2f} for all)")
print(f"Error reduction: MAE -{(1 - mae_rf / mae_b) * 100:.1f}%   RMSE -{(1 - rmse_rf / rmse_b) * 100:.1f}%")

print("\nSample predictions (first 8 test sessions):")
sample = pd.DataFrame({"session_id": df.loc[Xte.index[:8], "session_id"],
                       "actual_score": yte.iloc[:8].values,
                       "predicted_score": pred_score[:8].round(2)})
print(sample.to_string(index=False))

# ---- Task 2.6-2.7: Random Forest Classifier on Risk_Level ----
Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y_level, test_size=0.2, random_state=RS, stratify=y_level)
clf = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=RS, n_jobs=-1)
t0 = time.time()
clf.fit(Xtr2, ytr2)
title("TASK 2.7 - RANDOM FOREST CLASSIFIER")
print(f"Train: {len(Xtr2)} | Test: {len(Xte2)}")
print(f"Training log: 200 trees fitted in {time.time() - t0:.2f}s | OOB accuracy = {clf.oob_score_:.4f}")
pred_lvl = clf.predict(Xte2)
print(f"Accuracy           = {accuracy_score(yte2, pred_lvl):.4f}")
print(f"Weighted precision = {precision_score(yte2, pred_lvl, average='weighted'):.4f}")
print(f"Weighted recall    = {recall_score(yte2, pred_lvl, average='weighted'):.4f}")
print("\nClassification report:")
print(classification_report(yte2, pred_lvl, labels=LEVELS, digits=4))

# ---- Task 2.9-2.10: majority baseline and hardest levels ----
majority = ytr2.value_counts().idxmax()
acc_base = accuracy_score(yte2, np.full(len(yte2), majority))
print(f"Majority baseline (always '{majority}') accuracy = {acc_base:.4f}")
print(f"Classifier improvement over baseline = +{(accuracy_score(yte2, pred_lvl) - acc_base) * 100:.1f} points")
wrong = yte2 != pred_lvl
dist = np.minimum(abs(df.loc[Xte2.index, "Risk_Score"] - 30), abs(df.loc[Xte2.index, "Risk_Score"] - 45))
print(f"Misclassified sessions: {wrong.sum()} | of these, within 3 points of a cut-off: "
      f"{(dist[wrong] <= 3).sum()}")

print("\nSample predictions (first 8 test sessions):")
sample2 = pd.DataFrame({"session_id": df.loc[Xte2.index[:8], "session_id"],
                        "risk_score": df.loc[Xte2.index[:8], "Risk_Score"].values,
                        "actual_level": yte2.iloc[:8].values, "predicted_level": pred_lvl[:8]})
print(sample2.to_string(index=False))

title("FEATURE IMPORTANCE (Random Forest Regressor)")
imp = pd.Series(reg.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.round(4).head(10).to_string())

# ---- Task 2 plots: predicted vs actual, confusion matrix, feature importance ----
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].scatter(yte, pred_score, s=8, alpha=0.5)
ax[0].plot([0, 80], [0, 80], "r--", lw=1, label="Perfect prediction")
ax[0].set_title("Risk_Score: predicted vs actual (test set)")
ax[0].set_xlabel("Actual Risk_Score"); ax[0].set_ylabel("Predicted Risk_Score"); ax[0].legend()
cm = confusion_matrix(yte2, pred_lvl, labels=LEVELS)
ConfusionMatrixDisplay(cm, display_labels=LEVELS).plot(ax=ax[1], cmap="Blues", colorbar=False)
ax[1].set_title("Risk_Level confusion matrix (test set)")
imp.head(10)[::-1].plot.barh(ax=ax[2], color="#3182bd")
ax[2].set_title("Top 10 feature importances (regressor)"); ax[2].set_xlabel("Importance")
plt.tight_layout(); plt.savefig("task2_results.png", dpi=150)
print("\nSaved: task1_risk_distribution.png, task2_results.png, lab5_output.txt")
log.flush()
plt.show()
