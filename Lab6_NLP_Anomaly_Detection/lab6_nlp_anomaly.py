# =====================================================================
# SEC6233 Lab 6 - NLP for Cybersecurity: Unsupervised Threat Hunting
# TF-IDF + cosine similarity to a normal-traffic baseline (UNSW-NB15)
# =====================================================================
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score)

CSV_PATH = "UNSW_NB15_training-set.csv"   # same folder as this script
RS = 42


class Tee:  # print to the console and to lab6_output.txt at the same time
    def __init__(self, *s): self.s = s
    def write(self, x): [f.write(x) for f in self.s]
    def flush(self): [f.flush() for f in self.s]


log = open("lab6_output.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log)
pd.set_option("display.width", 120)


def title(t):
    print("\n" + "=" * 65 + "\n" + t + "\n" + "=" * 65)


# =====================================================================
# TASK 1 - Build the normal-traffic baseline
# =====================================================================
# ---- 1(i) Load, check columns, split into baseline corpus and query set ----
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.replace("﻿", "").str.strip()   # remove hidden BOM

title("TASK 1(i) - LOAD AND INSPECT")
print("Shape:", df.shape)
for col in ["proto", "service", "state", "label"]:
    print(f"  column '{col}' exists: {col in df.columns}")
print("Label counts (0 = Normal, 1 = Attack):", df["label"].value_counts().sort_index().to_dict())

# Baseline = half of the Normal flows (label is used ONLY to build this corpus).
# The other half of Normal + all Attack flows = query set, so the query set
# contains both classes, as the lab sheet asks.
normal = df[df["label"] == 0]
baseline = normal.sample(frac=0.5, random_state=RS)
query = pd.concat([normal.drop(baseline.index), df[df["label"] == 1]])
query = query.sample(frac=1, random_state=RS)          # shuffle so ties are not ordered by class
print(f"Baseline corpus (Normal only): {len(baseline):,} flows")
print(f"Query set: {len(query):,} flows "
      f"(Normal {int((query['label'] == 0).sum()):,} + Attack {int((query['label'] == 1).sum()):,})")

# ---- 1(ii) Convert every flow into a text "document" ----
def to_document(frame):
    service = frame["service"].astype(str).replace("-", "none")   # '-' means no service
    return ("proto_" + frame["proto"].astype(str) + " service_" + service +
            " state_" + frame["state"].astype(str))

baseline_docs = to_document(baseline)
query_docs = to_document(query)
title("TASK 1(ii) - 10 SAMPLE DOCUMENTS FROM THE BASELINE CORPUS")
for i, doc in enumerate(baseline_docs.head(10), 1):
    print(f"  {i:2d}. {doc}")

# ---- 1(iii) TF-IDF fitted on Normal flows only ----
vectorizer = TfidfVectorizer(token_pattern=r"\S+")       # one token per field
X_base = vectorizer.fit_transform(baseline_docs)          # learns "what normal looks like"
X_query = vectorizer.transform(query_docs)                # same vocabulary for the query set
title("TASK 1(iii) - TF-IDF BASELINE")
print("Baseline TF-IDF matrix shape:", X_base.shape)
print("Query TF-IDF matrix shape:   ", X_query.shape)
print("Vocabulary learned from Normal traffic:", sorted(vectorizer.vocabulary_))

# =====================================================================
# TASK 2 - Anomaly scoring and threat interpretation
# =====================================================================
# ---- 2(i) Cosine similarity to the centroid of the baseline ----
centroid = np.asarray(X_base.mean(axis=0))               # average "normal" vector
query = query.assign(similarity=cosine_similarity(X_query, centroid).ravel())
base_sim = cosine_similarity(X_base, centroid).ravel()

title("TASK 2(i) - COSINE SIMILARITY TO THE NORMAL BASELINE")
print(query.groupby("label")["similarity"].describe().round(3)
      .rename(index={0: "Normal", 1: "Attack"}).to_string())

# ---- 2(ii) Threshold chosen WITHOUT labels: 5th percentile of baseline similarity ----
threshold = np.percentile(base_sim, 5)
query["pred_anomaly"] = (query["similarity"] < threshold).astype(int)
title("TASK 2(ii) - THRESHOLD")
print(f"Threshold = 5th percentile of baseline similarity = {threshold:.4f}")
print(f"Flows flagged as anomalies: {query['pred_anomaly'].sum():,} of {len(query):,}")

# ---- 2(iii) Evaluate against the true label ----
title("TASK 2(iii) - CLASSIFICATION REPORT (unsupervised vs true label)")
print(classification_report(query["label"], query["pred_anomaly"],
                            target_names=["Normal", "Attack"], digits=4))
cm = confusion_matrix(query["label"], query["pred_anomaly"])
print("Confusion matrix [[TN FP] [FN TP]]:\n", cm)

print("\nThreshold trade-off:")
print(f"{'Threshold':>9} {'Precision':>10} {'Recall':>8} {'FP':>7} {'FN':>7}")
rows = []
for t in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.55, 0.60]:
    p = (query["similarity"] < t).astype(int)
    fp = int(((p == 1) & (query["label"] == 0)).sum())
    fn = int(((p == 0) & (query["label"] == 1)).sum())
    prec = precision_score(query["label"], p, zero_division=0)
    rec = recall_score(query["label"], p)
    rows.append((t, prec, rec, fp, fn))
    print(f"{t:>9.2f} {prec:>10.4f} {rec:>8.4f} {fp:>7,} {fn:>7,}")
trade = pd.DataFrame(rows, columns=["t", "precision", "recall", "fp", "fn"])

# ---- 2(iv) The 20 most anomalous flows ----
title("TASK 2(iv) - 20 MOST ANOMALOUS FLOWS (lowest similarity)")
top20 = query.nsmallest(20, "similarity")
print(top20[["id", "proto", "service", "state", "attack_cat", "label", "similarity"]]
      .round(4).to_string(index=False))

# ---- 2(v) Which proto/service/state combinations dominate? ----
title("TASK 2(v) - DOMINANT COMBINATIONS")
print("In the 20 most anomalous flows:")
print(top20.groupby(["proto", "service", "state"]).size().sort_values(ascending=False).to_string())
print("\nTop 10 combinations among ALL flagged anomalies:")
flagged = query[query["pred_anomaly"] == 1]
combo = (flagged.groupby(["proto", "service", "state"])
         .agg(flows=("label", "size"), attack_rate=("label", "mean"),
              main_attack=("attack_cat", lambda s: s.value_counts().index[0]))
         .sort_values("flows", ascending=False).head(10))
combo["attack_rate"] = (combo["attack_rate"] * 100).round(1).astype(str) + "%"
print(combo.to_string())

# ---- 2(vi) Check the three proposed IDS signature rules on the query set ----
title("TASK 2(vi) - PROPOSED SIGNATURE RULES (checked on the query set)")
known_protos = set(baseline["proto"])
rules = {
    "R1: udp + dns + state INT": (query["proto"] == "udp") & (query["service"] == "dns") & (query["state"] == "INT"),
    "R2: ospf with state INT/REQ": (query["proto"] == "ospf") & query["state"].isin(["INT", "REQ"]),
    "R3: protocol never seen in normal traffic": ~query["proto"].isin(known_protos),
}
for name, hit in rules.items():
    print(f"{name:<42} hits = {int(hit.sum()):>6,}   attack rate = {query.loc[hit, 'label'].mean() * 100:.1f}%")

# ---- Plots ----
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
bins = np.linspace(0, 1, 41)
ax[0].hist(query.loc[query["label"] == 0, "similarity"], bins=bins, alpha=0.6, label="Normal", color="#2b8cbe")
ax[0].hist(query.loc[query["label"] == 1, "similarity"], bins=bins, alpha=0.6, label="Attack", color="#e34a33")
ax[0].axvline(threshold, color="black", ls="--", label=f"Threshold = {threshold:.3f}")
ax[0].set_title("Cosine similarity to the normal baseline (query set)")
ax[0].set_xlabel("Cosine similarity"); ax[0].set_ylabel("Number of flows"); ax[0].legend()
ax[1].plot(trade["t"], trade["precision"], "o-", label="Precision")
ax[1].plot(trade["t"], trade["recall"], "s-", label="Recall")
ax[1].axvline(threshold, color="black", ls="--", lw=1)
ax[1].set_title("Threshold trade-off"); ax[1].set_xlabel("Similarity threshold")
ax[1].set_ylabel("Score"); ax[1].set_ylim(0, 1.05); ax[1].legend()
plt.tight_layout(); plt.savefig("lab6_results.png", dpi=150)
print("\nSaved: lab6_results.png, lab6_output.txt")
log.flush()
plt.show()
