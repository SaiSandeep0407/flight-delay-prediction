"""Step 3 - Preprocessing, imbalance study, model comparison and tuning.

Writes:
  reports/model_results.json
  reports/model_comparison.csv
  reports/imbalance_results.csv
  models/lightgbm_best.joblib
"""

import json
import os
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import common

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
RESULTS = {}


def evaluate(name, y_true, proba, pred=None, extra=None):
    if pred is None:
        pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    r = {
        "model": name,
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if extra:
        r.update(extra)
    print(f"[{name}] " + json.dumps({k: r[k] for k in (
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}))
    return r


# =====================================================================
# A. Data split and feature matrices
# =====================================================================
print("== Load ==")
t0 = time.time()
df = common.load_completed()
print("completed flights:", df.shape, f"({time.time()-t0:.0f}s)")

train, test = common.split(df)
y_tr = train["ARR_DEL15"].astype(int).to_numpy()
y_te = test["ARR_DEL15"].astype(int).to_numpy()
RESULTS["split"] = {"train_rows": int(len(train)), "test_rows": int(len(test)),
                    "train_delay_rate": round(float(y_tr.mean()), 4),
                    "test_delay_rate": round(float(y_te.mean()), 4)}
print("split:", RESULTS["split"])

Xtr_tree, Xte_tree, cat_cols, cat_maps = common.make_tree_matrix(train, test)
RESULTS["features"] = {"tree_features": list(Xtr_tree.columns),
                       "categorical": cat_cols,
                       "n_origin": len(cat_maps["ORIGIN"]["values"]),
                       "n_dest": len(cat_maps["DEST"]["values"]),
                       "n_carrier": len(cat_maps["OP_UNIQUE_CARRIER"]["values"])}
print("tree matrix:", Xtr_tree.shape, Xte_tree.shape)

# =====================================================================
# B. Model comparison
# =====================================================================
print("\n== Model comparison ==")
rows = []
saved = {}

# B1. Dummy baseline
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr_tree[["DEP_HOUR"]], y_tr)
p = dummy.predict_proba(Xte_tree[["DEP_HOUR"]])[:, 1]
rows.append(evaluate("Dummy (majority class)", y_te, p))

# B2. Logistic regression on sparse one-hot features
t0 = time.time()
Xtr_oh, Xte_oh, oh_names = common.make_onehot_matrices(train, test)
RESULTS["logreg_features"] = int(Xtr_oh.shape[1])
lr = LogisticRegression(max_iter=300, tol=1e-3, C=1.0, solver="lbfgs")
lr.fit(Xtr_oh, y_tr)
p = lr.predict_proba(Xte_oh)[:, 1]
rows.append(evaluate("Logistic Regression", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))
saved["logreg_coefs"] = pd.Series(lr.coef_[0], index=oh_names)

# B3. Decision tree
t0 = time.time()
dt = DecisionTreeClassifier(max_depth=14, min_samples_leaf=50,
                             class_weight="balanced", random_state=42)
dt.fit(Xtr_tree, y_tr)
p = dt.predict_proba(Xte_tree)[:, 1]
rows.append(evaluate("Decision Tree (depth 14, balanced)", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))
del dt

# B4. Random forest on a stratified training subsample (cost limit)
t0 = time.time()
sub_idx, _ = train_test_split(np.arange(len(Xtr_tree)), train_size=500_000,
                              random_state=42, stratify=y_tr)
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=80, max_depth=18, min_samples_leaf=10,
                            max_features="sqrt", n_jobs=-1, random_state=42,
                            class_weight="balanced_subsample")
rf.fit(Xtr_tree.iloc[sub_idx], y_tr[sub_idx])
p = rf.predict_proba(Xte_tree)[:, 1]
rows.append(evaluate("Random Forest (500k sample, balanced)", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))
del rf

# B5. LightGBM (initial, default-ish settings) on full training data
t0 = time.time()
lgb0 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                          random_state=42, n_jobs=-1, verbose=-1)
lgb0.fit(Xtr_tree, y_tr, categorical_feature=cat_cols)
p = lgb0.predict_proba(Xte_tree)[:, 1]
rows.append(evaluate("LightGBM (untuned)", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))
del lgb0

comp = pd.DataFrame(rows)
comp.to_csv("reports/model_comparison.csv", index=False)
RESULTS["model_comparison"] = rows

# =====================================================================
# C. Imbalance handling comparison (train only)
# =====================================================================
print("\n== Imbalance handling ==")
Xtr_num, Xte_num, _ = common.make_numeric_matrix(train, test)
Xtr_num = Xtr_num.fillna(-1.0)
Xte_num = Xte_num.fillna(-1.0)
RESULTS["class_counts_train"] = {"on_time": int((y_tr == 0).sum()),
                                 "delayed": int((y_tr == 1).sum()),
                                 "delayed_pct": round(100 * float(y_tr.mean()), 2),
                                 "ratio_majority_to_minority": round(
                                     float((y_tr == 0).sum() / (y_tr == 1).sum()), 2)}

imb_params = dict(n_estimators=200, learning_rate=0.1, num_leaves=63,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                  random_state=42, n_jobs=-1, verbose=-1)
imb_rows = []


def run_imb(name, X, y, **kw):
    t0 = time.time()
    m = lgb.LGBMClassifier(**imb_params, **kw)
    m.fit(X, y)
    p = m.predict_proba(Xte_num)[:, 1]
    return evaluate(name, y_te, p,
                     extra={"train_rows": int(len(y)),
                            "train_time_s": round(time.time() - t0, 1)})


imb_rows.append(run_imb("No handling", Xtr_num, y_tr))
imb_rows.append(run_imb("Class weight (balanced)", Xtr_num, y_tr,
                        class_weight="balanced"))

print("Random oversampling ...")
Xo, yo = RandomOverSampler(sampling_strategy=0.5, random_state=42).fit_resample(Xtr_num, y_tr)
imb_rows.append(run_imb("Random oversampling (minority -> 50%)", Xo, yo))
del Xo, yo

print("SMOTE ...")
Xs, ys = SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=42).fit_resample(Xtr_num, y_tr)
imb_rows.append(run_imb("SMOTE (minority -> 50%)", Xs, ys))
del Xs, ys

imb = pd.DataFrame(imb_rows)
imb.to_csv("reports/imbalance_results.csv", index=False)
RESULTS["imbalance"] = imb_rows

# =====================================================================
# D. LightGBM tuning on a training subsample, then full retrain
# =====================================================================
print("\n== Tuning ==")
tune_idx, val_idx = train_test_split(np.arange(len(Xtr_tree)), test_size=0.2,
                                     random_state=7, stratify=y_tr)
rng = np.random.RandomState(42)
grid = []
for _ in range(8):
    grid.append(dict(
        n_estimators=int(rng.choice([400, 600, 800])),
        learning_rate=float(rng.choice([0.03, 0.05, 0.08])),
        num_leaves=int(rng.choice([31, 63, 127])),
        min_child_samples=int(rng.choice([20, 50, 100])),
        subsample=0.8, subsample_freq=1,
        colsample_bytree=float(rng.choice([0.7, 0.9])),
        reg_lambda=float(rng.choice([0.0, 1.0, 5.0])),
        random_state=42, n_jobs=-1, verbose=-1,
    ))
tune_rows = []
X_tune, y_tune = Xtr_tree.iloc[tune_idx], y_tr[tune_idx]
X_val, y_val = Xtr_tree.iloc[val_idx], y_tr[val_idx]
for i, params in enumerate(grid):
    t0 = time.time()
    m = lgb.LGBMClassifier(**params)
    m.fit(X_tune, y_tune, categorical_feature=cat_cols)
    p = m.predict_proba(X_val)[:, 1]
    r = evaluate(f"tune_{i}", y_val, p, extra={"params": params,
                                               "time_s": round(time.time() - t0, 1)})
    tune_rows.append(r)
    del m

best = max(tune_rows, key=lambda r: r["pr_auc"])
print("\nBest tuning config:", json.dumps(best["params"]))
RESULTS["tuning"] = tune_rows
RESULTS["best_params"] = best["params"]

print("Retrain best on full training data ...")
t0 = time.time()
final = lgb.LGBMClassifier(**best["params"])
final.fit(Xtr_tree, y_tr, categorical_feature=cat_cols)
p = final.predict_proba(Xte_tree)[:, 1]
final_row = evaluate("LightGBM (tuned, full train)", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1),
                            "params": best["params"]})
RESULTS["best_model"] = final_row
joblib.dump(final, "models/lightgbm_best.joblib")

# Threshold analysis on tuned model (class 1 probability cut-offs)
thr_rows = []
for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]:
    pred = (p >= thr).astype(int)
    thr_rows.append({
        "threshold": thr,
        "precision": round(precision_score(y_te, pred), 4),
        "recall": round(recall_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
        "accuracy": round(accuracy_score(y_te, pred), 4),
    })
RESULTS["threshold_analysis"] = thr_rows

# Base rate reference
base = float(y_tr.mean())
RESULTS["baseline_precision_at_random"] = round(base, 4)
with open("reports/model_results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)
print("\nDone. Saved reports/model_results.json, models/lightgbm_best.joblib")
