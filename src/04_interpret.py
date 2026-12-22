"""Step 4 - Model interpretation and final performance plots.

Uses models/lightgbm_best.joblib on the same test split as step 3.
Writes reports/figures/fig12..fig15 and reports/interpretation.json.
"""

import json

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

import common

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 130

df = common.load_completed()
train, test = common.split(df)
_, Xte, cat_cols, _ = common.make_tree_matrix(train, test)
y_te = test["ARR_DEL15"].astype(int).to_numpy()

model = joblib.load("models/lightgbm_best.joblib")
proba = model.predict_proba(Xte)[:, 1]
pred = (proba >= 0.5).astype(int)

out = {"roc_auc": round(roc_auc_score(y_te, proba), 4),
       "pr_auc": round(average_precision_score(y_te, proba), 4),
       "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
       "classification_report": classification_report(y_te, pred, digits=4,
                                                       output_dict=True)}

# ---------------------------------------------------------------- confusion matrix
cm = confusion_matrix(y_te, pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt=",", cmap="Blues", ax=ax,
            xticklabels=["On time", "Delayed"], yticklabels=["On time", "Delayed"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion matrix - tuned LightGBM (threshold 0.5)")
fig.tight_layout()
fig.savefig("reports/figures/fig12_confusion_matrix.png")
plt.close(fig)

# ---------------------------------------------------------------- ROC + PR
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fpr, tpr, _ = roc_curve(y_te, proba)
axes[0].plot(fpr, tpr, label=f"AUC = {out['roc_auc']:.3f}")
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC curve")
axes[0].legend()
prec, rec, _ = precision_recall_curve(y_te, proba)
axes[1].plot(rec, prec, label=f"AP = {out['pr_auc']:.3f}")
axes[1].axhline(y_te.mean(), color="k", ls="--", lw=1,
                label=f"Base rate = {y_te.mean():.3f}")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-recall curve")
axes[1].legend()
fig.tight_layout()
fig.savefig("reports/figures/fig13_roc_pr_curves.png")
plt.close(fig)

# ---------------------------------------------------------------- gain importance
gain = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                 index=Xte.columns).sort_values(ascending=False)
split = pd.Series(model.booster_.feature_importance(importance_type="split"),
                  index=Xte.columns).sort_values(ascending=False)
out["gain_importance"] = {k: float(v) for k, v in gain.items()}
out["split_importance"] = {k: int(v) for k, v in split.items()}

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=gain.values, y=gain.index, hue=gain.index, legend=False,
            palette="viridis", ax=ax)
ax.set_title("LightGBM feature importance (total gain)")
ax.set_xlabel("Gain")
fig.tight_layout()
fig.savefig("reports/figures/fig14_feature_importance_gain.png")
plt.close(fig)

# ---------------------------------------------------------------- permutation
rng = np.random.RandomState(42)
idx = rng.choice(len(Xte), size=30_000, replace=False)
Xp, yp = Xte.iloc[idx], y_te[idx]
perm = permutation_importance(model, Xp, yp, scoring="average_precision",
                              n_repeats=5, random_state=42, n_jobs=-1)
perm_df = pd.DataFrame({
    "feature": Xte.columns,
    "mean": perm.importances_mean,
    "std": perm.importances_std,
}).sort_values("mean", ascending=False)
perm_df.to_csv("reports/permutation_importance.csv", index=False)
out["permutation_importance_ap_drop"] = {
    r["feature"]: round(float(r["mean"]), 5) for _, r in perm_df.iterrows()}

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(perm_df["feature"][::-1], perm_df["mean"][::-1],
        xerr=perm_df["std"][::-1], color="#4c72b0")
ax.set_title("Permutation importance (drop in PR-AUC, 30k test rows)")
ax.set_xlabel("Mean drop in average precision")
fig.tight_layout()
fig.savefig("reports/figures/fig15_permutation_importance.png")
plt.close(fig)

# ---------------------------------------------------------------- SHAP
rng = np.random.RandomState(42)
idx = rng.choice(len(Xte), size=8_000, replace=False)
Xs = Xte.iloc[idx]
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xs)
if isinstance(sv, list):
    sv = sv[-1]
if sv.ndim == 3:
    sv = sv[..., -1]
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=Xte.columns).sort_values(ascending=False)
out["shap_mean_abs"] = {k: round(float(v), 5) for k, v in mean_abs.items()}

plt.figure(figsize=(8, 6))
shap.summary_plot(sv, Xs, feature_names=list(Xte.columns), show=False,
                  max_display=15)
plt.title("SHAP summary - tuned LightGBM (8k test flights)")
plt.tight_layout()
plt.savefig("reports/figures/fig16_shap_summary.png")
plt.close("all")

plt.figure(figsize=(8, 5))
shap.summary_plot(sv, Xs, feature_names=list(Xte.columns), plot_type="bar",
                  show=False, max_display=15)
plt.title("SHAP mean absolute impact")
plt.tight_layout()
plt.savefig("reports/figures/fig17_shap_bar.png")
plt.close("all")

# ---------------------------------------------------------------- threshold plot
with open("reports/model_results.json") as f:
    res = json.load(f)
thr = pd.DataFrame(res["threshold_analysis"])
fig, ax = plt.subplots(figsize=(7, 4.5))
for c in ["precision", "recall", "f1", "accuracy"]:
    ax.plot(thr["threshold"], thr[c], marker="o", label=c)
ax.set_xlabel("Probability threshold for 'delayed'")
ax.set_ylabel("Score")
ax.set_title("Tuned LightGBM: scores at different decision thresholds")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/fig18_threshold_analysis.png")
plt.close(fig)

with open("reports/interpretation.json", "w") as f:
    json.dump(out, f, indent=2)

print("ROC-AUC:", out["roc_auc"], "PR-AUC:", out["pr_auc"])
print("Top gain importance:\n", gain.head(10).round(0).to_string())
print("Top permutation (AP drop):\n", perm_df.head(10).to_string(index=False))
print("Top SHAP mean |value|:\n", mean_abs.head(10).round(4).to_string())
print("Done.")
