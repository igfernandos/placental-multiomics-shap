# -*- coding: utf-8 -*-
"""
Label-permutation (Y-scrambling) significance test for the K=800 XGBoost pipeline.
Re-fits the locked model on shuffled labels to build a null AUC distribution and
derive an empirical p-value for the observed cross-validated performance.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.base import BaseEstimator, TransformerMixin


class FDRFilterTransformer(BaseEstimator, TransformerMixin):
    """NumPy-only variant of the FDR filter used in multiomics_shap_pipeline.py,
    with explicit guards for zero-variance / single-sample columns so it never
    raises mid-permutation."""

    def __init__(self, threshold=0.05):
        self.threshold = threshold
        self.selected_indices_ = None

    def fit(self, X, y):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()
        p_values = []
        for col_idx in range(X_arr.shape[1]):
            case = X_arr[y_arr == 1, col_idx]
            ctrl = X_arr[y_arr == 0, col_idx]
            if len(case) > 1 and len(ctrl) > 1 and np.var(case) + np.var(ctrl) > 0:
                _, p_val = stats.ttest_ind(case, ctrl, equal_var=False)
            else:
                p_val = 1.0
            p_values.append(p_val if not np.isnan(p_val) else 1.0)

        _, p_adj, _, _ = multipletests(p_values, method='fdr_bh')
        self.selected_indices_ = np.where(p_adj < self.threshold)[0]
        if len(self.selected_indices_) == 0:
            self.selected_indices_ = np.arange(X_arr.shape[1])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_indices_]


CONFIG = {
    "file_target": "Fonte/Path diagnoses for analysis binaria.csv",
    "file_prot": "Fonte/combat_prot_data.csv",
    "file_metab": "Fonte/combat_metab_data.csv",
    "file_rna": "Fonte/combat_vst_rna_expression.csv",
    "fdr_threshold": 0.05,
    "scale_weight": 57 / 159,
}

# Must mirror XGB_PARAMS in multiomics_shap_pipeline.py so the null distribution
# is generated with the exact same model used for the reported results.
# n_jobs=1 here (vs. -1 in the main script) since permutations are the outer loop.
XGB_PARAMS_LOCKED = dict(
    objective='binary:logistic',
    scale_pos_weight=CONFIG["scale_weight"],
    max_depth=2,
    learning_rate=0.05,
    random_state=42,
    min_child_weight=5,
    reg_alpha=5,
    reg_lambda=5,
    subsample=0.8,
    colsample_bytree=0.7,
    eval_metric='logloss',
    n_jobs=1,
)

print("Loading and aligning omics tables...")
df_Y_raw = pd.read_csv(CONFIG["file_target"]).set_index('case')
df_Y_raw.index = df_Y_raw.index.astype(str).str.strip().str.replace('-', '.', regex=False)
y_encoded = LabelEncoder().fit_transform(df_Y_raw['Condition'])
df_Y = pd.Series(y_encoded, index=df_Y_raw.index)

df_prot = pd.read_csv(CONFIG["file_prot"], index_col=0)
df_metab = pd.read_csv(CONFIG["file_metab"], index_col=0)
df_rna = pd.read_csv(CONFIG["file_rna"], index_col=0)
for df in (df_prot, df_metab, df_rna):
    df.index = df.index.astype(str).str.strip().str.replace('-', '.', regex=False)

idx = df_rna.index.intersection(df_metab.index).intersection(df_prot.index).intersection(df_Y.index)
df_X = pd.concat([df_rna.loc[idx], df_metab.loc[idx], df_prot.loc[idx]], axis=1)
df_X = df_X.loc[:, ~df_X.columns.duplicated()]

X_final = df_X.values
y_final = df_Y.loc[idx].values
print(f"Aligned dataset: X={X_final.shape[0]} samples, y={y_final.shape[0]} samples")

print("Running permutation audit for K=800...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

eval_pipeline = Pipeline([
    ('fdr', FDRFilterTransformer(threshold=CONFIG["fdr_threshold"])),
    ('sel', SelectKBest(f_classif, k=800)),
    ('scl', StandardScaler()),
    ('xgb', xgb.XGBClassifier(**XGB_PARAMS_LOCKED)),
])

# Observed score, real labels.
real_fold_aucs = []
for tr_idx, te_idx in skf.split(X_final, y_final):
    eval_pipeline.fit(X_final[tr_idx], y_final[tr_idx])
    preds = eval_pipeline.predict_proba(X_final[te_idx])[:, 1]
    real_fold_aucs.append(roc_auc_score(y_final[te_idx], preds))

real_score = np.mean(real_fold_aucs)
print(f"Observed AUC (K=800): {real_score:.4f}")

# Null distribution: refit on shuffled labels, done manually (rather than sklearn's
# permutation_test_score) to keep the exact same CV/pipeline path as the real run.
np.random.seed(42)
n_perm = 100
permuted_scores = []

print(f"Running {n_perm} label permutations...")
for i in range(n_perm):
    y_perm = np.random.permutation(y_final)
    perm_fold_aucs = []
    for tr_idx, te_idx in skf.split(X_final, y_perm):
        eval_pipeline.fit(X_final[tr_idx], y_perm[tr_idx])
        preds = eval_pipeline.predict_proba(X_final[te_idx])[:, 1]
        perm_fold_aucs.append(roc_auc_score(y_perm[te_idx], preds))
    mean_perm_auc = np.mean(perm_fold_aucs)
    permuted_scores.append(mean_perm_auc)
    print(f"  permutation {i+1}/{n_perm}: AUC = {mean_perm_auc:.4f}")

permuted_scores = np.array(permuted_scores)
pvalue = (np.sum(permuted_scores >= real_score) + 1.0) / (n_perm + 1.0)

print("\n--- permutation test results ---")
print(f"Observed AUC: {real_score:.4f}")
print(f"Permuted AUC (mean +/- SD): {permuted_scores.mean():.4f} +/- {permuted_scores.std():.4f}")
print(f"Empirical p-value: {pvalue:.4f}")
print("Result: signal exceeds the null distribution." if pvalue < 0.05 else "Result: did not beat the null distribution.")

results_path = "permutation_test_results.txt"
with open(results_path, "w", encoding="utf-8") as f:
    f.write("Permutation test results\n")
    f.write(f"Observed AUC: {real_score:.4f}\n")
    f.write(f"Permuted AUC (mean +/- SD): {permuted_scores.mean():.4f} +/- {permuted_scores.std():.4f}\n")
    f.write(f"Empirical p-value: {pvalue:.4f}\n")

# Balanced accuracy at the Youden-optimal threshold, using the same pipeline and CV split.
y_prob_cv = cross_val_predict(eval_pipeline, X_final, y_final, cv=skf, method='predict_proba', n_jobs=-1)[:, 1]
fpr, tpr, thresholds = roc_curve(y_final, y_prob_cv)
youden_threshold = thresholds[np.argmax(tpr - fpr)]
y_pred_youden = (y_prob_cv >= youden_threshold).astype(int)
balanced_accuracy = balanced_accuracy_score(y_final, y_pred_youden)

print(f"\nYouden-optimal threshold: {youden_threshold:.4f}")
print(f"Balanced accuracy at that threshold: {balanced_accuracy:.4f} ({balanced_accuracy*100:.1f}%)")
