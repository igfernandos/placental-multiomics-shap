# -*- coding: utf-8 -*-
"""
Multi-omics (RNA-seq, metabolomics, proteomics) classifier for placental dysfunction.
FDR + ANOVA feature selection, XGBoost/SHAP ranking, cross-validated evaluation,
PLS feature networks, and subgroup statistics.
"""

import os
import sys
import math
import logging
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import stats
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests
import scikit_posthocs as sp
import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, roc_auc_score, balanced_accuracy_score,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline


class FDRFilterTransformer(BaseEstimator, TransformerMixin):
    """Keeps only columns whose Welch t-test (case vs. control) survives
    Benjamini-Hochberg FDR correction. Falls back to the full column set
    if nothing passes, so downstream steps never see zero features."""

    def __init__(self, threshold=0.05):
        self.threshold = threshold
        self.selected_features_ = None

    def fit(self, X, y):
        df_X = pd.DataFrame(X)
        y_series = pd.Series(y)

        p_values = []
        for col in df_X.columns:
            case = df_X.loc[y_series == 1, col]
            ctrl = df_X.loc[y_series == 0, col]
            _, p_val = stats.ttest_ind(case, ctrl, equal_var=False)
            p_values.append(p_val)

        _, p_adj, _, _ = multipletests(p_values, method='fdr_bh')
        self.selected_features_ = df_X.columns[p_adj < self.threshold]
        if len(self.selected_features_) == 0:
            self.selected_features_ = df_X.columns

        return self

    def transform(self, X):
        return pd.DataFrame(X).iloc[:, self.selected_features_]


CONFIG = {
    "dir_fonte": "Fonte",
    "dir_plots": "Plots",
    "dir_cache": "cache_barak",
    "dir_planilhas": "Planilhas geradas",
    "dir_cytoscape": "Cytoscape",
    "file_target": "Fonte/Path diagnoses for analysis binaria.csv",
    "file_prot": "Fonte/combat_prot_data.csv",
    "file_metab": "Fonte/combat_metab_data.csv",
    "file_rna": "Fonte/combat_vst_rna_expression.csv",
    "fdr_threshold": 0.05,
    "k_features": 800,
    "scale_weight": 57 / 159,
    "group_order": ['Control', 'FGR', 'FGR+HDP', 'PTD', 'Severe PE'],
    "group_palette": ['#95a5a6', '#2980b9', '#d35400', '#16a085', '#c0392b'],  # gray/blue/orange/green/red
}

for d in [CONFIG["dir_fonte"], CONFIG["dir_plots"], CONFIG["dir_cache"], CONFIG["dir_planilhas"], CONFIG["dir_cytoscape"]]:
    os.makedirs(d, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                     datefmt="%H:%M:%S", handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'text.color': '#2c3e50',
    'axes.labelcolor': '#2c3e50',
    'xtick.color': '#2c3e50',
    'ytick.color': '#2c3e50',
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'axes.edgecolor': '#2c3e50',
    'axes.linewidth': 1.5,
    'grid.color': '#e0e0e0',
})
sns.set_theme(style="ticks", rc={'axes.facecolor': 'white', 'figure.facecolor': 'white'})

# Hyperparameters are fixed a priori (not tuned) and reused verbatim by permutation_test.py,
# so the null distribution is generated with the exact same model as the reported results.
XGB_PARAMS = dict(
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
    n_jobs=-1,
)


def identify_omics_platform(name):
    if 'df_rna_raw' in globals() and name in df_rna_raw.columns:
        return 'Transcriptomics'
    if 'df_metab_raw' in globals() and name in df_metab_raw.columns:
        return 'Metabolomics'
    if 'df_prot_raw' in globals() and name in df_prot_raw.columns:
        return 'Proteomics'
    return 'Other'


# --- data loading -----------------------------------------------------------
log.info("Loading datasets")
df_Y_raw = pd.read_csv(CONFIG["file_target"]).set_index('case')
df_Y_raw.index = df_Y_raw.index.astype(str).str.strip().str.replace('-', '.', regex=False)
le = LabelEncoder()
df_Y_raw['Target_Encoded'] = le.fit_transform(df_Y_raw['Condition'])
df_Y = df_Y_raw['Target_Encoded']

df_prot_raw = pd.read_csv(CONFIG["file_prot"], index_col=0)
df_metab_raw = pd.read_csv(CONFIG["file_metab"], index_col=0)
df_rna_raw = pd.read_csv(CONFIG["file_rna"], index_col=0)

for df in [df_prot_raw, df_metab_raw, df_rna_raw]:
    df.index = df.index.astype(str).str.strip().str.replace('-', '.', regex=False)

raw_idx = df_rna_raw.index.intersection(df_metab_raw.index).intersection(df_prot_raw.index).intersection(df_Y.index)
df_X_final = pd.concat([df_rna_raw.loc[raw_idx], df_metab_raw.loc[raw_idx], df_prot_raw.loc[raw_idx]], axis=1)
df_X_final.columns = df_X_final.columns.str.strip()
df_X_final = df_X_final.loc[:, ~df_X_final.columns.duplicated()]

X_raw_all = df_X_final.values
y_raw_all = df_Y.loc[raw_idx].values

# --- feature discovery: FDR filter + SelectKBest + XGBoost + SHAP -----------
log.info("Training XGBoost model and computing SHAP values")
X_train, X_test, y_train, y_test = train_test_split(
    X_raw_all, y_raw_all, test_size=0.2, random_state=42, stratify=y_raw_all
)

discovery_pipe = Pipeline([
    ('fdr_filter', FDRFilterTransformer(threshold=CONFIG["fdr_threshold"])),
    ('selector', SelectKBest(score_func=f_classif, k=min(CONFIG["k_features"], df_X_final.shape[1]))),
    ('scaler', StandardScaler()),
    ('xgb', xgb.XGBClassifier(**XGB_PARAMS)),
])
discovery_pipe.fit(X_train, y_train)

transform_only = Pipeline(discovery_pipe.steps[:-1])
X_test_transformed = transform_only.transform(X_test)
X_train_scaled = transform_only.transform(X_train)

shap_values = shap.TreeExplainer(discovery_pipe.named_steps['xgb']).shap_values(X_test_transformed)

fdr_mask = discovery_pipe.named_steps['fdr_filter'].selected_features_
kbest_mask = discovery_pipe.named_steps['selector'].get_support()
selected_features_names = df_X_final.columns[fdr_mask[kbest_mask]]

plt.figure(figsize=(10, 12))
shap.summary_plot(
    shap_values[1] if isinstance(shap_values, list) else shap_values,
    X_test_transformed, feature_names=selected_features_names, show=False,
)
plt.tight_layout()
plt.savefig(os.path.join(CONFIG["dir_plots"], "shap_summary_plot.png"), dpi=300, bbox_inches='tight')
plt.close()

mean_abs_shap = np.abs(shap_values[1] if isinstance(shap_values, list) else shap_values).mean(axis=0)
top_20_features_names = (
    pd.DataFrame({'Feature': selected_features_names, 'Weight': mean_abs_shap})
    .sort_values(by='Weight', ascending=False)
    .head(20)['Feature'].values
)
X_top20_raw = df_X_final[top_20_features_names].values

# --- cross-validated evaluation with Youden threshold optimization ----------
log.info("Running cross-validated evaluation with Youden threshold optimization")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pipe_800 = Pipeline([
    ('fdr_filter', FDRFilterTransformer(threshold=CONFIG["fdr_threshold"])),
    ('selector', SelectKBest(score_func=f_classif, k=min(CONFIG["k_features"], df_X_final.shape[1]))),
    ('scaler', StandardScaler()),
    ('xgb', xgb.XGBClassifier(**XGB_PARAMS)),
])

pipe_top20 = Pipeline([
    ('fdr_filter', FDRFilterTransformer(threshold=CONFIG["fdr_threshold"])),
    ('scaler', StandardScaler()),
    ('xgb', xgb.XGBClassifier(**XGB_PARAMS)),
])


def bootstrap_ci_metrics(y_data, cv_probs, threshold, n_boot=2000, seed=42, ci=95):
    """95% CI via percentile bootstrap (2000 resamples) of pooled out-of-fold
    predictions. Balanced accuracy, sensitivity and specificity are computed
    at the fixed Youden threshold."""
    rng = np.random.RandomState(seed)
    y_data = np.asarray(y_data)
    cv_probs = np.asarray(cv_probs)
    n = len(y_data)
    alpha = (100 - ci) / 2

    boot = {k: [] for k in ['auc', 'auprc', 'bacc', 'sens', 'spec']}
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, yp = y_data[idx], cv_probs[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot['auc'].append(roc_auc_score(yt, yp))
        boot['auprc'].append(average_precision_score(yt, yp))
        preds = (yp >= threshold).astype(int)
        boot['bacc'].append(balanced_accuracy_score(yt, preds))
        cm = confusion_matrix(yt, preds, labels=[0, 1])
        tn_b, fp_b, fn_b, tp_b = cm.ravel()
        boot['sens'].append(tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else np.nan)
        boot['spec'].append(tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else np.nan)

    def pct_ci(vals):
        vals = np.array(vals, dtype=float)
        vals = vals[~np.isnan(vals)]
        return np.percentile(vals, alpha), np.percentile(vals, 100 - alpha)

    return {k: pct_ci(v) for k, v in boot.items()}


def run_and_save_validation(pipe, X_data, y_data, label_suffix):
    tprs, aucs = [], []
    mean_fpr = np.linspace(0, 1, 100)
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))

    cv_probs = np.zeros(len(y_data))
    for train_idx, test_idx in skf.split(X_data, y_data):
        pipe.fit(X_data[train_idx], y_data[train_idx])
        probs = pipe.predict_proba(X_data[test_idx])[:, 1]
        cv_probs[test_idx] = probs

        fpr, tpr, _ = roc_curve(y_data[test_idx], probs)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        aucs.append(auc(fpr, tpr))
        ax_roc.plot(fpr, tpr, color='gray', alpha=0.3)

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    roc_auc_final = auc(mean_fpr, mean_tpr)

    ax_roc.plot(mean_fpr, mean_tpr, color='#2980b9', lw=2.5,
                label=r'Mean ROC (AUC = %0.2f $\pm$ %0.2f)' % (roc_auc_final, np.std(aucs)))
    ax_roc.fill_between(mean_fpr, np.maximum(mean_tpr - np.std(tprs, axis=0), 0),
                         np.minimum(mean_tpr + np.std(tprs, axis=0), 1), color='#2980b9', alpha=0.1)
    ax_roc.plot([0, 1], [0, 1], linestyle='--', color='#c0392b', label='Chance')
    ax_roc.set(xlim=[-0.05, 1.05], ylim=[-0.05, 1.05])
    ax_roc.set_xlabel('False Positive Rate', fontweight='bold', color='#2c3e50')
    ax_roc.set_ylabel('True Positive Rate', fontweight='bold', color='#2c3e50')
    ax_roc.legend(loc="lower right")
    sns.despine(ax=ax_roc)
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["dir_plots"], f"ML_Eval_1_ROC_{label_suffix}.png"), dpi=300)
    plt.close()

    auprc_final = average_precision_score(y_data, cv_probs)
    plt.figure(figsize=(8, 6))
    precision, recall, _ = precision_recall_curve(y_data, cv_probs)
    plt.plot(recall, precision, color='#8e44ad', lw=2.5, label=f'AUPRC = {auprc_final:.2f}')
    plt.xlabel('Recall', fontweight='bold', color='#2c3e50')
    plt.ylabel('Precision', fontweight='bold', color='#2c3e50')
    plt.legend(loc='lower left')
    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["dir_plots"], f"ML_Eval_2_PRC_{label_suffix}.png"), dpi=300)
    plt.close()

    fpr_global, tpr_global, thresholds_global = roc_curve(y_data, cv_probs)
    optimal_idx = np.argmax(tpr_global - fpr_global)
    optimal_threshold = thresholds_global[optimal_idx]

    cv_preds_optimal = (cv_probs >= optimal_threshold).astype(int)
    b_acc = balanced_accuracy_score(y_data, cv_preds_optimal)
    cm_abs = confusion_matrix(y_data, cv_preds_optimal)
    tn, fp, fn, tp = cm_abs.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    ci = bootstrap_ci_metrics(y_data, cv_probs, optimal_threshold, n_boot=2000, seed=42)

    metrics_path = os.path.join(CONFIG["dir_planilhas"], f"Evaluation_Metrics_{label_suffix}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=== RESULTS ===\n")
        f.write(f"Optimal Youden Threshold: {optimal_threshold:.4f}\n\n")
        f.write(f"ROC-AUC: {roc_auc_final:.4f} (95% CI: {ci['auc'][0]:.4f}-{ci['auc'][1]:.4f})\n")
        f.write(f"AUPRC: {auprc_final:.4f} (95% CI: {ci['auprc'][0]:.4f}-{ci['auprc'][1]:.4f})\n")
        f.write(f"Balanced Accuracy: {b_acc:.4f} ({(b_acc*100):.1f}%) (95% CI: {ci['bacc'][0]*100:.1f}-{ci['bacc'][1]*100:.1f}%)\n")
        f.write(f"Sensitivity (TPR): {sensitivity:.4f} ({(sensitivity*100):.1f}%) (95% CI: {ci['sens'][0]*100:.1f}-{ci['sens'][1]*100:.1f}%)\n")
        f.write(f"Specificity (TNR): {specificity:.4f} ({(specificity*100):.1f}%) (95% CI: {ci['spec'][0]*100:.1f}-{ci['spec'][1]*100:.1f}%)\n\n")
        f.write("Absolute Confusion Matrix:\n")
        f.write(f"True Negatives (TN): {tn}\n")
        f.write(f"False Positives (FP): {fp}\n")
        f.write(f"False Negatives (FN): {fn}\n")
        f.write(f"True Positives (TP): {tp}\n")

    plt.figure(figsize=(6, 5))
    cm_norm = confusion_matrix(y_data, cv_preds_optimal, normalize='true')
    ax_cm = sns.heatmap(cm_norm, annot=False, cmap="Blues", cbar=False, linewidths=1, linecolor='white')
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            value = cm_norm[i, j]
            text_color = 'white' if value > 0.5 else '#2c3e50'
            ax_cm.text(j + 0.5, i + 0.5, f"{value:.2%}", ha='center', va='center',
                       fontsize=15, fontweight='bold', color=text_color)
    ax_cm.set_ylabel('Actual', fontweight='bold', fontsize=12)
    ax_cm.set_xlabel('Predicted', fontweight='bold', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["dir_plots"], f"ML_Eval_3_CM_{label_suffix}.png"), dpi=300)
    plt.close()

    train_sizes, train_scores, test_scores = learning_curve(
        pipe, X_data, y_data, cv=skf, scoring='balanced_accuracy', n_jobs=-1,
        train_sizes=np.linspace(0.5, 1.0, 5),
    )
    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color="#c0392b", label="Training")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color="#16a085", label="Cross-validation")
    plt.xlabel('Training Examples', fontweight='bold')
    plt.ylabel('Balanced Accuracy', fontweight='bold')
    plt.legend(loc="lower right")
    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["dir_plots"], f"ML_Eval_5_LC_{label_suffix}.png"), dpi=300)
    plt.close()


run_and_save_validation(pipe_top20, X_top20_raw, y_raw_all, "Top20")
run_and_save_validation(pipe_800, X_raw_all, y_raw_all, "Full_Pipeline")

# --- PLS regression + Cytoscape export --------------------------------------
log.info("Exporting Cytoscape TSVs")
top_20_hubs = list(top_20_features_names)
pls_cache_path = os.path.join(CONFIG["dir_cache"], "modelo_pls.pkl")
recompute_pls = True

if os.path.exists(pls_cache_path):
    df_relations = joblib.load(pls_cache_path)
    if 'Feature_SHAP_Target' in df_relations.columns:
        recompute_pls = False
        log.info("PLS cache validated")
    else:
        log.info("Legacy cache schema detected, recomputing PLS regression")

if recompute_pls:
    feature_to_idx = {name: i for i, name in enumerate(selected_features_names)}
    hub_indices = [feature_to_idx[f] for f in top_20_hubs]
    pls_model = PLSRegression(n_components=5).fit(X_train_scaled, X_train_scaled[:, hub_indices])

    coef_array = np.array(pls_model.coef_).T
    if coef_array.shape != (len(top_20_hubs), len(selected_features_names)):
        coef_array = np.array(pls_model.coef_)
    df_coefs = pd.DataFrame(coef_array, index=top_20_hubs, columns=selected_features_names)
    df_relations = df_coefs.stack().reset_index()

    df_relations.columns = ['Feature_SHAP_Target', 'Feature_Predictive_X', 'Coefficient']
    df_relations['Absolute_Importance'] = df_relations['Coefficient'].abs()
    df_relations = df_relations[df_relations['Feature_SHAP_Target'] != df_relations['Feature_Predictive_X']].copy()
    joblib.dump(df_relations, pls_cache_path)

for hub in top_20_hubs[:5]:
    df_hub = (
        df_relations[df_relations['Feature_SHAP_Target'] == hub]
        .sort_values(by='Absolute_Importance', ascending=False)
        .drop_duplicates(subset=['Feature_Predictive_X'])
        .head(20)
    )
    if df_hub.empty:
        continue

    safe_name = str(hub).replace('/', '_').replace('\\', '_')
    pd.DataFrame({
        'Source': df_hub['Feature_Predictive_X'],
        'Interaction': df_hub['Coefficient'].apply(lambda x: 'Positive' if x > 0 else 'Negative'),
        'Target': df_hub['Feature_SHAP_Target'],
        'Weight': df_hub['Absolute_Importance'],
    }).to_csv(os.path.join(CONFIG["dir_cytoscape"], f"{safe_name}_Edges.tsv"), sep='\t', index=False)

    unique_nodes = list(set(df_hub['Feature_Predictive_X'].tolist() + [hub]))
    pd.DataFrame({
        'Node_ID': unique_nodes,
        'Platform': [identify_omics_platform(n) for n in unique_nodes],
        'Is_Hub': ['Yes' if n == hub else 'No' for n in unique_nodes],
    }).to_csv(os.path.join(CONFIG["dir_cytoscape"], f"{safe_name}_Nodes.tsv"), sep='\t', index=False)

# --- subgroup statistics -----------------------------------------------------
log.info("Computing subgroup statistics")
id_columns = ['Condition', 'case']

df_metab_sub = pd.read_csv('Fonte/met_20stat.csv') if os.path.exists('Fonte/met_20stat.csv') else pd.DataFrame(columns=id_columns)
df_rna_sub = pd.read_csv('Fonte/rna_20stat.csv') if os.path.exists('Fonte/rna_20stat.csv') else pd.DataFrame(columns=id_columns)

df_metab_long = (
    df_metab_sub[id_columns + [c for c in top_20_hubs if c in df_metab_sub.columns]]
    .melt(id_vars=id_columns, var_name='Feature', value_name='Expression')
    if not df_metab_sub.empty else pd.DataFrame()
)
df_rna_long = (
    df_rna_sub[id_columns + [c for c in top_20_hubs if c in df_rna_sub.columns]]
    .melt(id_vars=id_columns, var_name='Feature', value_name='Expression')
    if not df_rna_sub.empty else pd.DataFrame()
)

if os.path.exists('Fonte/prot_20stat.csv'):
    df_prot_sub = pd.read_csv('Fonte/prot_20stat.csv')
    df_prot_long = (
        df_prot_sub[id_columns + [c for c in top_20_hubs if c in df_prot_sub.columns]]
        .melt(id_vars=id_columns, var_name='Feature', value_name='Expression')
    )
else:
    log.info("Reconstructing protein subgroup data")
    prot_cols = [c for c in top_20_hubs if c in df_X_final.columns
                 and c not in df_metab_sub.columns and c not in df_rna_sub.columns]
    if prot_cols:
        df_prot_tmp = df_X_final[prot_cols].copy()
        df_prot_tmp['Condition'] = df_Y_raw.loc[df_prot_tmp.index, 'Condition']
        df_prot_tmp['case'] = df_prot_tmp.index
        df_prot_long = df_prot_tmp.melt(id_vars=id_columns, var_name='Feature', value_name='Expression')
    else:
        df_prot_long = pd.DataFrame(columns=id_columns + ['Feature', 'Expression'])

df_combined = pd.concat([df_metab_long, df_rna_long, df_prot_long], ignore_index=True)

heatmap_pvals = {}
if not df_combined.empty:
    detailed_results = []

    for feature in top_20_hubs:
        df_f = df_combined[df_combined['Feature'] == feature].dropna()
        if df_f['Condition'].nunique() < 2:
            continue

        groups = [group_data['Expression'].values for _, group_data in df_f.groupby('Condition')]
        row = {'Feature': feature, 'Kruskal_p': kruskal(*groups)[1]}

        dunn_df = sp.posthoc_dunn(df_f, val_col='Expression', group_col='Condition', p_adjust='fdr_bh')
        pvals_vs_control = {}
        if 'Control' in dunn_df.columns:
            for comp in CONFIG["group_order"]:
                if comp != 'Control' and comp in dunn_df.index:
                    pvals_vs_control[comp] = row[f'{comp}_p_val'] = dunn_df.loc['Control', comp]
        heatmap_pvals[feature] = pvals_vs_control
        detailed_results.append(row)

    pd.DataFrame(detailed_results).sort_values(by='Kruskal_p').to_csv(
        os.path.join(CONFIG["dir_planilhas"], "subgroup_analysis.csv"), index=False
    )

    # --- heatmap + boxplots --------------------------------------------------
    log.info("Generating heatmap and boxplots")
    try:
        df_heatmap_prep = df_combined.groupby(['Condition', 'Feature'])['Expression'].mean().unstack(level=0)[CONFIG["group_order"]]
        df_heatmap_rel = df_heatmap_prep.sub(df_heatmap_prep['Control'], axis=0).drop(columns=['Control'])

        annot_matrix = pd.DataFrame(index=df_heatmap_rel.index, columns=df_heatmap_rel.columns)
        for feat in df_heatmap_rel.index:
            for comp in df_heatmap_rel.columns:
                pval = heatmap_pvals.get(feat, {}).get(comp, 1.0)
                sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
                val = df_heatmap_rel.loc[feat, comp]
                annot_matrix.loc[feat, comp] = (
                    f"{val:.2f}\n{sig} " + ("↑" if val > 0 else "↓") if sig else f"{val:.2f}"
                )

        plt.figure(figsize=(10, 13))
        ax_hm = sns.heatmap(
            df_heatmap_rel, cmap="vlag", annot=annot_matrix, fmt="",
            linewidths=1.5, linecolor='white', center=0,
            cbar_kws={"shrink": .8, "label": "Log2 Fold Change vs Control"},
        )
        ax_hm.set_yticklabels(ax_hm.get_yticklabels(), fontweight='bold', fontsize=12)
        ax_hm.set_xticklabels(ax_hm.get_xticklabels(), fontweight='bold', fontsize=12)
        plt.ylabel("")
        plt.xlabel("")
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["dir_plots"], "signature_heatmap.png"), dpi=300)
        plt.close()
    except Exception as e:
        log.error(f"Heatmap error: {e}")

    df_fc = df_combined.copy()
    ctrl_means = df_fc[df_fc['Condition'] == 'Control'].groupby('Feature')['Expression'].mean()
    df_fc['Relative_Expression'] = df_fc.apply(
        lambda r: 2 ** (r['Expression'] - ctrl_means[r['Feature']]) if r['Feature'] in ctrl_means.index else np.nan,
        axis=1,
    )

    def draw_significance_bracket(ax, x1, x2, y_base, height, text):
        y_top = y_base + height
        ax.plot([x1, x1, x2, x2], [y_base, y_top, y_top, y_base], lw=1.5, color='#2c3e50')
        ax.text((x1 + x2) / 2, y_top - (height * 0.15), text, ha='center', va='bottom',
                 color='#2c3e50', fontweight='bold', fontsize=16)

    for platform_name in ['Transcriptomics', 'Metabolomics', 'Proteomics']:
        platform_hubs = [f for f in top_20_hubs if identify_omics_platform(f) == platform_name]
        if not platform_hubs:
            continue

        log.info(f"Generating distribution plots: {platform_name}")
        ncols = min(5, len(platform_hubs))
        nrows = math.ceil(len(platform_hubs) / ncols)
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(7.5 * ncols, 6.5 * nrows), sharey=False)
        axes = [axes] if len(platform_hubs) == 1 else axes.flatten()

        for i, feature in enumerate(platform_hubs):
            ax = axes[i]
            data_f = df_fc[df_fc['Feature'] == feature]
            valid_data = data_f.dropna(subset=['Relative_Expression'])

            if not valid_data.empty:
                sns.boxplot(
                    x='Condition', y='Relative_Expression', hue='Condition', data=data_f,
                    order=CONFIG["group_order"], palette=CONFIG["group_palette"], showfliers=False, width=0.5,
                    linewidth=2.5, ax=ax, legend=False, medianprops={'color': '#2c3e50'},
                )
                for patch in ax.patches:
                    r, g, b, a = patch.get_facecolor()
                    patch.set_facecolor((r, g, b, 0.4))
                    patch.set_edgecolor((r, g, b, 1.0))

                sns.stripplot(
                    x='Condition', y='Relative_Expression', hue='Condition', data=data_f,
                    order=CONFIG["group_order"], palette=CONFIG["group_palette"], alpha=0.85, jitter=0.25,
                    size=4.5, ax=ax, edgecolor='black', linewidth=0.5, legend=False,
                )

                y_max = valid_data['Relative_Expression'].max()
                y_range = y_max - valid_data['Relative_Expression'].min()
                current_y = y_max + (y_range * 0.05)
                bracket_h = y_range * 0.04
                step_y = y_range * 0.12
                idx_control = 0

                for j, comp in enumerate(CONFIG["group_order"]):
                    if comp == 'Control':
                        continue
                    pval = heatmap_pvals.get(feature, {}).get(comp, 1.0)
                    if pval < 0.05:
                        sig_mark = "***" if pval < 0.001 else "**" if pval < 0.01 else "*"
                        draw_significance_bracket(ax, idx_control, j, current_y, bracket_h, sig_mark)
                        current_y += step_y

            ax.set_title(feature, fontsize=18, fontweight='bold', pad=35, color='#2c3e50')
            ax.set_xticks(range(len(CONFIG["group_order"])))
            ax.set_xticklabels(CONFIG["group_order"], rotation=30, ha='right', fontweight='600')
            ax.set_xlabel("")
            ax.set_ylabel("Fold Change (vs Control)" if i % ncols == 0 else "", fontsize=14, fontweight='bold')
            ax.axhline(1.0, color='gray', linestyle=':', linewidth=2, zorder=0)
            sns.despine(ax=ax, trim=True, offset=10)

        for k in range(len(platform_hubs), len(axes)):
            axes[k].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["dir_plots"], f"gallery_{platform_name}.png"), dpi=300)
        plt.close()

# --- feature-count (K) optimization -----------------------------------------
k_cache_path = os.path.join(CONFIG["dir_cache"], "k_validation_results.pkl")
k_curve_path = os.path.join(CONFIG["dir_plots"], "ML_Eval_6_K_Validation_Curve.png")

if os.path.exists(k_cache_path) and os.path.exists(k_curve_path):
    log.info("K validation cache found, skipping")
else:
    log.info("Running K-hyperparameter validation")

    X_kcheck = np.array(X_raw_all)
    y_kcheck = np.array(y_raw_all).astype(np.int32).ravel()
    log.info(f"Class distribution — Control: {np.sum(y_kcheck==0)}, Dysfunction: {np.sum(y_kcheck==1)}")

    skf_k = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k_values = [10, 50, 100, 200, 500, 800, 1000, 2000, 3200]
    train_aucs, train_stds = [], []
    val_aucs, val_stds = [], []

    for k in k_values:
        fold_train_aucs, fold_val_aucs = [], []

        for tr_idx, te_idx in skf_k.split(X_kcheck, y_kcheck):
            pipe_k = Pipeline([
                ('fdr_filter', FDRFilterTransformer(threshold=CONFIG["fdr_threshold"])),
                ('selector', SelectKBest(score_func=f_classif, k=min(k, X_kcheck.shape[1]))),
                ('scaler', StandardScaler()),
                ('xgb', xgb.XGBClassifier(**XGB_PARAMS)),
            ])
            X_tr, X_te = X_kcheck[tr_idx], X_kcheck[te_idx]
            y_tr, y_te = y_kcheck[tr_idx], y_kcheck[te_idx]
            pipe_k.fit(X_tr, y_tr)

            fold_train_aucs.append(roc_auc_score(y_tr, pipe_k.predict_proba(X_tr)[:, 1]))
            fold_val_aucs.append(roc_auc_score(y_te, pipe_k.predict_proba(X_te)[:, 1]))

        train_aucs.append(np.mean(fold_train_aucs))
        train_stds.append(np.std(fold_train_aucs))
        val_aucs.append(np.mean(fold_val_aucs))
        val_stds.append(np.std(fold_val_aucs))
        log.info(f"k={k:>5}: Train AUC={train_aucs[-1]:.4f} ± {train_stds[-1]:.4f} | "
                 f"Validation AUC={val_aucs[-1]:.4f} ± {val_stds[-1]:.4f}")

    joblib.dump((train_aucs, train_stds, val_aucs, val_stds, k_values), k_cache_path)

    train_aucs, train_stds = np.array(train_aucs), np.array(train_stds)
    val_aucs, val_stds = np.array(val_aucs), np.array(val_stds)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(k_values, train_aucs, 'o-', color='#e57373', lw=2.5, label='Training', ms=7)
    ax.fill_between(k_values, train_aucs - train_stds, train_aucs + train_stds, alpha=0.15, color='#e57373')
    ax.plot(k_values, val_aucs, 's--', color='#16a085', lw=2.5, label='Cross-validation', ms=7)
    ax.fill_between(k_values, val_aucs - val_stds, val_aucs + val_stds, alpha=0.15, color='#16a085')

    best_k_idx = np.argmax(val_aucs)
    ax.axvline(x=k_values[best_k_idx], color='#95a5a6', linestyle=':', lw=2, alpha=0.8)
    ax.annotate(
        f'  Best K = {k_values[best_k_idx]}\n  Val AUC = {val_aucs[best_k_idx]:.3f}',
        xy=(k_values[best_k_idx], val_aucs[best_k_idx]),
        xytext=(k_values[best_k_idx] + 80, val_aucs[best_k_idx] - 0.015),
        fontsize=11, color='#2c3e50', fontweight='bold',
    )
    ax.set_xlabel('Number of Selected Features (K)', fontsize=12, fontweight='bold')
    ax.set_ylabel('AUC (Area Under the ROC Curve)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=12)
    sns.despine()
    plt.tight_layout()
    plt.savefig(k_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    log.info(f"Saved: {k_curve_path}")

log.info("Pipeline finished")
