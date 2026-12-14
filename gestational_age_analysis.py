"""Gestational-age analysis of the 20-feature placental signature.

1. Direct comparison of preterm controls with cases delivered at the same gestational age.
2. Per-feature linear models adjusted for gestational age (HC3 standard errors).
3. ASCA+ (group + gestational age; sum coding; scaling by the control SD) with Freedman-Lane
   permutation of reduced-model residuals (F-ratio) and bootstrap intervals for the loadings.
4. Discrimination of the classifiers among gestational-age-matched samples.

Run from the folder that contains Fonte/. Usage: python gestational_age_analysis.py <output_dir>
"""
import json, os, sys, warnings
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

OUT = sys.argv[1] if len(sys.argv) > 1 else 'gestational_age_results'
os.makedirs(OUT, exist_ok=True)
TOP20 = ['CACNA1D', 'NTRK2', 'BEST4', 'LINC00551', '4-hydroxy-nonenal-glutathione', 'ENO1',
         "guanosine 5'-diphospho-fucose", 'ZNF718', 'LINC02481', 'CD80', 'SNHG26', 'TREM1', 'FAM89B',
         'X-24546', 'AFP', 'ANTXRL', 'HOXB6', 'MTHFD2', 'CUBN', 'X-21410']
GROUPS = ['Control', 'FGR', 'Severe PE', 'FGR+HDP', 'sPTD']
WINDOW, OVERLAP = (35, 37), 35.5      # weeks; no control was delivered before 35.5 weeks
N_PERM, N_BOOT = 9999, 2000
XGB = dict(objective='binary:logistic', scale_pos_weight=57 / 159, max_depth=2, learning_rate=0.05,
           random_state=42, min_child_weight=5, reg_alpha=5, reg_lambda=5, subsample=0.8,
           colsample_bytree=0.7, eval_metric='logloss', n_jobs=1)


def clean_ids(x):
    return pd.Index(x.astype(str)).str.strip().str.replace('-', '.', regex=False)


def fdr(p):
    return multipletests(p, method='fdr_bh')[1]


def load():
    omics = [pd.read_csv(f'Fonte/{f}', index_col=0) for f in
             ('combat_vst_rna_expression.csv', 'combat_metab_data.csv', 'combat_prot_data.csv')]
    dx = pd.read_csv('Fonte/Path diagnoses for analysis.csv').set_index('case')
    clin = pd.read_excel('Fonte/Primary clinical variables clustered.xlsx', sheet_name=0).iloc[1:]
    clin = clin.set_index(clin.columns[0])
    for d in (*omics, dx, clin):
        d.index = clean_ids(d.index)
    clin = clin[~clin.index.duplicated()]
    idx = omics[0].index.intersection(omics[1].index).intersection(omics[2].index).intersection(
        clean_ids(pd.read_csv('Fonte/Path diagnoses for analysis binaria.csv')['case']))
    X = pd.concat([d.loc[idx] for d in omics], axis=1)
    X.columns = X.columns.str.strip()
    X = X.loc[:, ~X.columns.duplicated()]
    m = pd.DataFrame({'source_group': dx.Condition.loc[idx], 'GA': clin.WksGest.loc[idx].astype(float),
                      'labour': clin['Labor/no labor'].loc[idx].astype(str),
                      'delivery': clin.FDELTYPE.loc[idx].astype(str), 'sex': clin.InfSex.loc[idx].astype(str)})
    m['group'] = m.source_group.replace({'Control PTD': 'Control', 'PTD': 'sPTD'})
    m['case'] = (m.group != 'Control').astype(int)
    return X, m


def two_group(Z, a, b):
    r = []
    for f in TOP20:
        u = stats.mannwhitneyu(Z.loc[a, f], Z.loc[b, f])
        r.append((2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue))
    r = pd.DataFrame(r, index=TOP20, columns=['delta', 'p'])
    r['q'] = fdr(r.p)
    return r


def adjusted(Z, m, covariates=()):
    r = []
    for f in TOP20:
        base = np.column_stack([np.ones(len(m)), m.case])
        cols = [base, m.GA - m.GA.mean()] + [(m[c] == m[c].iloc[0]).astype(float) for c in covariates]
        y = Z.loc[m.index, f].values
        a, b = OLS(y, base).fit(cov_type='HC3'), OLS(y, np.column_stack(cols)).fit(cov_type='HC3')
        ca, cb = a.conf_int(), b.conf_int()
        r.append((a.params[1], *ca[1], a.pvalues[1], b.params[1], *cb[1], b.pvalues[1], b.params[2], *cb[2], b.pvalues[2]))
    r = pd.DataFrame(r, index=TOP20, columns=[f'{k}_{s}' for k in ('unadj', 'adj', 'GA') for s in ('b', 'lo', 'hi', 'p')])
    for k in ('unadj', 'adj', 'GA'):
        r[f'{k}_q'] = fdr(r[f'{k}_p'])
    return r


def sum_coding(g):
    X = np.array([[float(v == k) for k in GROUPS[:-1]] for v in g])
    X[np.asarray(g) == GROUPS[-1]] = -1
    return X


def asca_blocks(X, m):
    Y = X.loc[m.index, TOP20]
    Y = ((Y - Y.mean()) / Y[m.case == 0].std()).values
    return Y, {'Group': sum_coding(m.group), 'Gestational age': (m.GA - m.GA.mean()).values[:, None]}


def asca_test(X, m, interaction=False):
    Y, B = asca_blocks(X, m)
    if interaction:
        B['Group x gestational age'] = B['Group'] * B['Gestational age']
    one = np.ones((len(m), 1))
    full = np.hstack([one, *B.values()])
    Hf = full @ np.linalg.pinv(full)
    sse, sst = ((Y - Hf @ Y) ** 2).sum(), ((Y - Y.mean(0)) ** 2).sum()
    rng, out = np.random.default_rng(1), {}
    for k in list(B)[2:] if interaction else B:
        red = np.hstack([one, *[v for q, v in B.items() if q != k]])
        Hr = red @ np.linalg.pinv(red)
        er = Y - Hr @ Y
        dfk, dfe = B[k].shape[1], len(m) - full.shape[1]
        F = (((er ** 2).sum() - sse) / dfk) / (sse / dfe)
        # projections through orthonormal bases: same sums of squares as refitting both models
        Qr, Qf, total, hits = np.linalg.qr(red)[0].T, np.linalg.qr(full)[0].T, (er ** 2).sum(), 0
        for _ in range(N_PERM):
            Yp = er[rng.permutation(len(m))]
            a, b = total - ((Qr @ Yp) ** 2).sum(), total - ((Qf @ Yp) ** 2).sum()
            hits += ((a - b) / dfk) / (b / dfe) >= F
        out[k] = dict(variance_pct=100 * ((er ** 2).sum() - sse) / sst, F=F, p=(hits + 1) / (N_PERM + 1))
    out['Residual'] = dict(variance_pct=100 * sse / sst)
    return out


def asca_fit(X, m):
    Y, B = asca_blocks(X, m)
    D = np.hstack([np.ones((len(m), 1)), *B.values()])
    b = np.linalg.lstsq(D, Y, rcond=None)[0]
    M = B['Group'] @ b[1:5]
    M = M - M.mean(0)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    v = Vt[0] * np.sign(Vt[0][TOP20.index('TREM1')])
    return v, s ** 2 / (s ** 2).sum(), M, Y - D @ b, b[5]


def out_of_fold(X, m):
    y, A, top = m.case.values, X.values, X[TOP20].values
    P = {'800-feature pipeline': np.zeros(len(y)), 'Top-20 signature': np.zeros(len(y)),
         'Top-20 signature, gestational age regressed out': np.zeros(len(y))}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(A, y):
        def selected(M, k=None):
            q = fdr(stats.ttest_ind(M[tr][y[tr] == 1], M[tr][y[tr] == 0], equal_var=False).pvalue)
            a, b = M[tr][:, q < .05], M[te][:, q < .05]
            if k:
                s = SelectKBest(f_classif, k=min(k, a.shape[1])).fit(a, y[tr])
                a, b = s.transform(a), s.transform(b)
            s = StandardScaler().fit(a)
            return s.transform(a), s.transform(b)
        # gestational-age slope estimated in the training fold only, with case status in the model
        g = m.GA.values
        slope = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), y[tr], g[tr]]), top[tr], rcond=None)[0][2]
        for name, (a, b) in zip(P, (selected(A, 800), selected(top), selected(top - np.outer(g, slope)))):
            P[name][te] = xgb.XGBClassifier(**XGB).fit(a, y[tr]).predict_proba(b)[:, 1]
    P['Gestational age alone'] = -m.GA.values
    return P


def auc_ci(y, p):
    r, b = np.random.RandomState(42), []
    for _ in range(N_BOOT):
        i = np.concatenate([r.choice(np.where(y == c)[0], (y == c).sum()) for c in (0, 1)])
        b.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(b, [2.5, 97.5])


if __name__ == '__main__':
    X, m = load()
    ctrl = m.index[m.case == 0]
    Z = (X[TOP20] - X.loc[ctrl, TOP20].mean()) / X.loc[ctrl, TOP20].std()
    pc = m.index[m.source_group == 'Control PTD']
    win = m.index[(m.case == 1) & (m.GA >= WINDOW[0]) & (m.GA < WINDOW[1])]
    full = two_group(Z, m.index[m.case == 1], ctrl)
    matched = {'All cases': two_group(Z, win, pc)}
    for g in GROUPS[1:]:
        matched[g] = two_group(Z, [i for i in win if m.group[i] == g], pc)
    healthy = two_group(Z, pc, m.index[m.source_group == 'Control'])
    late = m[m.GA >= OVERLAP]
    reg = {'all': adjusted(Z, m), 'covariates': adjusted(Z, m, ('labour', 'delivery', 'sex')), 'overlap': adjusted(Z, late)}
    asca = {'all': asca_test(X, m), 'overlap': asca_test(X, late),
            'interaction_all': asca_test(X, m, True), 'interaction_overlap': asca_test(X, late, True)}
    v, ev, M, E, ga = asca_fit(X, m)
    X20 = X[TOP20]
    rng, bg, ba = np.random.default_rng(7), [], []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(np.where(m.group == g)[0], (m.group == g).sum()) for g in GROUPS])
        a = asca_fit(X20.iloc[i].reset_index(drop=True), m.iloc[i].reset_index(drop=True))
        bg.append(a[0] * np.sign(a[0] @ v)); ba.append(a[4])
    load_ = pd.DataFrame({'group_PC1': v, 'group_lo': np.percentile(bg, 2.5, 0), 'group_hi': np.percentile(bg, 97.5, 0),
                          'GA': ga, 'GA_lo': np.percentile(ba, 2.5, 0), 'GA_hi': np.percentile(ba, 97.5, 0)}, index=TOP20)
    P = out_of_fold(X, m)
    y = m.case.values
    sets = {'Whole cohort': np.ones(len(m), bool), 'Matched, 35.0-36.9 weeks': m.index.isin(win.union(pc)),
            'All samples from 35.5 weeks': (m.GA >= OVERLAP).values}
    auc = pd.DataFrame([dict(model=k, samples=s, cases=int(y[q].sum()), controls=int((1 - y[q]).sum()),
                             **dict(zip(('auc', 'lo', 'hi'), auc_ci(y[q], p[q]))))
                        for k, p in P.items() for s, q in sets.items()])
    info = dict(n_window=m.group[win].value_counts().to_dict(), ga_window=[m.GA[win].mean(), m.GA[win].std()],
                ga_pc=[m.GA[pc].mean(), m.GA[pc].std(), m.GA[pc].min(), m.GA[pc].max()],
                ga_p=stats.mannwhitneyu(m.GA[win], m.GA[pc]).pvalue, below=int((m.GA < OVERLAP).sum()),
                explained=ev[:3].tolist(), asca=asca)
    json.dump(info, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
    pd.to_pickle(dict(X=X[TOP20], Z=Z, m=m, full=full, matched=matched, healthy=healthy, reg=reg, asca=asca, load=load_,
                      auc=auc, scores=pd.Series((M + E) @ v, m.index), means=pd.Series(M @ v, m.index), ev=ev, win=win, pc=pc), f'{OUT}/results.pkl')
    print(json.dumps(info, indent=0, default=float)); print(auc.round(3).to_string())
    print(matched['All cases'].assign(full=full.delta).round(4).to_string()); print(healthy.round(3).sort_values('p').head(5).to_string())
    for k, r in reg.items():
        print(k, 'retained', (r.adj_q < .05).sum(), list(r.index[r.adj_q >= .05]), '| GA', (r.GA_q < .05).sum(), list(r.index[r.GA_q < .05]))
