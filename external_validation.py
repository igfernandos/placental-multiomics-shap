"""Partial external validation of the transcriptomic component of the 20-feature signature.

Of the 20 SHAP-prioritized features, 15 are transcripts; these are tested in independent placental
transcriptome datasets from GEO (proteins and metabolites have no comparable public placental data).

1. Direction of change: case vs. control effect (Cliff's delta) of each gene in each external dataset,
   compared with the direction in the discovery cohort (sign test).
2. Locked signature score: mean of the within-dataset z-scores of the available genes, each signed by its
   direction in the discovery cohort; no parameter is estimated in the external data except the z-scaling.
3. Transferred classifier: XGBoost with the paper's hyperparameters, trained on the discovery cohort with
   the genes available in each external dataset and applied unchanged to the external samples.
ROC-AUC with stratified bootstrap 95% CI.

Run from the folder that contains Fonte/ (the discovery data). The GEO files are expected in a
dados_GEO/ folder next to this script, and the gene identifier map in ensembl_ids_assinatura.json.
"""
import gzip, importlib.util, json, os, re, warnings
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.discrete.discrete_model import Logit
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
GEO, OUT = os.path.join(HERE, 'dados_GEO'), os.path.join(HERE, 'resultados')
os.makedirs(OUT, exist_ok=True)
_ga = next(p for p in (os.path.join(HERE, 'gestational_age_analysis.py'),
                       os.path.join(HERE, '..', 'placental-multiomics-shap', 'gestational_age_analysis.py'))
           if os.path.exists(p))
spec = importlib.util.spec_from_file_location('ga', _ga)
ga = importlib.util.module_from_spec(spec); spec.loader.exec_module(ga)
GENES = ['CACNA1D', 'NTRK2', 'BEST4', 'LINC00551', 'ENO1', 'ZNF718', 'LINC02481', 'CD80', 'SNHG26', 'TREM1', 'FAM89B',
         'ANTXRL', 'HOXB6', 'MTHFD2', 'CUBN']
N_BOOT = 2000


def series_meta(gse):
    meta = {}
    with gzip.open(f'{GEO}/{gse}_series_matrix.txt.gz', 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'):
                break
            if line.startswith('!Sample_'):
                k, *v = line.rstrip('\n').split('\t')
                v = [x.strip('"') for x in v]
                k = k[8:]
                if k == 'characteristics_ch1':
                    k = 'ch:' + v[0].split(':')[0]
                    v = [x.split(': ', 1)[-1] for x in v]
                meta.setdefault(k, v)
    return pd.DataFrame(meta)


def log_cpm(counts):
    counts = counts.loc[:, counts.sum() > 0]
    return np.log2(counts / counts.sum() * 1e6 + 1)


def cliff(a, b):
    u = stats.mannwhitneyu(a, b)
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


def auc_ci(y, p):
    r, b = np.random.RandomState(42), []
    for _ in range(N_BOOT):
        i = np.concatenate([r.choice(np.where(y == c)[0], (y == c).sum()) for c in (0, 1)])
        b.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(b, [2.5, 97.5])


# ---------- external datasets: expression (samples x genes, log scale), case label, group ----------
def gse203507():
    m = series_meta('GSE203507')
    m = m[m['ch:tissue'].str.contains('villous')]
    files = {f.split('_')[0]: f for f in os.listdir(f'{GEO}/GSE203507_counts')}
    c = pd.concat({a: pd.read_csv(f'{GEO}/GSE203507_counts/{files[a]}', sep='\t', header=None, index_col=0).iloc[:, 0]
                   for a in m.geo_accession}, axis=1)
    c = c[~c.index.str.startswith('__')]
    g = m.set_index('geo_accession')['ch:clinical group'].replace({'EOPE': 'PE', 'EOPE+FGR': 'PE+FGR', 'iPTB': 'Control (preterm)', 'TB': 'Control (term)'})
    gw = m.set_index('geo_accession')['ch:gestational age_at_delivery_(weeks.days)'].astype(str)
    gw = gw.map(lambda s: int(s.split('.')[0]) + (int(s.split('.')[1]) / 7 if '.' in s else 0))
    return log_cpm(c).T, g, gw


def gse75010():
    m = series_meta('GSE75010')
    e = pd.read_csv(f'{GEO}/GSE75010_complete_dataset.csv.gz', index_col=0).T
    g = m.set_index('description')['title'].str.replace(', rep.*', '', regex=True)
    g = g.map(lambda t: ('PE' if t.startswith('PE') else 'Control') + (' (preterm)' if 'pret' in t.lower() else ' (term)') + (' CH' if t.endswith('CH') else ' SGA' if t.endswith('SGA') else ''))
    gw = m.set_index('description')['ch:ga (week)'].astype(float) + m.set_index('description')['ch:ga (day)'].astype(float) / 7
    return e.loc[g.index], g, gw


def gse114691(ens):
    parts = {'Control': 'ControlONLY', 'PE': 'PEONLY', 'PE+FGR': 'PEIUGR', 'FGR': 'IUGRONLY'}
    c, g = [], {}
    for grp, f in parts.items():
        d = pd.read_csv(f'{GEO}/GSE114691_MasterCount_{f}.txt.gz', sep='\t', index_col=0)
        d.columns = [f'{grp}|{x}' for x in d.columns]
        c.append(d); g.update({x: grp for x in d.columns})
    c = pd.concat(c, axis=1).fillna(0)
    c.index = c.index.str.split('.').str[0]
    lib = c.sum()
    tx = {t: s for s, v in ens.items() for t in v['tx']}
    gene = c[c.index.isin(tx)].groupby(lambda t: tx[t]).sum()
    return np.log2(gene / lib * 1e6 + 1).T, pd.Series(g), None


def gse148241(ens):
    m = series_meta('GSE148241')
    m = m[m['ch:tissue'] == 'Placenta']
    files = {f.split('_')[0]: f for f in os.listdir(f'{GEO}/GSE148241_counts')}
    c = pd.concat({a: pd.read_csv(f'{GEO}/GSE148241_counts/{files[a]}', sep='\t', index_col=0).iloc[:, 0]
                   for a in m.geo_accession if a in files}, axis=1)
    c.index = c.index.str.split('.').str[0]
    c = c[c.index.str.startswith('ENSG')]
    e = log_cpm(c).T
    sym = {v['gene']: s for s, v in ens.items()}
    e = e[[x for x in e.columns if x in sym]].rename(columns=sym)
    g = m.set_index('geo_accession')['ch:subject status'].replace({'early-onset severe preeclampsia (EOSPE)': 'PE', 'Normal': 'Control'})
    return e, g.loc[e.index], None


if __name__ == '__main__':
    X, m = ga.load()
    y0 = m.case.values
    D = X[GENES]
    disc = pd.DataFrame([cliff(D.loc[m.case == 1, f], D.loc[m.case == 0, f]) for f in GENES], index=GENES, columns=['delta', 'p'])
    sign = np.sign(disc.delta)

    ens = json.load(open(f'{HERE}/ensembl_ids_assinatura.json'))
    data = {'GSE203507': gse203507(), 'GSE75010': gse75010(),
            'GSE114691': gse114691(ens['grch37.rest.ensembl.org']), 'GSE148241': gse148241(ens['rest.ensembl.org'])}

    rows, genes_rows, info, samples = [], [], {}, []
    for name, (E, grp, gw) in data.items():
        E.columns = E.columns.astype(str).str.strip()
        avail = [f for f in GENES if f in E.columns and E[f].std() > 0]
        case = (~grp.str.startswith('Control')).astype(int)
        comparisons = {'All cases vs all controls': grp.index}
        if name == 'GSE75010':
            comparisons = {'All PE vs all non-PE': grp.index,
                           'PE vs non-PE without SGA or CH label': grp.index[~grp.str.contains('SGA|CH') | grp.str.startswith('PE')]}
        if name == 'GSE203507':
            comparisons['Cases vs gestational-age-matched preterm controls'] = grp.index[grp != 'Control (term)']
        if gw is not None:
            comparisons['Deliveries before 37 weeks only'] = grp.index[gw.loc[grp.index] < 37]
        for g_ in sorted(set(grp[case == 1].str.replace(r' \(.*', '', regex=True))):
            comparisons[f'{g_} vs controls'] = grp.index[(case == 0) | (grp.str.replace(r' \(.*', '', regex=True) == g_)]
        info[name] = dict(groups=grp.value_counts().to_dict(), genes=avail, missing=[f for f in GENES if f not in avail])

        Z = (E[avail] - E[avail].mean()) / E[avail].std()
        score = (Z * sign[avail]).mean(axis=1)
        Xtr = (D[avail] - D[avail].mean()) / D[avail].std()
        model = xgb.XGBClassifier(**ga.XGB).fit(Xtr.values, y0)
        prob = pd.Series(model.predict_proba(Z.values)[:, 1], Z.index)
        samples.append(pd.DataFrame({'dataset': name, 'group': grp, 'case': case, 'GA': gw.loc[grp.index] if gw is not None else np.nan,
                                     'score': score.loc[grp.index], 'xgb': prob.loc[grp.index]}))

        for label, idx in comparisons.items():
            y = case.loc[idx].values
            if y.min() == y.max():
                continue
            r = dict(dataset=name, comparison=label, cases=int(y.sum()), controls=int((1 - y).sum()), n_genes=len(avail))
            for k, p in (('score', score), ('xgb', prob)):
                a, lo, hi = auc_ci(y, p.loc[idx].values)
                r.update({f'{k}_auc': a, f'{k}_lo': lo, f'{k}_hi': hi, f'{k}_p': stats.mannwhitneyu(p.loc[idx][y == 1], p.loc[idx][y == 0]).pvalue})
            if label.startswith('All') or label == 'All cases vs all controls':
                d = [cliff(E.loc[idx, f][y == 1], E.loc[idx, f][y == 0]) for f in avail]
                same = int(sum(np.sign(a) == sign[f] for (a, _), f in zip(d, avail)))
                r.update(concordant=same, sign_p=stats.binomtest(same, len(avail), 0.5, alternative='greater').pvalue)
                q = ga.fdr([p for _, p in d])
                genes_rows += [dict(dataset=name, gene=f, delta_external=a, p=p, q=qq, delta_discovery=disc.delta[f],
                                    concordant=bool(np.sign(a) == sign[f])) for f, (a, p), qq in zip(avail, d, q)]
            if gw is not None:
                g_ = gw.loc[idx].values
                r['GA_cases'] = f'{g_[y == 1].mean():.1f}'
                r['GA_controls'] = f'{g_[y == 0].mean():.1f}'
                r['GA_alone_auc'] = roc_auc_score(y, -g_)
                # does the score add information beyond gestational age? likelihood-ratio test, logistic models
                for k, p in (('score', score), ('xgb', prob)):
                    s_ = stats.zscore(p.loc[idx].values)
                    base = Logit(y, np.column_stack([np.ones(len(y)), g_])).fit(disp=0)
                    full = Logit(y, np.column_stack([np.ones(len(y)), g_, s_])).fit(disp=0)
                    r[f'{k}_GAadj_OR'] = np.exp(full.params[2])
                    r[f'{k}_GAadj_p'] = stats.chi2.sf(2 * (full.llf - base.llf), 1)
            rows.append(r)

    res, genes = pd.DataFrame(rows), pd.DataFrame(genes_rows)
    disc.to_csv(f'{OUT}/discovery_direction.csv')
    res.to_csv(f'{OUT}/auc_external.csv', index=False)
    pd.concat(samples).rename_axis('sample').to_csv(f'{OUT}/scores_external.csv')
    genes.to_csv(f'{OUT}/genes_external.csv', index=False)
    json.dump(info, open(f'{OUT}/datasets.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(json.dumps(info, indent=0))
    print(res.round(3).to_string())
    print(genes.pivot(index='gene', columns='dataset', values='delta_external').round(2).assign(discovery=disc.delta.round(2)).to_string())
    print(genes.pivot(index='gene', columns='dataset', values='q').round(3).to_string())
