# Placental Multi-Omics Classification (XGBoost + SHAP)

Analysis code and supplementary data tables for:

> Integrated Multi-Omics Classification and Explainable Predictive Modelling (SHAP) Define Key Biomarker Signatures in Placental Dysfunction
> Igor Fernando dos Santos, Carla de Moraes Salgado, Maria Cristina Cintra Gomes-Marcondes. Department of Structural and Functional Biology, Institute of Biology, University of Campinas (UNICAMP), Brazil
> [journal / DOI to be added upon publication]

## Project information

FDR + ANOVA feature selection, an XGBoost classifier, and SHAP-based feature ranking applied to a public multi-omics (transcriptomic, proteomic, metabolomic) placental dataset, to discriminate placental dysfunction (preeclampsia, fetal growth restriction, spontaneous preterm delivery) from healthy controls. Includes cross-validated evaluation, a label-permutation significance test, PLS feature-network analysis, and subgroup statistics.

The source dataset was originally described by Barak et al. (2023), *Integrated unbiased multiomics defines disease-independent placental clusters in common obstetrical syndromes*, BMC Med. 21, 349. DOI: [10.1186/s12916-023-03054-8](https://doi.org/10.1186/s12916-023-03054-8).

## Files

- `multiomics_shap_pipeline.py` — main pipeline: feature selection, XGBoost training, SHAP ranking, cross-validated evaluation (ROC/PRC/confusion matrix/learning curve), PLS network export, K-feature-count optimization, and subgroup statistics. Implements the analyses reported in the paper. The SHAP ranking shown in Figure 2 was generated with XGBoost 2.1.4; the exact ranking may vary with other versions.
- `permutation_test.py` — label-permutation (Y-scrambling) significance test for the locked K=800 model; derives the empirical p-value reported in the Results and Discussion.
- `gestational_age_analysis.py` — influence of gestational age on the 20-feature signature: comparison with preterm controls, gestational-age-adjusted models, ASCA+, and discrimination among samples of similar gestational age.
- `external_validation.py` — partial external validation of the signature's transcriptomic component (15 of the 20 features) in four independent placental datasets from the Gene Expression Omnibus: GSE203507, GSE75010, GSE114691 and GSE148241. A locked signature score and the classifier transferred from the discovery cohort are evaluated without refitting, together with per-transcript concordance and checks against gestational age. `ensembl_ids_assinatura.json` holds the gene identifier map it uses.
- `data/Table_S1_Clinical_Comparison_Original_vs_Analytic_Cohort.xlsx` — clinical characteristics of the original cohort vs. the 216-sample analytic subset used for modeling.
- `data/Table_S2_Full_PLS_Network.csv` — complete pairwise PLS correlation table (15,980 rows) underlying the feature-network figure in the paper.
- `data/Table_S3_Subgroup_Statistics_Top20.csv` — Kruskal-Wallis and Dunn's post-hoc (FDR-adjusted) statistics for the 20 SHAP-prioritized biomarkers across disease subgroups.
- `data/Table_S4_Gestational_Age_Analysis.xlsx` — results of the gestational age analysis (`gestational_age_analysis.py`).
- `data/Table_S5_External_Validation.xlsx` — results of the external validation (`external_validation.py`): ROC-AUCs in each independent dataset and the effect of each transcript.

## Running the code

```
pip install -r requirements.txt
```

The scripts expect the original Barak et al. (2023) omics tables (RNA-seq, proteomics, metabolomics, and clinical/diagnosis files) in a local `Fonte/` folder — see the file paths in `CONFIG` at the top of `multiomics_shap_pipeline.py`. These raw data files are not redistributed here; obtain them from the original study's repository.

XGBoost hyperparameters are fixed a priori (not tuned) and identical between `multiomics_shap_pipeline.py` and `permutation_test.py`, so the permutation null distribution reflects the exact same model used for the reported results.

## Citation

If you use this code, please cite the paper above. If you use the underlying dataset, please also cite Barak et al. (2023).

## License

MIT — see [LICENSE](LICENSE).
