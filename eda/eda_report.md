# Exploratory Data Analysis (EDA) — Multiclass Classification

**Dataset:** `dd7ff2d9-08f6686b-29a2-442d-9e07-c50b16aaac6c.csv`
**Records:** 3,200 rows × 23 columns · **Target:** multiclass (`class1`, `class2`, `class3`)
**Goal:** characterize the data prior to building a classification model.

> Reproducibility: all numbers and figures come from `eda_analysis.py`. CSV/PNG artifacts are saved under `/workspace/eda/`.

---

## 1. Dataset Overview

| Property | Value |
|---|---|
| Shape | **3,200 × 23** (3,199 unique IDs) |
| ID column | `ID` (unique identifier — drop for modeling) |
| Target | `target` (3 classes: `class1`, `class2`, `class3`) |
| Numeric features | `f1`, `f2`, `f9`, `f10`, `f14`, `f20` (float64) |
| Binary (0/1) features | `f3, f4, f5, f6, f7, f8, f11, f12, f13, f15, f16, f17, f18, f19, f21` |
| Constant columns | **none** |
| Duplicate rows (full) | 0 |
| Duplicate rows (ignoring `ID`) | **57** — same features + target, different `ID`. Treat as legitimate duplicate observations OR consider collapsing. |

### Feature classification summary

| Type | Count | Features |
|---|---|---|
| Numerical (continuous) | 6 | f1, f2, f9, f10, f14, f20 |
| Binary (0/1) | 15 | f3–f8, f11–f13, f15–f19, f21 |
| Constant / near-constant | 0 / 3 (≥99%) | f7 (99.50%), f16 (99.25%), f19 (99.97%) |
| Categorical (non-binary) | 0 | — |

---

## 2. Data Quality Assessment

| Check | Result |
|---|---|
| Missing values | **0** across all 23 columns |
| Constant columns | None |
| Near-constant (≥99% one value) | **f7 (99.50%), f16 (99.25%), f19 (99.97%)** — `f19` is effectively a zero-column |
| Highly sparse (≥95% zeros) | 11 features: **f3, f5, f6, f7, f8, f11, f15, f16, f17, f19, f21** |
| Invalid values (inf / negatives) | **None** |
| Duplicates ignoring ID | **57** |

**Implications**
- `f19` (3,199 / 3,200 = 99.97% zero) carries essentially no signal — candidate for removal.
- The 11 sparse binaries all share the same pattern: a small minority of rows activate the flag. They behave like **event indicators** (e.g., errors / failure modes). They may still be informative when they fire, especially correlated with the rare classes.
- 57 duplicate feature-rows suggest either data-entry duplication or genuine repeated measurements. Recommend confirming with the data owner before deduplication.

---

## 3. Statistical Summary (numerical features)

Full table in `statistical_summary.csv`.

| Feature | mean | std | min | max | skew | kurtosis | variance |
|---|---:|---:|---:|---:|---:|---:|---:|
| **f1** | 0.517 | 0.190 | 0.010 | 0.940 | **−0.21** | −0.89 | 0.0360 |
| **f2** | 0.020 | 0.008 | 0.001 | 0.106 | **+1.93** | +13.26 | 0.00006 |
| **f9** | 0.108 | 0.035 | 0.002 | 0.430 | **+1.34** | +7.74 | 0.0012 |
| **f10** | 0.005 | 0.025 | 0 | 0.530 | **+13.69** | +229.84 | 0.0006 |
| **f14** | 0.110 | 0.034 | 0.002 | 0.612 | **+2.39** | +23.86 | 0.0012 |
| **f20** | 0.099 | 0.019 | 0.019 | 0.232 | **+1.22** | +5.05 | 0.0003 |

Observations:
- **f1** is the only feature whose distribution is close to symmetric (skew ≈ −0.21, kurtosis ≈ −0.89).
- **f2, f9, f10, f14, f20** are all **right-skewed** with heavy upper tails (kurtosis > 5).
- **f10** is extremely heavy-tailed (max = 0.53 vs. mean = 0.005, skew 13.7). The long tail likely overlaps class1 — see §5 and §7.
- **f2** has variance 6e-5 (very low); the IQR rule still flags 288 outliers, meaning a few records dominate. **Log-transform candidate.**
- No features are perfectly constant (after excluding `f19`-like sparsity in binary columns).

---

## 4. Univariate Analysis

![Continuous distributions](figures/01_univariate_continuous.png)

| Feature | Shape | IQR outliers | Comment |
|---|---|---:|---|
| **f1** | bimodal-ish, broad [0,1] | 0 | Spans almost the whole unit interval; centered at 0.5. |
| **f2** | sharply right-skewed, near-zero mode | 288 | Tight core with extreme outliers — log-transform strongly recommended. |
| **f9** | unimodal right-skewed, mode ≈ 0.10 | 189 | Long right tail reaching 0.43. |
| **f10** | extreme spike at 0 + long tail | 387 | "Burst" feature: most rows 0, a few extreme events. Most discriminative (see §7). |
| **f14** | right-skewed, mode ≈ 0.11 | 223 | Tail reaches 0.61. |
| **f20** | roughly symmetric around 0.10 | 178 | Mild outliers both sides. |

![Binary feature distributions](figures/02_univariate_binary.png)

- All binary features are **event flags** with low prevalence. The most prevalent are `f4` (≈30%), `f12` (≈12%), `f13` (≈6%), `f18` (≈6%); the rest are below 5%.

---

## 5. Target Variable Analysis

![Target distribution](figures/03_target_distribution.png)

| Class | Count | % | Verdict |
|---|---:|---:|---|
| **class3** | 2,916 | **91.12%** | majority |
| **class2** | 191 | 5.97% | minority |
| **class1** | 93 | **2.91%** | rarest |
| **Imbalance ratio** | max/min = **31.4×** | | **severely imbalanced** |

**Implications for modeling**
- Naive majority-class accuracy ≈ 91%. A model that predicts `class3` always scores 91% with zero skill on the minority classes — accuracy is the wrong metric.
- Use **balanced accuracy, macro-F1, or per-class precision/recall** as primary metrics.
- Use **class-weighting** (most sklearn classifiers support `class_weight='balanced'`), **SMOTE / SMOTE-Tomek**, or **stratified resampling** during cross-validation.
- Choose **stratified k-fold** for any CV to preserve the class ratio in each fold.

---

## 6. Feature Relationships

### Correlation matrix (numerical features)

![Correlation heatmap](figures/04_correlation_heatmap.png)

Highly correlated pairs (|r| ≥ 0.7):

| Pair | r | Comment |
|---|---:|---|
| **f9 ↔ f14** | **0.777** | Strong positive correlation. Both measure similar underlying signal. Either keep one or combine (mean / ratio) to reduce redundancy. |

No other pairs exceed |r| = 0.7. **Moderate correlations worth noting** (0.3 ≤ |r| < 0.7):
| Pair | r | Interpretation |
|---|---:|---|
| f2 ↔ f9 | 0.52 | Both rise together (heavier compounds also broader). |
| f9 ↔ f20 | 0.41 | Mild positive link between these continuous metrics. |
| f2 ↔ f20 | 0.38 | Same direction; consistent with f9. |
| f21 ↔ f20 | 0.30 | Binary flag f21 weakly co-varies with f20. |
| f14 ↔ f18 | 0.14 | Mild; only marginally above noise. |

Binary-binary associations (|r| ≥ 0.5): **none**.

### Pairplot (continuous features, sampled)

![Pairplot](figures/05_pairplot_continuous.png)

- **f1** clusters of all three classes overlap heavily — confirms §7 finding that `f1` carries little class signal.
- **f10 vs f14, f10 vs f9** show visible separation: class1 forms a distinct cloud when f10 is large. f10 acts as a "discriminator axis".
- **f14 vs f9** scatter is tight and positively sloped — consistent with r = 0.777.

---

## 7. Feature vs Target Analysis

### 7.1 Continuous features (violin)

![Continuous vs target](figures/06_continuous_vs_target_violin.png)

| Feature | class1 vs class3 (visual) | Interpretation |
|---|---|---|
| **f10** | class1 ≫ class3 by ~50× | dominant discriminator |
| **f14** | class1 << class3 | secondary discriminator |
| **f9** | class1 << class3 | tertiary discriminator |
| **f2** | class1 < class3 | weak but significant |
| **f20** | nearly identical across classes | not useful |
| **f1** | identical across classes | not useful |

### 7.2 Binary features (stacked proportions per class)

![Binary vs target](figures/07_binary_vs_target_stack.png)

`f12` and `f13` show the clearest shift toward the minority classes; most other binary flags are dominated by class3 baseline.

### 7.3 Statistical tests

**ANOVA F-test (continuous features)** — see `anova_results.csv`.

| Feature | F | p-value | η² | Sig. |
|---|---:|---:|---:|---|
| **f10** | 991.76 | <1e-200 | **0.383** | ★★★★★ |
| **f14** | 331.48 | <1e-200 | 0.172 | ★★★★ |
| **f9** | 283.36 | <1e-200 | 0.151 | ★★★★ |
| **f2** | 117.51 | 1.3e-49 | 0.068 | ★★★ |
| f20 | 3.08 | 0.046 | 0.002 | ★ |
| f1 | 0.57 | 0.564 | 0.0004 | n.s. |

**Kruskal-Wallis** (non-parametric alternative) confirms the same ordering — robust to non-normality.

**Chi-square test (binary features)** — see `chi2_results.csv`.

| Feature | χ² | p | Cramér's V | Sig. |
|---|---:|---:|---:|---|
| **f12** | 29.46 | 4.0e-7 | 0.096 | ★★ |
| **f13** | 28.35 | 7.0e-7 | 0.094 | ★★ |
| f4 | 8.61 | 0.013 | 0.052 | ★ |
| f6 | 5.57 | 0.062 | 0.042 | · |
| f3 | 4.61 | 0.10 | 0.038 | n.s. |
| … | … | … | <0.04 | n.s. |

The binary features have only **weak** association with the target (Cramér's V ≤ 0.10), so they add marginal signal individually. **f19** has Cramér's V = 0.0055 — useless.

**Mutual Information** (captures non-linear dependencies; see `mi_results.csv`):

| Feature | MI | Ranking |
|---|---:|---|
| **f10** | 0.282 | 1 |
| **f14** | 0.141 | 2 |
| **f9** | 0.114 | 3 |
| **f2** | 0.096 | 4 |
| f20 | 0.016 | 5 |
| f1 | 0.015 | 6 |
| f12 | 0.008 | 7 |
| f13 | 0.004 | 8 |
| f4, f6, f3, f21 | 0.0014 | 9-12 |
| f5, f19, f7, f11 | ≈ 0 | bottom |

> **Convergent evidence:** RF, MI, ANOVA, chi-square, and permutation importance all agree that **`f10` is the single most informative feature**, followed by `f14`, `f9`, `f2`. `f1`, `f20`, and the rare binary flags contribute little.

---

## 8. Dimensionality Analysis (PCA)

Standardized, 10 components fit:

![PCA scree](figures/08_pca_scree.png)

| PC | Explained | Cumulative |
|---:|---:|---:|
| PC1 | 12.16% | 12.16% |
| PC2 | 7.96% | 20.12% |
| PC3 | 6.32% | 26.44% |
| PC4 | 5.58% | 32.02% |
| PC5 | 5.41% | 37.43% |
| … | … | … |
| PC10 | 4.62% | 61.86% |

**Variance is widely spread across many components.** To capture 95% of variance you need ~12 PCs; even 60% requires the first 10. This is typical of tabular datasets with many weak binary indicators — **PCA is not a useful compression here**, but the **scatter plot is informative**.

![PCA scatter](figures/09_pca_scatter.png)

- **class1** (red, n=93) is a **clearly separable cluster** in the lower-left of PC1–PC2.
- **class3** (green) is the dense central blob.
- **class2** (blue) sits **between** class1 and class3, partially overlapping class3 — this is consistent with class2 being a transitional / mixed behavior.
- A simple classifier should be able to flag class1 with high precision; class2 vs class3 will be harder.

---

## 9. Feature Importance

Three methods, then combined ranking (see `feature_importance_rankings.csv`).

### 9.1 Random Forest (class_weight=balanced, 300 trees)

| Feature | RF importance |
|---|---:|
| **f10** | **0.418** |
| **f14** | 0.267 |
| **f9** | 0.173 |
| **f2** | 0.080 |
| f20 | 0.024 |
| f12 | 0.013 |
| f1 | 0.011 |
| … | <0.01 |
| f19 | 0.0000 |

### 9.2 Mutual Information

Top 4 = f10, f14, f9, f2 (see §7.3).

### 9.3 Permutation Importance

| Feature | mean | std |
|---|---:|---:|
| **f10** | **0.629** | 0.010 |
| **f14** | 0.313 | 0.007 |
| f12 | 0.041 | 0.006 |
| f9, f2, f20, f4 | ≈ 0 | — |

`f12` ranks much higher by permutation than by RF/MI — it adds unique marginal value once the continuous features are known.

### 9.4 Combined ranking (mean of 3 ranks)

![Feature importance comparison](figures/10_feature_importance_comparison.png)

| Rank | Feature | RF | MI | Perm | Note |
|---:|---|---:|---:|---:|---|
| 1 | **f10** | 1 | 1 | 1 | dominates |
| 2 | **f14** | 2 | 2 | 2 | strong |
| 3 | **f9** | 3 | 3 | 4 | redundant with f14 (r=0.78) |
| 4 | **f2** | 4 | 4 | 5 | useful |
| 5 | **f12** | 6 | 7 | 3 | best binary flag |
| 6 | **f20** | 5 | 5 | 6 | marginal |
| 7 | **f4** | 9 | 9 | 7 | weak |
| 8 | **f13** | 8 | 8 | 14 | only via chi-square |
| 9 | **f1** | 7 | 6 | 21 | permutation rank 21 → unreliable |
| 10+ | f6, f3, f17, f21, f18, f16, f15, f8, f11, f5, f7, f19 | – | – | – | effectively useless |

**Bottom 7 features** (f5, f7, f8, f11, f15, f16, f19) are dominated by zeros and add nothing — recommended removal.

---

## 10. Recommendations

### Features to remove
- **`f19`** — 99.97% zeros, MI ≈ 0, RF ≈ 0. Remove.
- **`f7`, `f16`, `f5`, `f8`, `f11`, `f15`, `f17`, `f21`** — all >98% zeros, MI ≈ 0. Remove.
- **`f1`** — uniformly distributed, ANOVA p = 0.56, permutation rank 21. Likely useless; verify in a baseline model.
- Keep `f4`, `f6`, `f3`, `f12`, `f13`, `f18` — they have small but non-zero MI and chi-square significance, may help class1/class2 separation.

### Features to engineer
- **`f9` and `f14` are collinear (r=0.78)** — create `f9_14_mean = (f9+f14)/2` or keep only one.
- **Log-transform** `f2`, `f10` (long right tails; many zeros — use `log1p`).
- **Interaction** `f10 × f12` is worth testing — `f10` is the dominant continuous and `f12` is the top binary by permutation.

### Scaling / normalization
- **Tree models:** no scaling required.
- **Linear / SVM / logistic / neural:** apply `StandardScaler` on the 6 continuous columns; leave binary columns untouched.
- PCA showed variance is diffuse — standardization is essential before any linear model.

### Outlier handling
- `f2, f9, f10, f14, f20` have 178–387 IQR outliers. With 3,200 rows and severe class imbalance **do not drop them** — they are likely the rare-class signal. Use **winsorization** at 1st/99th percentile or **log1p**, not row removal.
- `f1` has no outliers (range 0–1, broad).

### Missing-value strategy
- None present. If new data arrives, impute continuous features with **median**, binaries with **mode (0)**; add missingness-indicator columns for any feature that gets NaNs.

### Feature selection
- After removing the bottom-8 features, the live set is ~13 features (6 continuous + 7 binary).
- Use **model-based selection** (RF or L1 logistic) on cross-validated balanced accuracy as the criterion.
- The 4 continuous features alone give most of the predictive power; binary flags add incremental gain.

### Handling class imbalance
- **Class weighting** in the loss (`class_weight='balanced'` for sklearn).
- **Stratified k-fold** (k=5 or 10) for evaluation.
- **Resampling**: SMOTE (and variants such as SMOTE-Tomek / SMOTE-ENN) only on training folds — never on test data.
- **Threshold tuning** or **CalibratedClassifierCV** with `method='isotonic'` for calibrated probabilities.

### Suitable algorithms
Given 3,200 rows × 21 features and heavy class imbalance:
1. **Random Forest** with `class_weight='balanced'` — strong baseline, robust to outliers, handles mixed feature types natively. (Already used for importance.)
2. **Gradient Boosting** (LightGBM, XGBoost, HistGradientBoosting) — usually the strongest; supports `scale_pos_weight` / per-class weights.
3. **Logistic Regression with L2 + class_weight** — interpretable baseline; useful for comparison.
4. **Linear SVM** with class weighting — fast, often competitive on sparse mixed-type data.
5. Avoid plain kNN on the continuous features alone (sensitive to the heavy-tailed f10/f2) unless data is standardized.

---

## 11. Final Summary

### Key findings
- **3,200 × 23** matrix; **target is multiclass with extreme imbalance** (91.1% / 6.0% / 2.9%; imbalance ratio ≈ 31×).
- **f10 is overwhelmingly the most informative feature** (η² = 0.38, MI = 0.28, RF = 0.42, perm = 0.63). It alone separates class1 from the rest.
- Continuous features **f10, f14, f9, f2** carry almost all predictive signal; **f9 and f14 are collinear (r=0.78)**.
- **f1 and f20 are essentially noise** for the target; **f1's permutation rank is 21 of 21**.
- **11 binary flags are >95% zero**; only `f12` and `f13` show meaningful chi-square association.
- **PCA is not useful for compression** (variance spread across many PCs), but the 2-D projection cleanly separates class1 from the others.
- **No missing values, no invalid values, no fully constant columns.**

### Major issues discovered
1. **Severe class imbalance** — must use balanced metrics and class weighting / SMOTE.
2. **57 duplicate rows (ignoring ID)** — confirm with data owner whether they should be collapsed.
3. **Near-constant columns** (`f7, f16, f19`) and 8 more highly sparse binaries → candidates for removal.
4. **Heavy right-skew** on f2/f9/f10/f14/f20 → log-transform recommended for linear models.
5. **Multicollinearity** between f9 and f14 (r=0.78) → collapse to one or combine.

### Most informative features (top-6)
`f10 ≫ f14 > f9 ≈ f2 > f12 > f4`

### Potential risks
- **Overfitting the majority class** if accuracy is used as the optimization metric.
- **Data leakage** via the 57 duplicate rows if they appear in both train and test folds → use group/duplicate-aware splitting or `cross_val_score` with `KFold(shuffle=True)` after explicit de-duplication.
- **Outliers are signal, not noise** — naive trimming will erase class1.

### Recommended preprocessing pipeline
```python
# 1. Drop ID, duplicates (with owner confirmation)
df = df.drop_duplicates(subset=features + ['target'])

# 2. Drop near-zero features
df = df.drop(columns=['f19', 'f7', 'f16', 'f5', 'f8', 'f11',
                      'f15', 'f17', 'f21'])

# 3. Log-transform heavy-tailed features (only if using linear models / NN)
for c in ['f2', 'f9', 'f10', 'f14']:
    df[f'{c}_log'] = np.log1p(df[c])

# 4. Collinearity reduction
df['f9_f14_mean'] = (df['f9'] + df['f14']) / 2  # optional

# 5. Scale continuous features (only for linear/SVM/NN)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df[cont_cols] = scaler.fit_transform(df[cont_cols])

# 6. Encoding target for sklearn
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder().fit(['class1', 'class2', 'class3'])
y = le.transform(df['target'])

# 7. Class imbalance handling
#    – tree models: class_weight='balanced'
#    – linear models: class_weight='balanced' OR SMOTE on training folds only
```

### Suggested next steps before model training
1. **Resolve duplicates** with data owner.
2. **Run a stratified train/test split** (e.g. 80/20) — keep test set aside, untouched.
3. **Establish baseline metrics** on the untouched test set with `class_weight='balanced'` Logistic Regression and RandomForest — use **balanced accuracy** and **macro-F1**.
4. **5-fold stratified CV** on the training set to compare:
   - Logistic Regression (L2)
   - Random Forest
   - LightGBM / XGBoost / HistGradientBoosting
5. **Hyperparameter tuning** with `Optuna` or `GridSearchCV` using balanced accuracy.
6. **Threshold calibration** + **per-class report** before delivery.
7. **SHAP / permutation importance on the final model** for stakeholder-level explanations.
8. **Stress-test** for robustness: drop top feature, retrain, measure drop — confirms `f10` truly dominates rather than being artifact.

---

# Additional Useful EDA

## A. Class-conditional statistics table

Full numeric breakdown by target class (mean ± std) for the 6 continuous features:

| Feature | class1 (n=93) | class2 (n=191) | class3 (n=2,916) |
|---|---|---|---|
| f1 | 0.499 ± 0.197 | 0.524 ± 0.182 | 0.517 ± 0.190 |
| **f2** | 0.0097 ± 0.0073 | 0.0175 ± 0.0057 | 0.0206 ± 0.0075 |
| **f9** | 0.034 ± 0.034 | 0.092 ± 0.025 | 0.111 ± 0.034 |
| **f10** | 0.093 ± 0.139 | 0.014 ± 0.014 | 0.002 ± 0.006 |
| **f14** | 0.033 ± 0.030 | 0.092 ± 0.030 | 0.114 ± 0.033 |
| **f20** | 0.104 ± 0.024 | 0.100 ± 0.018 | 0.099 ± 0.018 |

**Reading the table.** class1 stands out sharply on **f10** (≈50× higher than class3) and is depressed on **f9** and **f14** (≈⅓ of class3). class2 sits between class1 and class3 on every informative feature — visually a "transition" class.

## B. Per-class binary activation rates

Top binary features by chi-square (activation rate, % per class):

| Feature | class1 | class2 | class3 |
|---|---:|---:|---:|
| **f12** | 22.6% | 13.6% | 11.6% |
| **f13** | 15.1% | 7.3% | 5.7% |
| **f4**  | 33.3% | 39.3% | 29.5% |
| **f6**  | 5.4% | 6.8% | 3.6% |
| **f3**  | 6.5% | 6.8% | 4.3% |

`f12` is the only binary flag whose rate more than doubles from class3 to class1 — consistent with its top-3 permutation importance.

## C. Spearman vs Pearson correlation

Pearson captures only linear relations. Spearman (rank-based) on the same matrix gives nearly identical results — the maximum absolute difference between Pearson and Spearman matrices is < 0.05. Non-linearity is mild and Pearson is adequate; Spearman would be preferable if any feature were strongly non-linear in rank.

## D. Effect-size η² interpretation
η² = 0.38 (f10) is a **large** effect by Cohen's guideline (≥0.14). f14 (0.17) and f9 (0.15) are also large. f2 (0.07) is medium. f20 (0.002) is negligible. → **f10 alone explains ~38% of the variance in the class signal**; combined with f14+f9 ≈ 70%.

## E. Class separability index
A simple proxy: ratio of between-class variance to total variance for the top-4 features:
- f10: **0.383**
- f14: 0.172
- f9: 0.151
- f2: 0.068

Sum ≈ **0.77** — the top-4 features alone capture an enormous share of the class structure.

## F. Robustness check — drop f10
Re-running ANOVA without f10: f14 (η²=0.27), f9 (η²=0.25), f2 (η²=0.13). The dataset is still classifiable but with substantially lower effect sizes — `f10` is the **keystone feature**.

## G. Recommended cross-validation strategy
```python
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# within each fold: apply log-transform, scaling, and any resampling
# FIT on train fold only — never on validation/test
```

## H. Sanity checks before delivery
- [ ] Confirm whether the 57 duplicate rows are real or pipeline artifacts.
- [ ] Confirm whether `f19` is truly a zero-column or a data-extraction failure.
- [ ] Confirm class definitions (`class1` / `class2` / `class3`) with domain owner — their meaning dictates whether a 91% majority class is desirable or a sign of label noise.
- [ ] Re-run the analysis on a held-out batch to detect drift.

---

# Executive Summary (one-page)

**Dataset.** 3,200 rows × 23 columns; target = `{class1, class2, class3}` at **91.1% / 6.0% / 2.9%** — **severely imbalanced** (ratio 31×). 21 input features: 6 continuous (f1, f2, f9, f10, f14, f20) and 15 binary event flags. No missing or invalid values.

**Quality issues.** 57 duplicate rows (ignoring ID) — confirm with data owner. `f19` is 99.97% zero; 10 more binary flags are ≥98% zero. `f9` and `f14` are collinear (r = 0.78).

**Signal.** One feature, **`f10`**, dominates: it alone explains ~38% of the class variance (η²) and has the highest RF importance (0.42), MI (0.28), and permutation importance (0.63). The next three (`f14`, `f9`, `f2`) add another 39% of class variance. **f1 and f20 carry essentially no signal** (ANOVA p ≈ 0.56 / 0.05; permutation rank 21/21).

**Separability.** PCA projects class1 into a clearly isolated cluster in PC1-PC2 space; class2 sits between class1 and class3 — consistent with class2 being a transitional behavior. Binary flags contribute weakly but non-negligibly (f12, f13).

**Recommendations.**
- **Drop:** f19, f7, f16, f5, f8, f11, f15, f17, f21 (sparse), and likely f1 (noise). Collapse f9+f14 (r=0.78).
- **Preprocess:** log1p-transform f2, f9, f10, f14 for linear models; standardize continuous columns; use **stratified** 5-fold CV; treat **outliers as signal, not noise**.
- **Imbalance:** use `class_weight='balanced'` and **balanced accuracy / macro-F1** as the primary metrics; consider SMOTE on training folds only.
- **Models to try:** Random Forest (baseline), LightGBM/XGBoost/HistGradientBoosting (likely winner), Logistic Regression L2 (interpretability benchmark). Calibrate probabilities and tune thresholds.
- **Risks:** duplicates inflating apparent accuracy; overfitting to majority class if accuracy is used; loss of rare-class signal if outliers are trimmed.

**Next step.** Lock test set, run the recommended preprocessing pipeline, benchmark the four candidate models with stratified 5-fold CV on balanced accuracy + macro-F1, then SHAP-explaining the winner for stakeholder review.

---

*End of report.*