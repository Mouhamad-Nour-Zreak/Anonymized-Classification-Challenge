"""
================================================================================
 Exploratory Data Analysis (EDA) — Multiclass Classification Dataset
================================================================================
Input  : ../Data/train_data.csv
Output : ./figures/*.png  (visualizations)
         ./eda_report.md  (markdown narrative)
         ./eda_summary.csv (numeric rankings)
         ./eda_analysis.ipynb (reproducible notebook)
================================================================================
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    mutual_info_classif,
)
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ─── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path("./eda")
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DATA = Path(
    "./Data/train_data.csv"
)

# ─── Plot styling ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 130
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
PALETTE = {"class1": "#d62728", "class2": "#1f77b4", "class3": "#2ca02c"}


# ==============================================================================
# 1. LOAD & OVERVIEW
# ==============================================================================
print("=" * 80)
print("STEP 1 — Dataset Overview")
print("=" * 80)

df = pd.read_csv(DATA)
print(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")

# ID is just an identifier
ID_COL = "ID"
TARGET = "target"

# Drop ID for analysis
features = [c for c in df.columns if c not in (ID_COL, TARGET)]

# Detect dtypes
dtypes = df.dtypes.astype(str).to_dict()

# Numerical vs categorical vs binary vs constant
def classify(col: pd.Series) -> str:
    if col.nunique(dropna=False) <= 1:
        return "constant"
    uniq = set(col.dropna().unique().tolist())
    if uniq.issubset({0, 1}) and col.dropna().nunique() == 2:
        return "binary"
    if pd.api.types.is_integer_dtype(col) and col.nunique() <= 20:
        return "categorical_int"
    if pd.api.types.is_numeric_dtype(col):
        return "numerical"
    return "categorical"

feat_types = {c: classify(df[c]) for c in features}

print("\nFeature classification:")
for c, t in feat_types.items():
    print(f"  {c:6s}  {df[c].dtype!s:10s}  {t}")

# Duplicates
n_dup_full = df.duplicated().sum()
n_dup_feat = df[features + [TARGET]].duplicated().sum()
print(f"\nDuplicate rows (full): {n_dup_full}")
print(f"Duplicate rows (ignoring ID): {n_dup_feat}")


# ==============================================================================
# 2. DATA QUALITY
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 2 — Data Quality Assessment")
print("=" * 80)

missing = df.isna().sum()
missing_pct = (missing / len(df) * 100).round(2)
miss_tbl = (
    pd.DataFrame({"missing": missing, "missing_%": missing_pct})
    .query("missing > 0")
)
print(f"Columns with missing values: {len(miss_tbl)} of {len(df.columns)}")
if len(miss_tbl):
    print(miss_tbl)
else:
    print("No missing values detected.")

# Constant & near-constant
constant_cols = [c for c in features if df[c].nunique(dropna=False) <= 1]
near_constant = []
for c in features:
    if c in constant_cols:
        continue
    counts = df[c].value_counts(normalize=True, dropna=False)
    top = counts.iloc[0]
    if top >= 0.99:
        near_constant.append((c, top))

print(f"\nConstant columns: {constant_cols if constant_cols else 'None'}")
print(f"Near-constant columns (>=99% same value):")
for c, v in near_constant:
    print(f"  {c}: {v*100:.2f}% one value")

# Sparsity (fraction of zeros) for non-binary numerics
sparse_rows = []
for c in features:
    sparsity = (df[c] == 0).mean()
    if sparsity >= 0.95 and feat_types[c] in {"numerical", "categorical_int", "binary"}:
        sparse_rows.append((c, sparsity))
print(f"\nHighly sparse features (>=95% zeros):")
for c, v in sparse_rows:
    print(f"  {c}: {v*100:.2f}% zeros")

# Invalid values: negatives, negatives in non-negative contexts, infinities
invalid_report = []
num_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
for c in num_cols:
    ser = df[c]
    if np.isinf(ser).any():
        invalid_report.append((c, "contains inf"))
    if (ser < 0).any():
        invalid_report.append((c, f"contains negative values (min={ser.min()})"))
print(f"\nInvalid-value issues: {invalid_report if invalid_report else 'None'}")


# ==============================================================================
# 3. STATISTICAL SUMMARY
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 3 — Statistical Summary (numerical features only)")
print("=" * 80)

num_features = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
desc = df[num_features].describe().T
desc["skew"] = df[num_features].skew()
desc["kurtosis"] = df[num_features].kurt()
desc["variance"] = df[num_features].var()
desc.to_csv(ROOT / "statistical_summary.csv")
print(desc.round(4))

low_var = desc[desc["variance"] < 1e-4].index.tolist()
print(f"\nVery low variance features (<1e-4): {low_var if low_var else 'None'}")


# ==============================================================================
# 4. UNIVARIATE ANALYSIS
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 4 — Univariate Distributions")
print("=" * 80)

# 4a — Histograms + KDE for the truly continuous-looking columns
continuous_cols = [c for c in num_features if feat_types[c] == "numerical"]
print(f"Continuous-looking: {continuous_cols}")

fig, axes = plt.subplots(
    nrows=len(continuous_cols),
    ncols=2,
    figsize=(12, 3.2 * len(continuous_cols)),
)
for i, c in enumerate(continuous_cols):
    ax_hist = axes[i, 0]
    ax_box = axes[i, 1]

    sns.histplot(df[c], kde=True, ax=ax_hist, color="#1f77b4", bins=40)
    ax_hist.set_title(f"{c} — Histogram + KDE")
    ax_hist.set_xlabel(c)

    sns.boxplot(
        x=df[c],
        ax=ax_box,
        color="#1f77b4",
        fliersize=3,
        linewidth=1.2,
    )
    ax_box.set_title(f"{c} — Boxplot")
    ax_box.set_xlabel(c)

plt.tight_layout()
plt.savefig(FIG / "01_univariate_continuous.png", bbox_inches="tight")
plt.close()
print(f"  saved 01_univariate_continuous.png")

# 4b — IQR-based outlier detection
outlier_counts = {}
for c in continuous_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[c] < lo) | (df[c] > hi)).sum()
    outlier_counts[c] = int(n_out)
print("IQR outlier counts:", outlier_counts)

# 4c — Binary feature distribution
binary_cols = [c for c in features if feat_types[c] == "binary"]
fig, axes = plt.subplots(
    nrows=(len(binary_cols) + 3) // 4,
    ncols=4,
    figsize=(14, 2.6 * ((len(binary_cols) + 3) // 4)),
)
axes = axes.flatten()
for i, c in enumerate(binary_cols):
    ax = axes[i]
    counts = df[c].value_counts().sort_index()
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, palette="muted")
    ax.set_title(f"{c}  (n_uniq={df[c].nunique()})")
    ax.set_ylabel("count")
    for j, v in enumerate(counts.values):
        ax.text(j, v, f"{v}\n({v/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=8)
for j in range(len(binary_cols), len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig(FIG / "02_univariate_binary.png", bbox_inches="tight")
plt.close()
print(f"  saved 02_univariate_binary.png")


# ==============================================================================
# 5. TARGET ANALYSIS
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 5 — Target Variable Analysis")
print("=" * 80)

class_counts = df[TARGET].value_counts()
class_pct = (class_counts / len(df) * 100).round(2)
print(pd.DataFrame({"count": class_counts, "%": class_pct}))

imbalance_ratio = class_counts.max() / class_counts.min()
print(f"\nImbalance ratio (max/min): {imbalance_ratio:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x=df[TARGET], order=class_counts.index,
              palette=[PALETTE.get(c, "#888") for c in class_counts.index],
              ax=axes[0])
axes[0].set_title("Class counts")
axes[0].set_ylabel("count")
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v, f"{v}\n({class_pct.iloc[i]}%)",
                 ha="center", va="bottom")
sns.barplot(x=class_pct.index, y=class_pct.values,
            palette=[PALETTE.get(c, "#888") for c in class_pct.index],
            ax=axes[1])
axes[1].set_title("Class proportions (%)")
axes[1].set_ylabel("%")
axes[1].set_ylim(0, 100)
plt.tight_layout()
plt.savefig(FIG / "03_target_distribution.png", bbox_inches="tight")
plt.close()
print(f"  saved 03_target_distribution.png")


# ==============================================================================
# 6. FEATURE RELATIONSHIPS (CORRELATION & PAIRPLOT)
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 6 — Feature Relationships")
print("=" * 80)

# 6a — correlation matrix
corr = df[num_features].corr(method="pearson")
plt.figure(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
    vmin=-1, vmax=1, square=True, linewidths=.4, cbar_kws={"shrink": .7},
    annot_kws={"size": 7},
)
plt.title("Pearson correlation — numerical features")
plt.tight_layout()
plt.savefig(FIG / "04_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print(f"  saved 04_correlation_heatmap.png")

# highly correlated pairs (|r| > 0.7) — consider only continuous features for meaningful signal
high_pairs = []
for i, a in enumerate(num_features):
    for b in num_features[i + 1:]:
        r = corr.loc[a, b]
        if abs(r) >= 0.7:
            high_pairs.append((a, b, r))
print(f"Highly correlated pairs (|r|>=0.7) among all numerical features: {len(high_pairs)}")
for a, b, r in high_pairs:
    print(f"  {a} <-> {b} : r={r:.3f}")

# 6b — Pairplot on continuous features (colored by target) — sample to keep tractable
sample_n = min(1500, len(df))
df_sample = df.sample(n=sample_n, random_state=RANDOM_STATE)
pp = sns.pairplot(
    df_sample,
    vars=continuous_cols,
    hue=TARGET,
    palette=PALETTE,
    diag_kind="kde",
    plot_kws={"alpha": 0.4, "s": 18, "edgecolor": "none"},
    diag_kws={"alpha": 0.5, "linewidth": 1.0},
    corner=True,
)
pp.fig.suptitle(f"Pairplot (continuous features, n={sample_n})", y=1.02)
plt.savefig(FIG / "05_pairplot_continuous.png", bbox_inches="tight")
plt.close()
print(f"  saved 05_pairplot_continuous.png")

# 6c — co-occurrence of binary features (chi-square between binaries)
binary_corr = df[binary_cols].corr()
# Look for pairs of binaries that co-occur (positive or negative association)
strong_bin_pairs = []
for i, a in enumerate(binary_cols):
    for b in binary_cols[i + 1:]:
        r = binary_corr.loc[a, b]
        if abs(r) >= 0.5:
            strong_bin_pairs.append((a, b, r))
print(f"\nStrongly co-occurring binary pairs (|r|>=0.5): {len(strong_bin_pairs)}")
for a, b, r in strong_bin_pairs:
    print(f"  {a} <-> {b} : r={r:.3f}")


# ==============================================================================
# 7. FEATURE vs TARGET ANALYSIS
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 7 — Feature vs Target Analysis")
print("=" * 80)

# 7a — Continuous features: violin / box per class
fig, axes = plt.subplots(
    nrows=(len(continuous_cols) + 2) // 3,
    ncols=3,
    figsize=(13, 3.2 * ((len(continuous_cols) + 2) // 3)),
)
axes = axes.flatten()
for i, c in enumerate(continuous_cols):
    sns.violinplot(
        data=df, x=TARGET, y=c, order=["class1", "class2", "class3"],
        palette=PALETTE, ax=axes[i], inner="quartile", linewidth=1.0,
    )
    axes[i].set_title(f"{c} by class")
for j in range(len(continuous_cols), len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig(FIG / "06_continuous_vs_target_violin.png", bbox_inches="tight")
plt.close()
print(f"  saved 06_continuous_vs_target_violin.png")

# 7b — Binary features: stacked proportions
fig, axes = plt.subplots(
    nrows=(len(binary_cols) + 3) // 4,
    ncols=4,
    figsize=(15, 2.8 * ((len(binary_cols) + 3) // 4)),
)
axes = axes.flatten()
for i, c in enumerate(binary_cols):
    ct = pd.crosstab(df[c], df[TARGET], normalize="columns").T
    ct.plot(
        kind="bar", stacked=True, ax=axes[i],
        color=["#2ca02c", "#d62728"], legend=False, width=0.7,
    )
    axes[i].set_title(f"{c} by class")
    axes[i].set_xlabel("")
    axes[i].set_ylabel("proportion")
    axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=0)
for j in range(len(binary_cols), len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig(FIG / "07_binary_vs_target_stack.png", bbox_inches="tight")
plt.close()
print(f"  saved 07_binary_vs_target_stack.png")

# 7c — ANOVA F-test for continuous features
y = df[TARGET].values
classes = sorted(df[TARGET].unique())

anova_rows = []
for c in continuous_cols:
    groups = [df.loc[df[TARGET] == k, c].values for k in classes]
    f_stat, p_val = stats.f_oneway(*groups)
    eta2 = (
        np.var(np.concatenate([groups[i] - groups[i].mean()
                               for i in range(len(groups))]))
        if len(groups) > 0 else np.nan
    )
    # Eta-squared = SS_between / SS_total
    grand_mean = df[c].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((df[c] - grand_mean) ** 2).sum()
    eta_sq = ss_between / ss_total if ss_total > 0 else np.nan
    anova_rows.append({
        "feature": c,
        "F_stat": f_stat,
        "p_value": p_val,
        "eta_squared": eta_sq,
        "mean_class1": df.loc[df[TARGET] == "class1", c].mean(),
        "mean_class2": df.loc[df[TARGET] == "class2", c].mean(),
        "mean_class3": df.loc[df[TARGET] == "class3", c].mean(),
    })
anova_df = pd.DataFrame(anova_rows).sort_values("eta_squared", ascending=False)
print("\nANOVA F-test (continuous features vs target):")
print(anova_df.round(5).to_string(index=False))

# 7d — Kruskal-Wallis (non-parametric) for continuous
kw_rows = []
for c in continuous_cols:
    groups = [df.loc[df[TARGET] == k, c].values for k in classes]
    h_stat, p_val = stats.kruskal(*groups)
    kw_rows.append({"feature": c, "H_stat": h_stat, "p_value": p_val})
kw_df = pd.DataFrame(kw_rows).sort_values("H_stat", ascending=False)
print("\nKruskal-Wallis H-test (continuous features vs target):")
print(kw_df.round(5).to_string(index=False))

# 7e — Chi-square for binary features
chi_rows = []
for c in binary_cols:
    ct = pd.concat([df[c], df[TARGET]], axis=1)
    contingency = pd.crosstab(df[c], df[TARGET])
    chi2, p, dof, expected = stats.chi2_contingency(contingency)
    n = contingency.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1))) if n > 0 else 0
    chi_rows.append({"feature": c, "chi2": chi2, "p_value": p,
                     "dof": dof, "cramers_v": cramers_v})
chi_df = pd.DataFrame(chi_rows).sort_values("cramers_v", ascending=False)
print("\nChi-square test (binary features vs target):")
print(chi_df.round(5).to_string(index=False))

# 7f — Mutual Information (numeric encoding target) for ALL features
y_num = pd.Series(y).map({c: i for i, c in enumerate(classes)}).values
mi = mutual_info_classif(
    df[features].values, y_num,
    discrete_features=[feat_types[c] != "numerical" for c in features],
    random_state=RANDOM_STATE,
)
mi_df = (
    pd.DataFrame({"feature": features, "MI": mi})
    .sort_values("MI", ascending=False)
)
print("\nMutual Information (all features):")
print(mi_df.round(4).to_string(index=False))


# ==============================================================================
# 8. PCA
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 8 — Dimensionality (PCA)")
print("=" * 80)

X = df[features].values
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

pca = PCA(n_components=min(10, Xs.shape[1]), random_state=RANDOM_STATE)
Xp = pca.fit_transform(Xs)

explained = pca.explained_variance_ratio_
cum = np.cumsum(explained)
print("Explained variance ratio (first 10 PCs):")
for i, e in enumerate(explained):
    print(f"  PC{i+1}: {e:.4f}  (cum: {cum[i]:.4f})")

# scree + cumulative
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar(range(1, len(explained) + 1), explained, color="#1f77b4")
ax[0].set_xlabel("Principal component")
ax[0].set_ylabel("Explained variance ratio")
ax[0].set_title("Scree plot")

ax[1].plot(range(1, len(cum) + 1), cum, marker="o", color="#d62728")
ax[1].axhline(0.95, ls="--", color="gray", lw=1, label="95% threshold")
ax[1].set_xlabel("Number of components")
ax[1].set_ylabel("Cumulative explained variance")
ax[1].set_title("Cumulative explained variance")
ax[1].legend()
plt.tight_layout()
plt.savefig(FIG / "08_pca_scree.png", bbox_inches="tight")
plt.close()
print(f"  saved 08_pca_scree.png")

# 2-D projection colored by target
fig, ax = plt.subplots(figsize=(8, 6))
for cls in classes:
    mask = df[TARGET] == cls
    ax.scatter(
        Xp[mask, 0], Xp[mask, 1],
        s=18, alpha=0.45, edgecolor="none",
        label=f"{cls} (n={mask.sum()})",
        color=PALETTE.get(cls, "#888"),
    )
ax.set_xlabel(f"PC1 ({explained[0]*100:.2f}%)")
ax.set_ylabel(f"PC2 ({explained[1]*100:.2f}%)")
ax.set_title("PCA — first two principal components (colored by class)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "09_pca_scatter.png", bbox_inches="tight")
plt.close()
print(f"  saved 09_pca_scatter.png")


# ==============================================================================
# 9. FEATURE IMPORTANCE — RF, MI, Permutation
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 9 — Feature Importance")
print("=" * 80)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=300, max_depth=None, min_samples_leaf=2,
    n_jobs=-1, random_state=RANDOM_STATE, class_weight="balanced",
)
rf.fit(X, y_num)
rf_imp = pd.DataFrame({
    "feature": features,
    "RF_importance": rf.feature_importances_,
}).sort_values("RF_importance", ascending=False)
print("\nRandom Forest importance:")
print(rf_imp.round(4).to_string(index=False))

# Permutation importance (small repeats for speed)
perm = permutation_importance(
    rf, X, y_num, n_repeats=5, random_state=RANDOM_STATE,
    n_jobs=-1, scoring="balanced_accuracy",
)
perm_df = pd.DataFrame({
    "feature": features,
    "perm_mean": perm.importances_mean,
    "perm_std": perm.importances_std,
}).sort_values("perm_mean", ascending=False)
print("\nPermutation importance (top 12):")
print(perm_df.head(12).round(4).to_string(index=False))

# Combine rankings
combined = (
    rf_imp
    .merge(mi_df, on="feature")
    .merge(perm_df[["feature", "perm_mean"]], on="feature")
)
# rank: 1 = highest
combined["RF_rank"] = combined["RF_importance"].rank(ascending=False).astype(int)
combined["MI_rank"] = combined["MI"].rank(ascending=False).astype(int)
combined["PI_rank"] = combined["perm_mean"].rank(ascending=False).astype(int)
combined["avg_rank"] = combined[["RF_rank", "MI_rank", "PI_rank"]].mean(axis=1)
combined = combined.sort_values("avg_rank")
combined.to_csv(ROOT / "feature_importance_rankings.csv", index=False)
print("\nCombined ranking (top 15 by avg rank):")
print(combined.head(15).round(4).to_string(index=False))

# Visualize importance comparison (top 12)
top12 = combined.head(12).copy()
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(top12))
w = 0.28
ax.barh(x - w, top12["RF_importance"], height=w, label="RF importance", color="#1f77b4")
ax.barh(x,     top12["MI"],              height=w, label="Mutual Info", color="#2ca02c")
ax.barh(x + w, top12["perm_mean"],      height=w, label="Permutation", color="#d62728")
ax.set_yticks(x)
ax.set_yticklabels(top12["feature"])
ax.invert_yaxis()
ax.set_xlabel("importance score")
ax.set_title("Top-12 features by 3 importance methods")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "10_feature_importance_comparison.png", bbox_inches="tight")
plt.close()
print(f"  saved 10_feature_importance_comparison.png")


# ==============================================================================
# 10/11. RECOMMENDATIONS & SUMMARY  →  written to markdown below
# ==============================================================================

# Save ranked tables for use in the report
anova_df.to_csv(ROOT / "anova_results.csv", index=False)
kw_df.to_csv(ROOT / "kruskal_results.csv", index=False)
chi_df.to_csv(ROOT / "chi2_results.csv", index=False)
mi_df.to_csv(ROOT / "mi_results.csv", index=False)
rf_imp.to_csv(ROOT / "rf_importance.csv", index=False)
perm_df.to_csv(ROOT / "permutation_importance.csv", index=False)

print("\n" + "=" * 80)
print("DONE — CSV tables saved to /workspace/eda/")
print("=" * 80)

# Stash results in JSON for the report writer
report_state = {
    "shape": list(df.shape),
    "n_dup_full": int(n_dup_full),
    "n_dup_feat": int(n_dup_feat),
    "class_counts": class_counts.to_dict(),
    "class_pct": class_pct.to_dict(),
    "imbalance_ratio": float(imbalance_ratio),
    "feat_types": feat_types,
    "missing_cols": miss_tbl.index.tolist(),
    "constant_cols": constant_cols,
    "near_constant": [{"col": c, "top_pct": float(v)} for c, v in near_constant],
    "sparse": [{"col": c, "zeros_pct": float(v)} for c, v in sparse_rows],
    "invalid": invalid_report,
    "low_var": low_var,
    "outlier_counts": outlier_counts,
    "high_pairs": [{"a": a, "b": b, "r": float(r)} for a, b, r in high_pairs],
    "strong_bin_pairs": [{"a": a, "b": b, "r": float(r)} for a, b, r in strong_bin_pairs],
    "pca_explained": explained.tolist(),
    "pca_cum": cum.tolist(),
}
with open(ROOT / "report_state.json", "w") as f:
    json.dump(report_state, f, indent=2, default=str)
print("report_state.json written.")