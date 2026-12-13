import pickle
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap
from patsy import build_design_matrices, dmatrices
from scipy.stats import pearsonr

# =============================================================================
# LOGGING
# =============================================================================
class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


log_file = open("01_estimation_output_log.txt", "w", encoding="utf-8")
original_stdout = sys.stdout
original_stderr = sys.stderr
sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)

# =============================================================================
# SETTINGS & DATA
# =============================================================================
CACHE_FILE = "logit_model_cache.pkl"
df = pd.read_pickle("prepared_data_grouped_origin_categories.pkl")
group_col = "origin_group"
ordered_groups = [
    "German", "EU", "Resettler", "Turkey",
    "Ex-Yugoslavia", "MENA", "Other non-EU",
]
output_stub = "Multigroup"

origin_recode = {
    "Deutsch ohne MGH": "German",
    "Non-EU 2nd gen": "Non-EU 2nd gen",
    "Resettler": "Resettler",
    "Türkei": "Turkey",
    "Ex-Jugoslawien": "Ex-Yugoslavia",
    "MENA": "MENA",
    "Sontige Drittstaaten": "Other non-EU",
    "EU": "EU",
}

if group_col in df.columns:
    df[group_col] = df[group_col].replace(origin_recode)

# =============================================================================
# MOBILITY TABLES
# =============================================================================
df["father_edu_bin"] = np.where(df["father_edu"].isin([2, 3]), 1, 0)
df["mother_edu_bin"] = np.where(df["mother_edu"].isin([2, 3]), 1, 0)


def print_mobility(df_subset, parent_col, parent_label, child_label):
    if len(df_subset) < 5:
        print(f"\n--- {parent_label} -> {child_label} (N={len(df_subset)}) ---")
        print("Too few cases for meaningful evaluation.")
        return

    crosstab = pd.crosstab(
        df_subset[parent_col].map({
            0: f"{parent_label}: Low/Vocational",
            1: f"{parent_label}: High/University"
        }),
        df_subset["gymnasium_Y"].map({
            0: f"{child_label}: Non-Gymnasium",
            1: f"{child_label}: Gymnasium"
        }),
        normalize="index"
    ) * 100

    if df_subset[parent_col].nunique() > 1 and df_subset["gymnasium_Y"].nunique() > 1:
        corr, p_val = pearsonr(df_subset[parent_col], df_subset["gymnasium_Y"])
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else " (n.s.)"
    else:
        corr, p_val, sig = np.nan, np.nan, ""

    print(f"\n--- {parent_label} -> {child_label} (N={len(df_subset)}) ---")
    if not pd.isna(corr):
        print(f"Correlation (Phi): {corr:.3f}{sig} (p-value: {p_val:.4f})")
    else:
        print("Correlation (Phi): Not computable")

    print("Transition probabilities in %:")
    print(crosstab.round(1).to_string())


print("\n==========================================================================")
print("=== EDUCATIONAL MOBILITY & CORRELATION BY CHILD GENDER ===")
print("==========================================================================")

for grp_name in ordered_groups:
    df_group = df[df[group_col] == grp_name].copy()
    print("\n\n############################################################")
    print(f"ORIGIN GROUP: {grp_name.upper()} (Total N={len(df_group)})")
    print("############################################################")

    if len(df_group) == 0:
        print("No cases in this group.")
        continue

    for sex_val, sex_name in [(0, "Son"), (1, "Daughter")]:
        subset = df_group[df_group["child_female"] == sex_val]
        print_mobility(subset, "father_edu_bin", "Father", sex_name)
        print_mobility(subset, "mother_edu_bin", "Mother", sex_name)

# =============================================================================
# HEATMAP: GYMNASIUM ATTENDANCE BY PARENTAL EDUCATION
# =============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
})

edu_heatmap_map = {
    0: "Low Edu",
    1: "Vocational",
    2: "High School",
    3: "University",
}
edu_order = ["Low Edu", "Vocational", "High School", "University"]
heatmap_records = {}

for origin in ordered_groups:
    df_origin = df[df[group_col] == origin]
    for edu_code, edu_label in edu_heatmap_map.items():
        vals = []
        for sex_val in [0, 1]:
            df_child = df_origin[df_origin["child_female"] == sex_val]
            for parent_col in ["father_edu", "mother_edu"]:
                sub_parent = df_child[df_child[parent_col] == edu_code]
                prob = (
                    sub_parent["gymnasium_Y"].mean() * 100
                    if len(sub_parent) > 0
                    else np.nan
                )
                vals.append(prob)
        heatmap_records[(origin, edu_label)] = tuple(vals)

df_heatmap = pd.DataFrame.from_dict(
    heatmap_records,
    orient="index",
    columns=["Son Father", "Son Mother", "Daughter Father", "Daughter Mother"],
)
df_heatmap.index = pd.MultiIndex.from_tuples(
    df_heatmap.index, names=["Origin", "Education"]
)
df_heatmap.columns = pd.MultiIndex.from_tuples(
    [
        ("Son", "Father"),
        ("Son", "Mother"),
        ("Daughter", "Father"),
        ("Daughter", "Mother"),
    ],
    names=["Gender", "Role"],
)

vmin, vmax = 0.1, 0.9
cmap_custom = LinearSegmentedColormap.from_list(
    "custom_blue", ["#f7fbff", "#084594"], N=256
)
n_groups = len(ordered_groups)
n_cols = 3 if n_groups > 2 else 2
n_rows = int(np.ceil(n_groups / n_cols))

fig, axes = plt.subplots(
    n_rows, n_cols,
    figsize=(n_cols * 4.8, n_rows * 3.6),
    sharey=True,
    sharex=False,
)
axes = np.atleast_1d(axes).ravel()
ylabel_ax_idx = 3 if n_groups > 3 else 0

for idx, (ax, origin) in enumerate(zip(axes[:n_groups], ordered_groups)):
    sub = df_heatmap.loc[origin].reindex(edu_order)
    sub_norm = sub / 100.0

    sns.heatmap(
        sub_norm,
        annot=True,
        fmt=".2f",
        cmap=cmap_custom,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.8,
        linecolor="white",
        cbar=False,
        ax=ax,
        annot_kws={"size": 21, "weight": "medium"},
    )

    ax.axvline(2, color="#333333", linewidth=1.4)
    ax.set_ylabel(
        "Parental Education" if idx == ylabel_ax_idx else "",
        fontsize=25,
        labelpad=12,
    )
    ax.set_xlabel("")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", which="major", labelsize=22, length=0)
    ax.tick_params(axis="y", which="major", labelsize=23, length=0)
    ax.set_xticklabels(
        ["Father", "Mother", "Father", "Mother"],
        rotation=0,
        ha="center",
    )
    ax.set_yticklabels(edu_order, rotation=0)
    ax.text(
        0.25, 1.15, "Son",
        transform=ax.transAxes,
        ha="center", va="bottom",
        fontsize=23, style="italic",
    )
    ax.text(
        0.75, 1.15, "Daughter",
        transform=ax.transAxes,
        ha="center", va="bottom",
        fontsize=23, style="italic",
    )
    ax.set_title(origin, fontsize=25, fontweight="bold", y=1.30)

for ax in axes[n_groups:]:
    ax.set_visible(False)

fig.tight_layout(pad=0.5, h_pad=1.6, w_pad=1.0)
heatmap_path = rf"P:\_Master Thesis\heatmapgym_{output_stub}.pdf"
plt.savefig(heatmap_path, bbox_inches="tight")
plt.close(fig)
print(f"\nHeatmap saved to {heatmap_path}")

# =============================================================================
# REGRESSION DATA PREPARATION
# =============================================================================
reg_df = df.copy()
vars_in_model = [
    "gymnasium_Y", "father_edu", "mother_edu", "tpalter_1",
    "city", "child_female", group_col, "land", "year", "idhh",
]
reg_df = reg_df.dropna(subset=vars_in_model).copy()
reg_df["origin_label"] = reg_df[group_col]
reg_df["age"] = reg_df["tpalter_1"] - reg_df["tpalter_1"].mean()
reg_df["gymnasium_Y"] = reg_df["gymnasium_Y"].astype(int)
reg_df["child_female"] = reg_df["child_female"].astype(int)
reg_df["father_edu"] = reg_df["father_edu"].astype(int)
reg_df["mother_edu"] = reg_df["mother_edu"].astype(int)
reg_df["city"] = reg_df["city"].astype(int)
reg_df["land"] = reg_df["land"].astype(int)
reg_df["year"] = reg_df["year"].astype(int)

print("\n------------------------------------------------")
print(f"Regression sample: N = {len(reg_df)}")
print(f"Number of household clusters: {reg_df['idhh'].nunique()}")
print("------------------------------------------------")

formula_logit = (
    "gymnasium_Y ~ "
    "child_female * C(origin_label, Treatment('German')) * ("
    "C(father_edu, Treatment(0)) + "
    "C(mother_edu, Treatment(0)) + "
    "age + "
    "C(city, Treatment(1))"
    ") + "
    "C(land, Treatment(5)) + "
    "C(year, Treatment(2022))"
)

print("\nFormula used:")
print(formula_logit)

# =============================================================================
# MODEL FITTING
# =============================================================================
try:
    mod_full = smf.logit(formula=formula_logit, data=reg_df).fit(
        method="bfgs",
        maxiter=3000,
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": reg_df["idhh"]},
    )
    if not mod_full.mle_retvals.get("converged", False):
        raise RuntimeError("BFGS did not converge.")
except Exception as e:
    print("\nBFGS failed; trying Newton. Error:", e)
    mod_full = smf.logit(formula=formula_logit, data=reg_df).fit(
        method="newton",
        maxiter=3000,
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": reg_df["idhh"]},
    )

print("\nModel converged:", mod_full.mle_retvals.get("converged", "unknown"))

# =============================================================================
# PREDICTION CACHE BUILDING
# =============================================================================
print("\nBuilding prediction cache...")
params = mod_full.params.values
_, design_matrix = dmatrices(
    formula_logit, data=reg_df, return_type="dataframe"
)
design_info = design_matrix.design_info

edu_configs = [("base_low", 0, 0)]
for lvl in [0, 1, 2, 3]:
    edu_configs.append((f"father_{lvl}", lvl, None))
    edu_configs.append((f"mother_{lvl}", None, lvl))

cache = {}
df_work = reg_df.copy()

for origin in ordered_groups:
    df_work["origin_label"] = origin
    for sex_val in [0, 1]:
        df_work["child_female"] = sex_val
        for cfg_name, f_val, m_val in edu_configs:
            df_work["father_edu"] = (
                reg_df["father_edu"] if f_val is None else f_val
            )
            df_work["mother_edu"] = (
                reg_df["mother_edu"] if m_val is None else m_val
            )
            X = np.asarray(
                build_design_matrices(
                    [design_info], df_work, return_type="dataframe"
                )[0]
            )
            xb = X @ params
            p = 1.0 / (1.0 + np.exp(-xb))
            dp_dbeta = ((p * (1.0 - p))[:, None] * X).mean(axis=0)
            cache[(origin, sex_val, cfg_name)] = (float(p.mean()), dp_dbeta)

# =============================================================================
# CACHE SERIALIZATION
# =============================================================================
res_dict = {
    "params": mod_full.params,
    "bse": mod_full.bse,
    "pvalues": mod_full.pvalues,
    "cov_beta": np.asarray(mod_full.cov_params()),
    "pred_cache": cache,
    "ordered_groups": ordered_groups,
    "n_obs": int(mod_full.nobs),
    "formula": formula_logit,
    "reg_df": reg_df,
}

with open(CACHE_FILE, "wb") as f:
    pickle.dump(res_dict, f)

print(f"\nEstimation complete! Cache successfully saved to {CACHE_FILE}")

# =============================================================================
# CLEANUP
# =============================================================================
sys.stdout = original_stdout
sys.stderr = original_stderr
log_file.close()
