import os
import pickle
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from patsy import dmatrices
from scipy.stats import norm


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


log_file = open("02_output_generation_log.txt", "w", encoding="utf-8")
original_stdout = sys.stdout
original_stderr = sys.stderr
sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)


# =============================================================================
# LOAD MODEL CACHE
# =============================================================================
CACHE_FILE = "logit_model_cache.pkl"

if not os.path.exists(CACHE_FILE):
    raise FileNotFoundError("Cache not found. Run _02_Descr_Logit.py first.")

print("Loading model cache...")
with open(CACHE_FILE, "rb") as f:
    res_dict = pickle.load(f)

params = res_dict["params"]
bse = res_dict["bse"]
pvalues = res_dict["pvalues"]
cov_beta = res_dict["cov_beta"]
pred_cache = res_dict["pred_cache"]
ordered_groups = res_dict["ordered_groups"]
n_obs = res_dict["n_obs"]
formula = res_dict["formula"]
reg_df = res_dict["reg_df"]
output_stub = "Multigroup"

GRID_CONTROLS = [
    [
        ("Year 2023", "year", 2023, 2022, "C(year, Treatment(2022))[T.2023]"),
        ("Schleswig-H.", "land", 1, 5, "C(land, Treatment(5))[T.1]"),
        ("Bremen", "land", 4, 5, "C(land, Treatment(5))[T.4]"),
        ("Baden-Württ.", "land", 8, 5, "C(land, Treatment(5))[T.8]"),
        ("Berlin", "land", 11, 5, "C(land, Treatment(5))[T.11]"),
        ("Saxony", "land", 14, 5, "C(land, Treatment(5))[T.14]"),
    ],
    [
        ("Year 2024", "year", 2024, 2022, "C(year, Treatment(2022))[T.2024]"),
        ("Hamburg", "land", 2, 5, "C(land, Treatment(5))[T.2]"),
        ("Hesse", "land", 6, 5, "C(land, Treatment(5))[T.6]"),
        ("Bavaria", "land", 9, 5, "C(land, Treatment(5))[T.9]"),
        ("Brandenburg", "land", 12, 5, "C(land, Treatment(5))[T.12]"),
        ("Saxony-Anhalt", "land", 15, 5, "C(land, Treatment(5))[T.15]"),
    ],
    [
        (None, None, None, None, None),
        ("Lower Saxony", "land", 3, 5, "C(land, Treatment(5))[T.3]"),
        ("Rhineland-Pal.", "land", 7, 5, "C(land, Treatment(5))[T.7]"),
        ("Saarland", "land", 10, 5, "C(land, Treatment(5))[T.10]"),
        ("Meckl.-W. Pom.", "land", 13, 5, "C(land, Treatment(5))[T.13]"),
        ("Thuringia", "land", 16, 5, "C(land, Treatment(5))[T.16]"),
    ],
]


# =============================================================================
# 1. TRADITIONAL LOG-ODDS TABLE (INCLUDING INTERCEPT)
# =============================================================================
def generate_log_odds_appendix_table(output_path="log_odds_appendix.tex"):
    print(f"Generating Log-Odds Appendix Table -> {output_path}")

    p_ser = params
    se_ser = bse
    pval_ser = pvalues

    parsed_terms = {name: set(name.split(":")) for name in p_ser.index}

    def get_exact_term(required_components):
        target = set(required_components)
        for name, comp_set in parsed_terms.items():
            if comp_set == target:
                return name
        return None

    def fmt_term(required_components):
        name = get_exact_term(required_components)
        if name is None or name not in p_ser:
            return "", ""

        val = p_ser[name]
        se = se_ser[name]
        pval = pval_ser[name]
        stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
        return f"{val:.3f}{stars}", f"({se:.3f})"

    origin_tags = [
        "EU", "Resettler", "Turkey", "Ex-Yugoslavia", "MENA", "Other non-EU",
    ]

    lines = [
        r"\begin{landscape}",
        r"    \begin{table}[p]",
        r"        \centering",
        r"        \caption{}",
        r"        \label{tab:log_odds_appendix}",
        r"        ",
        r"        \resizebox{\linewidth}{!}{%",
        r"            \begin{tabular}{l cc cc cc cc cc cc cc}",
        r"                \toprule",
        r"                & \multicolumn{2}{c}{\textbf{Ref.: German}} & \multicolumn{2}{c}{\textbf{EU}} & \multicolumn{2}{c}{\textbf{Resettler}} & \multicolumn{2}{c}{\textbf{Turkey}} & \multicolumn{2}{c}{\textbf{Ex-Yugoslavia}} & \multicolumn{2}{c}{\textbf{MENA}} & \multicolumn{2}{c}{\textbf{Other Non-EU}} \\",
        r"                \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-13} \cmidrule(lr){14-15}",
        r"                \textbf{Variable} & \textbf{Ref.} & \textbf{Female} & \textbf{Origin} & \textbf{F$\times$O} & \textbf{Origin} & \textbf{F$\times$O} & \textbf{Origin} & \textbf{F$\times$O} & \textbf{Origin} & \textbf{F$\times$O} & \textbf{Origin} & \textbf{F$\times$O} & \textbf{Origin} & \textbf{F$\times$O} \\",
        r"                \midrule",
    ]

    c_int, s_int = fmt_term(["Intercept"])
    c_fem, s_fem = fmt_term(["child_female"])
    coef_cells = [c_int, c_fem]
    se_cells = [s_int, s_fem]

    for otag in origin_tags:
        o_comp = f"C(origin_label, Treatment('German'))[T.{otag}]"
        c_o, s_o = fmt_term([o_comp])
        c_i, s_i = fmt_term(["child_female", o_comp])
        coef_cells.extend([c_o, c_i])
        se_cells.extend([s_o, s_i])

    lines.append(
        "                Constant / Female / Origin & "
        + " & ".join(coef_cells) + r" \\"
    )
    lines.append("                & " + " & ".join(se_cells) + r" \\[3pt]")

    row_configs = [
        ("Father -- Vocational", "C(father_edu, Treatment(0))[T.1]"),
        ("Father -- High school", "C(father_edu, Treatment(0))[T.2]"),
        ("Father -- University", "C(father_edu, Treatment(0))[T.3]"),
        ("Mother -- Vocational", "C(mother_edu, Treatment(0))[T.1]"),
        ("Mother -- High school", "C(mother_edu, Treatment(0))[T.2]"),
        ("Mother -- University", "C(mother_edu, Treatment(0))[T.3]"),
        ("Age", "age"),
        ("Non-Urban", "C(city, Treatment(1))[T.0]"),
    ]

    for label, var_comp in row_configs:
        coef_cells, se_cells = [], []

        c_ref, s_ref = fmt_term([var_comp])
        c_fem, s_fem = fmt_term(["child_female", var_comp])
        coef_cells.extend([c_ref, c_fem])
        se_cells.extend([s_ref, s_fem])

        for otag in origin_tags:
            o_comp = f"C(origin_label, Treatment('German'))[T.{otag}]"
            c_o, s_o = fmt_term([o_comp, var_comp])
            c_i, s_i = fmt_term(["child_female", o_comp, var_comp])
            coef_cells.extend([c_o, c_i])
            se_cells.extend([s_o, s_i])

        lines.append(f"                {label} & " + " & ".join(coef_cells) + r" \\")
        lines.append("                & " + " & ".join(se_cells) + r" \\[3pt]")

    lines.extend([
        r"                \midrule",
        r"            \end{tabular}%",
        r"        }",
        r"        ",
        r"        \vspace{-2pt}",
        r"        \footnotesize",
        r"        \begin{tabularx}{\linewidth}{Xc Xc Xc Xc Xc Xc}",
        r"            \multicolumn{12}{l}{\textit{Control Variables without Interactions: Survey Year \& Federal State}} \\[3pt]",
    ])

    for row_idx, row_items in enumerate(GRID_CONTROLS):
        val_row, se_row = [], []

        for disp_lbl, _, _, _, term_str in row_items:
            if disp_lbl is None:
                val_row.extend(["", ""])
                se_row.extend(["", ""])
            else:
                c, s = fmt_term([term_str])
                val_row.extend([disp_lbl, c])
                se_row.extend(["", s])

        space_after = r" \\[3pt]" if row_idx < 2 else r" \\"
        lines.append("            " + " & ".join(val_row) + r" \\[-1pt]")
        lines.append("            " + " & ".join(se_row) + space_after)

    lines.extend([
        r"            \bottomrule",
        r"        \end{tabularx}",
        r"        ",
        r"        \vspace{4pt}",
        r"        \begin{minipage}{\linewidth}",
        r"            \footnotesize",
        rf"            \textit{{Notes:}} * $p < 0.10$, ** $p < 0.05$, *** $p < 0.01$. \textbf{{Ref.}} = Reference group (Row 1 reports the model intercept/constant); \textbf{{F$\times$O}} = Female $\times$ Origin interaction. $N = {n_obs:,}$. \\",
        r"            Standard errors in parentheses are clustered at the household level (\texttt{idhh}). \\",
        r"            Reference categories: Sons with native-born German parents, low parental education, urban residence, survey year 2022, and North Rhine-Westphalia (age is mean-centered). \\",
        r"        \end{minipage}",
        r"    \end{table}",
        r"\end{landscape}",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"-> Saved complete Log-Odds Table to {output_path}")


# =============================================================================
# 2. HYPOTHESIS TABLE: BASELINE AND PARENTAL EDUCATION
# =============================================================================
def generate_hypothesis_latex_ame_table(
    pred_cache, cov_beta, output_path="ame_table_Hypotheses.tex"
):
    print(f"Generating Hypothesis Table (Baseline & Education only) -> {output_path}")

    origin_groups = [
        ("German", "German"),
        ("EU", "EU"),
        ("Resettler", "Resettler"),
        ("Turkey", "Turkey"),
        ("Ex-Yugoslavia", "Ex-Yugoslavia"),
        ("MENA", "MENA"),
        ("Other non-EU", "Other Non-EU"),
    ]

    def fmt_cell(val_pp, se_pp, p_val, diff_pp, p_diff, gender, origin):
        if pd.isna(val_pp):
            return "", "", ""

        stars_abs = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.10 else ""
        c_s = f"{val_pp:+.1f}{stars_abs}" if val_pp != 0 else f"{val_pp:.1f}"
        s_s = f"({se_pp:.1f})"

        if origin == "German" and gender == "Boy":
            d_s = r"\textit{[Ref.]}"
        else:
            stars_diff = "***" if p_diff < 0.01 else "**" if p_diff < 0.05 else "*" if p_diff < 0.10 else ""
            sign_str = "+" if diff_pp >= 0 else ""
            d_s = f"[{sign_str}{diff_pp:.1f}{stars_diff}]"

        return c_s, s_s, d_s

    def get_val_grad_abs(raw_origin, sex_val, key):
        if key == "base_low":
            p, g = pred_cache[(raw_origin, sex_val, "base_low")]
        else:
            prefix = "father" if key.startswith("father") else "mother"
            p1, g1 = pred_cache[(raw_origin, sex_val, key)]
            p0, g0 = pred_cache[(raw_origin, sex_val, f"{prefix}_0")]
            p, g = p1 - p0, g1 - g0

        val_pp = p * 100.0
        se_pp = float(np.sqrt(max(g @ cov_beta @ g, 0.0))) * 100.0
        pval = (
            float(2.0 * (1.0 - norm.cdf(abs(val_pp / se_pp))))
            if se_pp > 0 else np.nan
        )
        return val_pp, se_pp, pval, g

    col_spec = "l" + " cc" * len(origin_groups)
    header_groups, cmidrules = [], []
    header_sub = [r"\textbf{Variable}"]

    for idx, (_, disp_name) in enumerate(origin_groups):
        c1 = 2 + idx * 2
        c2 = c1 + 1
        title_str = (
            rf"\textbf{{Ref.: {disp_name}}}"
            if idx == 0 else rf"\textbf{{{disp_name}}}"
        )
        header_groups.append(rf"& \multicolumn{{2}}{{c}}{{{title_str}}}")
        cmidrules.append(rf"\cmidrule(lr){{{c1}-{c2}}}")
        header_sub.append(r"& \textbf{Boy} & \textbf{Girl}")

    lines = [
        r"\begin{landscape}",
        r"    \begin{table}[p]",
        r"        \centering",
        r"        \caption{}",
        r"        \label{tab:ames_hypotheses_diff}",
        r"        ",
        r"        \resizebox{\linewidth}{!}{%",
        rf"            \begin{{tabular}}{{{col_spec}}}",
        r"                \toprule",
        "                " + " ".join(header_groups) + r" \\",
        "                " + " ".join(cmidrules),
        "                " + " ".join(header_sub) + r" \\",
        r"                \midrule",
    ]

    row_defs = [
        ("Baseline Prob. (Low Edu, \\%)", "base_low"),
        ("Father -- Vocational", "father_1"),
        ("Father -- High school", "father_2"),
        ("Father -- University", "father_3"),
        ("Mother -- Vocational", "mother_1"),
        ("Mother -- High school", "mother_2"),
        ("Mother -- University", "mother_3"),
    ]

    for row_idx, (row_label, key) in enumerate(row_defs):
        coef_cells, se_cells, diff_cells = [], [], []

        # 1. German boy
        v_gb, se_gb, p_gb, g_gb = get_val_grad_abs("German", 0, key)
        c_s, s_s, d_s = fmt_cell(v_gb, se_gb, p_gb, 0.0, np.nan, "Boy", "German")
        coef_cells.append(c_s)
        se_cells.append(s_s)
        diff_cells.append(d_s)

        # 2. German girl: H1 versus German boy
        v_gg, se_gg, p_gg, g_gg = get_val_grad_abs("German", 1, key)
        diff_h1 = v_gg - v_gb
        grad_h1 = g_gg - g_gb
        se_h1 = float(np.sqrt(max(grad_h1 @ cov_beta @ grad_h1, 0.0))) * 100.0
        p_h1 = (
            float(2.0 * (1.0 - norm.cdf(abs(diff_h1 / se_h1))))
            if se_h1 > 0 else np.nan
        )
        c_s, s_s, d_s = fmt_cell(v_gg, se_gg, p_gg, diff_h1, p_h1, "Girl", "German")
        coef_cells.append(c_s)
        se_cells.append(s_s)
        diff_cells.append(d_s)

        # 3. Migrant boys versus German boys (H2);
        #    migrant girls versus boys of the same origin (H3)
        for raw_origin, _ in origin_groups[1:]:
            v_ob, se_ob, p_ob, g_ob = get_val_grad_abs(raw_origin, 0, key)
            diff_h2 = v_ob - v_gb
            grad_h2 = g_ob - g_gb
            se_h2 = float(np.sqrt(max(grad_h2 @ cov_beta @ grad_h2, 0.0))) * 100.0
            p_h2 = (
                float(2.0 * (1.0 - norm.cdf(abs(diff_h2 / se_h2))))
                if se_h2 > 0 else np.nan
            )
            c_b, s_b, d_b = fmt_cell(
                v_ob, se_ob, p_ob, diff_h2, p_h2, "Boy", raw_origin
            )
            coef_cells.append(c_b)
            se_cells.append(s_b)
            diff_cells.append(d_b)

            v_og, se_og, p_og, g_og = get_val_grad_abs(raw_origin, 1, key)
            diff_h3 = v_og - v_ob
            grad_h3 = g_og - g_ob
            se_h3 = float(np.sqrt(max(grad_h3 @ cov_beta @ grad_h3, 0.0))) * 100.0
            p_h3 = (
                float(2.0 * (1.0 - norm.cdf(abs(diff_h3 / se_h3))))
                if se_h3 > 0 else np.nan
            )
            c_g, s_g, d_g = fmt_cell(
                v_og, se_og, p_og, diff_h3, p_h3, "Girl", raw_origin
            )
            coef_cells.append(c_g)
            se_cells.append(s_g)
            diff_cells.append(d_g)

        end_space = r" \\[5pt]" if row_idx < len(row_defs) - 1 else r" \\"
        lines.append(f"                {row_label} & " + " & ".join(coef_cells) + r" \\")
        lines.append(r"                & " + " & ".join(se_cells) + r" \\")
        lines.append(r"                & " + " & ".join(diff_cells) + end_space)

    lines.extend([
        r"                \bottomrule",
        r"            \end{tabular}%",
        r"        }",
        r"        ",
        r"        \vspace{4pt}",
        r"        \begin{minipage}{\linewidth}",
        r"            \footnotesize",
        rf"            \textit{{Notes:}} * $p < 0.10$, ** $p < 0.05$, *** $p < 0.01$. $N = {n_obs:,}$. Models control for age, urbanicity, survey year, and federal state. \\",
        r"            Row 1 reports absolute baseline probabilities (\%) / AMEs (pp) with significance against zero; Row 2 reports cluster-robust delta-method standard errors in parentheses; Row 3 reports hypothesis-driven differences in square brackets \textit{[Diff.]}: Column 2 tests H1; immigrant \textit{Boy} columns test H2 against German boys; immigrant \textit{Girl} columns test H3 against boys of the same origin. \\",
        r"        \end{minipage}",
        r"    \end{table}",
        r"\end{landscape}",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"-> Saved Hypothesis Difference Table to {output_path}")


# =============================================================================
# 3. 2x4 HORIZONTAL AME PLOT
# =============================================================================
def compute_nonlinear_subgroup_effects_fast(
    cache, cov_beta, ordered_groups, parent_col=None, edu_level=None
):
    if parent_col is None:
        ref_est, ref_grad = cache[("German", 0, "base_low")]
    else:
        prefix = "father" if parent_col == "father_edu" else "mother"
        p1_ref, g1_ref = cache[("German", 0, f"{prefix}_{edu_level}")]
        p0_ref, g0_ref = cache[("German", 0, f"{prefix}_0")]
        ref_est = p1_ref - p0_ref
        ref_grad = g1_ref - g0_ref

    rows = []

    for origin in ordered_groups:
        origin_results = {}

        for sex_val, sex_label in [(0, "Boy"), (1, "Girl")]:
            if parent_col is None:
                est, grad = cache[(origin, sex_val, "base_low")]
            else:
                prefix = "father" if parent_col == "father_edu" else "mother"
                p1, g1 = cache[(origin, sex_val, f"{prefix}_{edu_level}")]
                p0, g0 = cache[(origin, sex_val, f"{prefix}_0")]
                est = p1 - p0
                grad = g1 - g0

            est_pct = est * 100.0
            se_pct = float(np.sqrt(max(grad @ cov_beta @ grad, 0.0))) * 100.0
            ci_low = est_pct - 1.96 * se_pct
            ci_high = est_pct + 1.96 * se_pct
            pval = (
                float(2.0 * (1.0 - norm.cdf(abs(est_pct / se_pct))))
                if se_pct > 0 else np.nan
            )

            if origin == "German" and sex_label == "Boy":
                diff_pct = 0.0
                se_diff_pct = 0.0
                pval_diff = np.nan
            else:
                diff_grad = grad - ref_grad
                diff_pct = est_pct - (ref_est * 100.0)
                se_diff_pct = (
                    float(np.sqrt(max(diff_grad @ cov_beta @ diff_grad, 0.0)))
                    * 100.0
                )
                pval_diff = (
                    float(2.0 * (1.0 - norm.cdf(abs(diff_pct / se_diff_pct))))
                    if se_diff_pct > 0 else np.nan
                )

            origin_results[sex_label] = {
                "est": est,
                "grad": grad,
                "est_pct": est_pct,
                "se_pct": se_pct,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "pval": pval,
                "diff_pct": diff_pct,
                "se_diff_pct": se_diff_pct,
                "pval_diff": pval_diff,
            }

        boy_res = origin_results["Boy"]
        girl_res = origin_results["Girl"]
        gender_diff_grad = girl_res["grad"] - boy_res["grad"]
        gender_diff_pct = girl_res["est_pct"] - boy_res["est_pct"]
        se_gender_diff_pct = (
            float(np.sqrt(max(gender_diff_grad @ cov_beta @ gender_diff_grad, 0.0)))
            * 100.0
        )
        pval_gender_diff = (
            float(2.0 * (1.0 - norm.cdf(abs(gender_diff_pct / se_gender_diff_pct))))
            if se_gender_diff_pct > 0 else np.nan
        )

        for sex_label in ["Boy", "Girl"]:
            res = origin_results[sex_label]
            is_ref = origin == "German" and sex_label == "Boy"

            rows.append({
                "gender_origin_group": f"{sex_label} x {origin}",
                "origin_group": origin,
                "child_gender": sex_label,
                "mean": res["est_pct"],
                "se": res["se_pct"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
                "pval": res["pval"],
                "diff_vs_boy_german": res["diff_pct"],
                "se_diff": res["se_diff_pct"],
                "pval_diff": res["pval_diff"],
                "pval_gender_diff": pval_gender_diff if sex_label == "Girl" else np.nan,
            })

    return pd.DataFrame(rows)


def generate_ame_2x4_plot(
    pred_cache, cov_beta, ordered_groups,
    output_path="predicted_probs_horizontal_2x4_Multigroup.pdf",
):
    print(f"Generating 2x4 AME Figure -> {output_path}")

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

    origin_display_map = {
        "German": "German",
        "EU": "EU",
        "Resettler": "Resettler",
        "Turkey": "Turkey",
        "Ex-Yugoslavia": "Ex-Yugo",
        "MENA": "MENA",
        "Other non-EU": "Non-EU",
    }

    pred_base_low = compute_nonlinear_subgroup_effects_fast(
        pred_cache, cov_beta, ordered_groups, parent_col=None
    )
    ame_f_voc = compute_nonlinear_subgroup_effects_fast(
        pred_cache, cov_beta, ordered_groups, parent_col="father_edu", edu_level=1
    )
    ame_f_hs = compute_nonlinear_subgroup_effects_fast(
        pred_cache, cov_beta, ordered_groups, parent_col="father_edu", edu_level=2
    )
    ame_f_uni = compute_nonlinear_subgroup_effects_fast(
        pred_cache, cov_beta, ordered_groups, parent_col="father_edu", edu_level=3
    )
    ame_m_voc = compute_nonlinear_subgroup_effects_fast(
        pred_cache, cov_beta, ordered_groups, parent_col="mother_edu", edu_level=1
    )
    ame_m_hs = compute_nonlinear_subgroup_effects_fast(
        pred_cache, cov_beta, ordered_groups, parent_col="mother_edu", edu_level=2
    )
    ame_m_uni = compute_nonlinear_subgroup_effects_fast(
        pred_cache, cov_beta, ordered_groups, parent_col="mother_edu", edu_level=3
    )

    # Separate x-axis for panel 1: baseline probabilities in percent
    x_min_base = min(
        -2.0, np.floor(pred_base_low["ci_low"].min() / 10.0) * 10.0 - 2.0
    )
    x_max_base = np.ceil(pred_base_low["ci_high"].max() / 10.0) * 10.0 + 2.0

    # Shared x-axis for the six AME panels: percentage points
    ame_panels = [
        ame_f_voc, ame_f_hs, ame_f_uni, ame_m_voc, ame_m_hs, ame_m_uni,
    ]

    x_min_ame = min(
        0.0,
        np.floor(min(tbl["ci_low"].min() for tbl in ame_panels) / 10.0) * 10.0 - 2.0,
    )
    x_max_ame = max(
        0.0,
        np.ceil(max(tbl["ci_high"].max() for tbl in ame_panels) / 10.0) * 10.0 + 2.0,
    )

    def plot_panel(
        ax, plot_df, panel_title, x_min, x_max,
        tick_step=20.0, show_left_origins=False,
    ):
        df_p = plot_df.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(df_p))
        marker_map = {"Boy": "o", "Girl": "s"}
        ref_blue = "#164c9c"
        light_blue = "#4a90e2"

        for i, row in df_p.iterrows():
            marker = marker_map.get(row["child_gender"], "o")
            is_ref = row["origin_group"] == "German" and row["child_gender"] == "Boy"
            is_girl = row["child_gender"] == "Girl"
            is_migrant = row["origin_group"] != "German"
            pval_g_diff = row.get("pval_gender_diff", np.nan)

            # H3: migrant girls versus boys of the same origin
            is_migrant_girl_sig_diff = (
                is_girl and is_migrant
                and pd.notna(pval_g_diff) and pval_g_diff < 0.05
            )

            # H1 / H2: German girls or migrant boys versus German boys
            is_sig_diff = (
                pd.notna(row.get("pval_diff", np.nan)) and row["pval_diff"] < 0.05
            )

            if is_ref:
                pt_color = ref_blue
            elif is_girl and is_migrant:
                pt_color = light_blue if is_migrant_girl_sig_diff else "#9a9a9a"
            elif is_sig_diff:
                pt_color = "#000000"
            else:
                pt_color = "#9a9a9a"

            pt_alpha = (
                1.0 if (is_ref or is_migrant_girl_sig_diff or is_sig_diff) else 0.85
            )
            z_ord = (
                6 if (is_ref or is_migrant_girl_sig_diff)
                else (5 if is_sig_diff else 3)
            )

            ax.errorbar(
                row["mean"], i, xerr=1.96 * row["se"],
                fmt=marker, color=pt_color, ecolor=pt_color,
                alpha=pt_alpha, elinewidth=2.6, markersize=13.5,
                capsize=4.5, zorder=z_ord,
            )

        tick_start = np.ceil(x_min / 10.0) * 10.0
        tick_end = np.floor(x_max / 10.0) * 10.0
        all_10_ticks = np.arange(tick_start, tick_end + 0.1, 10.0)
        label_ticks = [t for t in all_10_ticks if np.isclose(t % tick_step, 0.0)]

        ax.set_xlim(x_min, x_max)
        ax.set_xticks(label_ticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))

        for xt in all_10_ticks:
            if not np.isclose(xt, 0.0):
                ax.axvline(
                    xt, color="#bdbdbd", linestyle=":", linewidth=1.1, zorder=1
                )

        ax.axvline(0.0, color="black", linestyle="-", linewidth=1.6, zorder=2)

        german_boys = df_p[
            (df_p["origin_group"] == "German") & (df_p["child_gender"] == "Boy")
        ]

        if len(german_boys) == 1:
            ax.axvline(
                german_boys["mean"].iloc[0],
                color=ref_blue, linestyle="--", linewidth=2.4, zorder=2,
            )

        ax.set_ylim(-0.7, len(df_p) - 0.3)
        ax.set_yticks(y)
        ax.set_yticklabels([""] * len(df_p))
        ax.tick_params(axis="y", length=0)

        for idx_start in range(0, len(df_p), 2):
            if idx_start + 1 < len(df_p):
                if idx_start > 0:
                    ax.axhline(
                        idx_start - 0.5,
                        color="#b0b0b0", linestyle="-", linewidth=1.1, zorder=1,
                    )

                if show_left_origins:
                    raw_lbl = df_p.loc[idx_start, "origin_group"]
                    ax.text(
                        -0.03, idx_start + 0.5,
                        origin_display_map.get(raw_lbl, raw_lbl),
                        transform=ax.get_yaxis_transform(),
                        ha="right", va="center",
                        fontsize=28, fontweight="medium", color="#000000",
                    )

        ax.tick_params(axis="x", which="major", labelsize=25, labelbottom=True)
        ax.set_title(panel_title, fontsize=32, fontweight="bold", pad=16)
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig, axes = plt.subplots(2, 4, figsize=(28, 18.0), sharex=False, sharey=False)

    # Panel 1: separate scale with 10-point tick labels
    plot_panel(
        axes[0, 0], pred_base_low,
        "Predicted probability (%)\n(both parents low education)",
        x_min=x_min_base, x_max=x_max_base,
        tick_step=10.0, show_left_origins=True,
    )
    axes[1, 0].axis("off")

    legend_handles = [
        Line2D(
            [0], [0], marker="o", color="#333333",
            label="Son", markersize=14, linestyle="None",
        ),
        Line2D(
            [0], [0], marker="s", color="#333333",
            label="Daughter", markersize=14, linestyle="None",
        ),
        Line2D(
            [0], [0], marker="o", color="#164c9c",
            label="German Son (Ref.)", markersize=14,
            linestyle="--", linewidth=2.6,
        ),
        Line2D(
            [0], [0], marker="o", color="#000000",
            label=r"Sig. vs. German Son", markersize=14, linestyle="None",
        ),
        Line2D(
            [0], [0], marker="s", color="#4a90e2",
            label=r"Sig. vs. same-origin Son", markersize=14, linestyle="None",
        ),
        Line2D(
            [0], [0], marker="o", color="#9a9a9a",
            label=r"Not significant", markersize=14, linestyle="None",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.09, 0.46),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#b0b0b0",
        fontsize=24,
        labelspacing=0.95,
        ncol=1,
    )

    # Panels 2–7: shared AME scale with 20-point tick labels
    plot_panel(
        axes[0, 1], ame_f_voc, "Father: Vocational vs. Low",
        x_min=x_min_ame, x_max=x_max_ame,
        tick_step=20.0, show_left_origins=False,
    )
    plot_panel(
        axes[0, 2], ame_f_hs, "Father: High School vs. Low",
        x_min=x_min_ame, x_max=x_max_ame,
        tick_step=20.0, show_left_origins=False,
    )
    plot_panel(
        axes[0, 3], ame_f_uni, "Father: University vs. Low",
        x_min=x_min_ame, x_max=x_max_ame,
        tick_step=20.0, show_left_origins=False,
    )
    plot_panel(
        axes[1, 1], ame_m_voc, "Mother: Vocational vs. Low",
        x_min=x_min_ame, x_max=x_max_ame,
        tick_step=20.0, show_left_origins=True,
    )
    plot_panel(
        axes[1, 2], ame_m_hs, "Mother: High School vs. Low",
        x_min=x_min_ame, x_max=x_max_ame,
        tick_step=20.0, show_left_origins=False,
    )
    plot_panel(
        axes[1, 3], ame_m_uni, "Mother: University vs. Low",
        x_min=x_min_ame, x_max=x_max_ame,
        tick_step=20.0, show_left_origins=False,
    )

    fig.subplots_adjust(
        left=0.09, right=0.99, top=0.94,
        bottom=0.05, wspace=0.04, hspace=0.22,
    )
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    print(f"-> Saved 2x4 AME Figure to {output_path}")


# =============================================================================
# EXECUTION & OUTPUT GENERATION
# =============================================================================
if __name__ == "__main__":
    generate_log_odds_appendix_table(
        output_path=f"log_odds_appendix_{output_stub}.tex"
    )
    generate_hypothesis_latex_ame_table(
        pred_cache, cov_beta, output_path=f"ame_table_{output_stub}.tex"
    )
    generate_ame_2x4_plot(
        pred_cache, cov_beta, ordered_groups,
        output_path=f"predicted_probs_horizontal_2x4_{output_stub}.pdf",
    )

    print("\nAll outputs generated successfully from cache!")


# =============================================================================
# CLEANUP
# =============================================================================
sys.stdout = original_stdout
sys.stderr = original_stderr
log_file.close()