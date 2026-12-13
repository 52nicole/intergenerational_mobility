import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import norm


CACHE_FILE = "dml_model_cache.pkl"

if not os.path.exists(CACHE_FILE):
    raise FileNotFoundError("Cache file not found! Please run _04_DML.py first.")

print("Loading DML cache from disk...")
with open(CACHE_FILE, "rb") as f:
    cache_data = pickle.load(f)

gate_models_ordered = cache_data["gate_models_ordered"]
origin_order = cache_data["origin_order"]


# =============================================================================
# 1. AUTOMATIC 15-COLUMN LANDSCAPE LATEX GATE TABLE (3-ROW VERSION 1A)
# =============================================================================
def generate_exact_latex_gate_table(
    models_dict, origin_order, output_path="gate_table_Multigroup.tex"
):
    origin_display = [
        ("German", "German"),
        ("EU", "EU"),
        ("Resettler", "Resettler"),
        ("Turkey", "Turkey"),
        ("Ex-Yugoslavia", "Ex-Yugoslavia"),
        ("MENA", "MENA"),
        ("Other non-EU", "Other Non-EU"),
    ]

    def fmt_cell(v_pp, se_pp, diff_pp, p_val, p_diff, gender, origin):
        if pd.isna(v_pp):
            return "", "", ""

        # Row 1: absolute value with significance stars against zero
        stars_abs = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.10 else ""
        c_s = f"{v_pp:.1f}{stars_abs}"

        # Row 2: standard error in parentheses
        s_s = f"({se_pp:.1f})"

        # Row 3: difference in square brackets [Diff.]
        if origin == "German" and gender == "Boy":
            d_s = r"\textit{[Ref.]}"
        elif pd.isna(diff_pp):
            d_s = r"\textit{[n/a]}"
        else:
            stars_diff = "***" if p_diff < 0.01 else "**" if p_diff < 0.05 else "*" if p_diff < 0.10 else ""
            sign_str = "+" if diff_pp >= 0 else ""
            d_s = f"[{sign_str}{diff_pp:.1f}{stars_diff}]"

        return c_s, s_s, d_s

    col_spec = "l" + " cc" * len(origin_display)
    header_groups = []
    cmidrules = []
    header_sub = [r"\textbf{Treatment (vs. Low Edu)}"]

    for idx, (_, disp_name) in enumerate(origin_display):
        c1 = 2 + idx * 2
        c2 = c1 + 1
        title_str = rf"\textbf{{Ref.: {disp_name}}}" if idx == 0 else rf"\textbf{{{disp_name}}}"
        header_groups.append(rf"& \multicolumn{{2}}{{c}}{{{title_str}}}")
        cmidrules.append(rf"\cmidrule(lr){{{c1}-{c2}}}")
        header_sub.append(r"& \textbf{Boy} & \textbf{Girl}")

    lines = []
    lines.append(r"\begin{landscape}")
    lines.append(r"    \begin{table}[p]")
    lines.append(r"        \centering")
    lines.append(r"        \caption{}")
    lines.append(r"        \label{tab:gates_gymnasium}")
    lines.append(r"        ")
    lines.append(r"        \resizebox{\linewidth}{!}{%")
    lines.append(rf"            \begin{{tabular}}{{{col_spec}}}")
    lines.append(r"                \toprule")
    lines.append("                " + " ".join(header_groups) + r" \\")
    lines.append("                " + " ".join(cmidrules))
    lines.append("                " + " ".join(header_sub) + r" \\")
    lines.append(r"                \midrule")

    for row_label, res_obj in models_dict.items():
        tbl = res_obj["cate_gender_origin"]
        coef_cells = []
        se_cells = []
        diff_cells = []

        for raw_origin, _ in origin_display:
            for gender in ["Boy", "Girl"]:
                grp = f"{gender} x {raw_origin}"
                row = tbl.loc[grp]
                val_pp = row["mean"] * 100.0
                se_pp = row["se"] * 100.0
                pval = row["pval"]

                if gender == "Girl" and raw_origin != "German":
                    diff_pp = row["gender_diff"] * 100.0
                    pval_diff = row["pval_gender_diff"]
                else:
                    diff_pp = row["diff_vs_ref"] * 100.0
                    pval_diff = row["pval_diff"]

                c_s, s_s, d_s = fmt_cell(
                    val_pp, se_pp, diff_pp, pval, pval_diff, gender, raw_origin
                )
                coef_cells.append(c_s)
                se_cells.append(s_s)
                diff_cells.append(d_s)

        lines.append(f"                {row_label} & " + " & ".join(coef_cells) + r" \\")
        lines.append("                & " + " & ".join(se_cells) + r" \\")
        lines.append("                & " + " & ".join(diff_cells) + r" \\[5pt]")

    lines.append(r"                \midrule")
    lines.append(r"            \end{tabular}%")
    lines.append(r"        }")
    lines.append(r"        ")
    lines.append(r"        \vspace{-4pt}")
    lines.append(r"        \footnotesize")
    lines.append(r"        \begin{tabularx}{\linewidth}{Xc Xc Xc Xc Xc Xc}")
    lines.append(r"            \multicolumn{12}{l}{\textit{Model Summary: Overall Average Treatment Effects (ATEs, pp) and Sample Sizes}} \\[3pt]")

    short_names = [
        "Father: Voc.", "Father: HS", "Father: Uni.",
        "Mother: Voc.", "Mother: HS", "Mother: Uni.",
    ]
    model_items = list(models_dict.items())

    ate_line, se_line, n_line = [], [], []
    for s_name, (_, res_obj) in zip(short_names, model_items):
        s_row = res_obj["summary"].iloc[0]
        ate_pp = s_row["ate"] * 100.0
        se_pp = s_row["ate_se"] * 100.0
        n_obs = int(s_row["n_obs"])

        if np.isfinite(se_pp) and se_pp > 0:
            ate_p = 2.0 * norm.sf(abs(ate_pp / se_pp))
        else:
            ate_p = np.nan

        stars = (
            "***" if ate_p < 0.01 else
            "**" if ate_p < 0.05 else
            "*" if ate_p < 0.10 else ""
        )

        ate_line.extend([s_name, f"{ate_pp:.1f}{stars}"])
        se_line.extend(["", f"({se_pp:.1f})"])
        n_line.extend([r"$N$", f"{n_obs:,}"])

    lines.append("            " + " & ".join(ate_line) + r" \\[-1pt]")
    lines.append("            " + " & ".join(se_line) + r" \\[2pt]")
    lines.append("            " + " & ".join(n_line) + r" \\[3pt]")
    lines.append(r"            \bottomrule")
    lines.append(r"        \end{tabularx}")
    lines.append(r"")
    lines.append(r"        \vspace{4pt}")
    lines.append(r"        \begin{minipage}{\linewidth}")
    lines.append(r"            \footnotesize")
    lines.append(r"            \textit{Notes:} * $p < 0.10$, ** $p < 0.05$, *** $p < 0.01$. \\")
    lines.append(r"            Table reports Causal Forest DML GATEs in percentage points. Row 1 reports absolute effects (tested against zero); Row 2 reports standard errors in parentheses; Row 3 reports hypothesis-driven differences in square brackets \textit{[Diff.]}: Column 2 (\textit{German Girl}) tests H1; immigrant \textit{Boy} columns test H2 against German boys; immigrant \textit{Girl} columns test H3 against boys of the same origin. \\")
    lines.append(r"        \end{minipage}")
    lines.append(r"    \end{table}")
    lines.append(r"\end{landscape}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"-> Saved 3-row GATE Table to {output_path}")


# =============================================================================
# 2. APPENDIX: NUISANCE MODEL PERFORMANCE LATEX TABLE
# =============================================================================
def generate_nuisance_appendix_table(
    models_dict, output_path="dml_nuisance_performance_appendix.tex"
):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"    \centering")
    lines.append(r"    \caption{Out-of-Fold Performance Metrics of Nuisance Models (3-Fold Household-Clustered CV)}")
    lines.append(r"    \label{tab:dml_nuisance_perf}")
    lines.append(r"    \begin{small}")
    lines.append(r"    \begin{tabular}{l ccc ccc}")
    lines.append(r"        \toprule")
    lines.append(r"        & \multicolumn{3}{c}{\textbf{Outcome Model ($Y$: Gymnasium)}} & \multicolumn{3}{c}{\textbf{Propensity Model ($T$: Treatment)}} \\")
    lines.append(r"        \cmidrule(lr){2-4} \cmidrule(lr){5-7}")
    lines.append(r"        \textbf{Comparison} & \textbf{RMSE} & \textbf{$R^2$} & \textbf{Brier} & \textbf{Accuracy} & \textbf{ROC-AUC} & \textbf{LogLoss} \\")
    lines.append(r"        \midrule")

    for name, res_obj in models_dict.items():
        perf = res_obj["performance"]
        y_rmse = perf.loc[(perf["metric_group"] == "model_y") & (perf["metric"] == "RMSE"), "value"].values[0]
        y_r2 = perf.loc[(perf["metric_group"] == "model_y") & (perf["metric"] == "R2"), "value"].values[0]
        y_brier = perf.loc[(perf["metric_group"] == "model_y") & (perf["metric"] == "Brier"), "value"].values[0]

        t_acc = perf.loc[(perf["metric_group"] == "model_t") & (perf["metric"] == "Accuracy"), "value"].values[0]
        t_auc = perf.loc[(perf["metric_group"] == "model_t") & (perf["metric"] == "ROC_AUC"), "value"].values[0]
        t_ll = perf.loc[(perf["metric_group"] == "model_t") & (perf["metric"] == "LogLoss"), "value"].values[0]

        display_name = name.replace(" -- ", " vs. Low: ")
        lines.append(f"        {display_name} & {y_rmse:.3f} & {y_r2:.3f} & {y_brier:.3f} & {t_acc:.3f} & {t_auc:.3f} & {t_ll:.3f} \\\\")

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"    \end{small}")
    lines.append(r"    \vspace{4pt}")
    lines.append(r"    \begin{minipage}{\linewidth}")
    lines.append(r"        \footnotesize")
    lines.append(r"        \textit{Notes:} Out-of-fold performance measures obtained via 3-fold cross-validation clustered at the household level (\texttt{idhh}). Outcome models ($Y$) are Random Forest Regressors; propensity score models ($T$) are Random Forest Classifiers.")
    lines.append(r"    \end{minipage}")
    lines.append(r"\end{table}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"-> Saved Nuisance Appendix Table to {output_path}")


# =============================================================================
# 3. 2x3 HORIZONTAL PANEL PLOT
# =============================================================================
def generate_dml_plots(
    models_dict, origin_order, output_path="cate_horizontal_2x3_Multigroup.pdf"
):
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
        "Other non-EU": "Non-EU"
    }

    def prepare_cate_plot_table(cate_table, origin_order):
        df_p = cate_table.reset_index().copy()
        if "gender_origin_group" not in df_p.columns:
            df_p = df_p.rename(columns={df_p.columns[0]: "gender_origin_group"})

        split_cols = df_p["gender_origin_group"].astype(str).str.split(" x ", n=1, expand=True)
        df_p["child_gender"] = split_cols[0]
        df_p["origin_group"] = split_cols[1]

        group_order = [f"{g} x {o}" for o in origin_order for g in ["Boy", "Girl"]]
        df_p["gender_origin_group"] = pd.Categorical(
            df_p["gender_origin_group"], categories=group_order, ordered=True
        )
        df_p = df_p.sort_values("gender_origin_group").reset_index(drop=True)

        for col in ["mean", "se", "ci_low", "ci_high", "diff_vs_ref"]:
            if col in df_p.columns:
                df_p[col] = df_p[col] * 100.0

        # A valid difference test requires the covariance between estimates.
        # Do not construct a fallback assuming zero covariance.
        if "pval_gender_diff" not in df_p.columns:
            df_p["pval_gender_diff"] = np.nan

        return df_p

    def plot_horizontal_gate_panel(
        ax, plot_df, panel_title, x_min, x_max,
        show_left_origins=False, show_xlabels=True
    ):
        df_p = plot_df.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(df_p))
        marker_map = {"Boy": "o", "Girl": "s"}
        ref_blue = "#164c9c"
        light_blue = "#4a90e2"

        for i, row in df_p.iterrows():
            if pd.isna(row["mean"]):
                continue

            marker = marker_map.get(row["child_gender"], "o")
            is_ref = (row["origin_group"] == "German" and row["child_gender"] == "Boy")
            is_girl = (row["child_gender"] == "Girl")
            is_migrant = (row["origin_group"] != "German")
            pval_g_diff = row.get("pval_gender_diff", np.nan)

            # Migrant girls who differ significantly from boys of the same origin group
            is_migrant_girl_sig_diff = (
                is_girl and is_migrant and pd.notna(pval_g_diff) and pval_g_diff < 0.05
            )
            is_sig_diff = pd.notna(row.get("pval_diff", np.nan)) and row["pval_diff"] < 0.05

            if is_ref:
                pt_color = ref_blue
            elif is_girl and is_migrant:
                pt_color = light_blue if is_migrant_girl_sig_diff else "#9a9a9a"
            elif is_sig_diff:
                pt_color = "#000000"
            else:
                pt_color = "#9a9a9a"

            pt_alpha = 1.0 if (is_ref or is_migrant_girl_sig_diff or is_sig_diff) else 0.85
            z_ord = 6 if (is_ref or is_migrant_girl_sig_diff) else (5 if is_sig_diff else 3)

            ax.errorbar(
                row["mean"], i, xerr=1.96 * row["se"],
                fmt=marker, color=pt_color, ecolor=pt_color, alpha=pt_alpha,
                elinewidth=2.6, markersize=13.5, capsize=4.5, zorder=z_ord,
            )

        tick_start = np.ceil(x_min / 10.0) * 10.0
        tick_end = np.floor(x_max / 10.0) * 10.0
        all_10_ticks = np.arange(tick_start, tick_end + 0.1, 10.0)
        label_20_ticks = [t for t in all_10_ticks if np.isclose(t % 20, 0.0)]

        ax.set_xlim(x_min, x_max)
        ax.set_xticks(label_20_ticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))

        for xt in all_10_ticks:
            if not np.isclose(xt, 0.0):
                ax.axvline(xt, color="#bdbdbd", linestyle=":", linewidth=1.1, zorder=1)

        ax.axvline(0.0, color="black", linestyle="-", linewidth=1.6, zorder=2)

        german_boys = df_p[
            (df_p["origin_group"] == "German") & (df_p["child_gender"] == "Boy")
        ]
        if len(german_boys) == 1 and pd.notna(german_boys["mean"].iloc[0]):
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
                    origin_lbl = origin_display_map.get(df_p.loc[idx_start, "origin_group"], "")
                    ax.text(
                        -0.03, idx_start + 0.5, origin_lbl,
                        transform=ax.get_yaxis_transform(),
                        ha="right", va="center",
                        fontsize=28, fontweight="medium", color="#000000",
                    )

        ax.tick_params(axis="x", which="major", labelsize=25, labelbottom=show_xlabels)
        ax.set_title(panel_title, fontsize=32, fontweight="bold", pad=16)
        ax.set_xlabel("")
        ax.set_ylabel("")

    plot_f_voc = prepare_cate_plot_table(models_dict["Father -- Vocational"]["cate_gender_origin"], origin_order)
    plot_f_hs = prepare_cate_plot_table(models_dict["Father -- High school"]["cate_gender_origin"], origin_order)
    plot_f_uni = prepare_cate_plot_table(models_dict["Father -- University"]["cate_gender_origin"], origin_order)
    plot_m_voc = prepare_cate_plot_table(models_dict["Mother -- Vocational"]["cate_gender_origin"], origin_order)
    plot_m_hs = prepare_cate_plot_table(models_dict["Mother -- High school"]["cate_gender_origin"], origin_order)
    plot_m_uni = prepare_cate_plot_table(models_dict["Mother -- University"]["cate_gender_origin"], origin_order)

    all_plot_tables = [plot_f_voc, plot_f_hs, plot_f_uni, plot_m_voc, plot_m_hs, plot_m_uni]
    x_min_all = min(0.0, np.floor(min(t["ci_low"].min() for t in all_plot_tables) / 10.0) * 10.0 - 2.0)
    x_max_all = max(0.0, np.ceil(max(t["ci_high"].max() for t in all_plot_tables) / 10.0) * 10.0 + 2.0)

    fig, axes = plt.subplots(2, 3, figsize=(30, 18.0), sharex=False, sharey=False)

    plot_horizontal_gate_panel(
        axes[0, 0], plot_f_voc, "Father: Vocational vs. Low",
        x_min=x_min_all, x_max=x_max_all, show_left_origins=True, show_xlabels=True,
    )
    plot_horizontal_gate_panel(
        axes[0, 1], plot_f_hs, "Father: High School vs. Low",
        x_min=x_min_all, x_max=x_max_all, show_left_origins=False, show_xlabels=True,
    )
    plot_horizontal_gate_panel(
        axes[0, 2], plot_f_uni, "Father: University vs. Low",
        x_min=x_min_all, x_max=x_max_all, show_left_origins=False, show_xlabels=True,
    )

    plot_horizontal_gate_panel(
        axes[1, 0], plot_m_voc, "Mother: Vocational vs. Low",
        x_min=x_min_all, x_max=x_max_all, show_left_origins=True, show_xlabels=True,
    )
    plot_horizontal_gate_panel(
        axes[1, 1], plot_m_hs, "Mother: High School vs. Low",
        x_min=x_min_all, x_max=x_max_all, show_left_origins=False, show_xlabels=True,
    )
    plot_horizontal_gate_panel(
        axes[1, 2], plot_m_uni, "Mother: University vs. Low",
        x_min=x_min_all, x_max=x_max_all, show_left_origins=False, show_xlabels=True,
    )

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
        loc="center right",
        ncol=1,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#b0b0b0",
        fontsize=24,
        labelspacing=0.95,
        bbox_to_anchor=(0.99, 0.5),
    )

    fig.subplots_adjust(
        left=0.06, right=0.79, top=0.94, bottom=0.12, wspace=0.08, hspace=0.22
    )
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    print(f"-> Saved CATE 2x3 Horizontal Panel Plot to {output_path}")


if __name__ == "__main__":
    print("\n==============================================================")
    print("GENERATING DML OUTPUTS FROM CACHE")
    print("==============================================================")

    generate_exact_latex_gate_table(gate_models_ordered, origin_order)
    generate_nuisance_appendix_table(gate_models_ordered)
    generate_dml_plots(gate_models_ordered, origin_order)

    print("\nAll DML outputs generated successfully!")