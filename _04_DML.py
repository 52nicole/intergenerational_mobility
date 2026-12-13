import sys
import os
import pickle
import copy
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (
    mean_squared_error, r2_score, brier_score_loss,
    accuracy_score, roc_auc_score, log_loss
)
import statsmodels.formula.api as smf
from econml.dml import CausalForestDML


# =============================================================================
# LOGGING (TEE)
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


log_file = open("DML_output_log.txt", "w", encoding="utf-8")
original_stdout = sys.stdout
original_stderr = sys.stderr
sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)


# =============================================================================
# 1. LOAD DATA AND BASIC PREPARATION
# =============================================================================
CLUSTER_COL = "idhh"
CACHE_FILE = "dml_model_cache.pkl"

df_cf = pd.read_pickle("prepared_data_grouped_origin_categories.pkl").copy()

# Center age
df_cf["age_c"] = df_cf["tpalter_1"] - df_cf["tpalter_1"].mean()

origin_order = [
    "German", "EU", "Resettler", "Turkey",
    "Ex-Yugoslavia", "MENA", "Other non-EU"
]

edu_labels = {
    0: "Low",
    1: "Vocational",
    2: "High school",
    3: "University"
}

df_cf["origin_group"] = pd.Categorical(
    df_cf["origin_group"], categories=origin_order, ordered=False
)

print("Distribution of origin_group:")
print(df_cf["origin_group"].value_counts(dropna=False))


# =============================================================================
# 2. PERFORMANCE CHECKS FOR NUISANCE MODELS
# =============================================================================
def evaluate_binary_nuisance_models(
    df_sub, other_parent_col, cluster_col=CLUSTER_COL, origin_order=None
):
    df_eval = df_sub.copy()

    if origin_order is not None:
        df_eval["origin_group"] = pd.Categorical(
            df_eval["origin_group"], categories=origin_order, ordered=False
        )

    origin_dummies = pd.get_dummies(
        df_eval["origin_group"], prefix="origin", drop_first=True, dtype=float
    )

    X_eval = pd.concat([
        df_eval[["child_female", "age_c", "city"]].astype(float),
        origin_dummies
    ], axis=1)

    W_eval = pd.concat([
        df_eval[[other_parent_col]].astype(float),
        pd.get_dummies(df_eval["land"], prefix="land", drop_first=True, dtype=float),
        pd.get_dummies(df_eval["year"], prefix="year", drop_first=True, dtype=float)
    ], axis=1)

    Z_eval = pd.concat(
        [X_eval.reset_index(drop=True), W_eval.reset_index(drop=True)], axis=1
    )

    Y_eval = df_eval["gymnasium_Y"].astype(float).values
    T_eval = df_eval["T_bin"].astype(int).values
    groups_eval = df_eval[cluster_col].values

    # model_y performance (GroupKFold)
    rf_y = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=30, random_state=42, n_jobs=-1
    )
    cv_y = GroupKFold(n_splits=3)
    y_pred_oof = cross_val_predict(
        rf_y, Z_eval, Y_eval, groups=groups_eval, cv=cv_y, n_jobs=-1
    )

    y_rmse = np.sqrt(mean_squared_error(Y_eval, y_pred_oof))
    y_r2 = r2_score(Y_eval, y_pred_oof)
    y_brier = brier_score_loss(Y_eval, np.clip(y_pred_oof, 0, 1))

    # model_t performance (StratifiedGroupKFold)
    rf_t = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=30, random_state=42, n_jobs=-1
    )
    cv_t = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    t_pred_proba_oof = cross_val_predict(
        rf_t, Z_eval, T_eval, groups=groups_eval,
        cv=cv_t, method="predict_proba", n_jobs=-1
    )[:, 1]

    t_pred_label_oof = (t_pred_proba_oof >= 0.5).astype(int)

    t_acc = accuracy_score(T_eval, t_pred_label_oof)
    t_auc = roc_auc_score(T_eval, t_pred_proba_oof)
    t_logloss = log_loss(T_eval, np.clip(t_pred_proba_oof, 1e-6, 1 - 1e-6))

    perf = pd.DataFrame({
        "metric_group": ["model_y", "model_y", "model_y", "model_t", "model_t", "model_t"],
        "metric": ["RMSE", "R2", "Brier", "Accuracy", "ROC_AUC", "LogLoss"],
        "value": [y_rmse, y_r2, y_brier, t_acc, t_auc, t_logloss]
    })

    return perf.round(4)


# =============================================================================
# 3. MAIN FUNCTION: CAUSAL FOREST DML (WITH PRECISE H1/H2/H3 CONTRASTS)
# =============================================================================
def run_cf_binary_reference(
    df, treatment_col, other_parent_col, reference_level, target_level,
    model_name, cluster_col=CLUSTER_COL, origin_order=None
):
    df_sub = df[df[treatment_col].isin([reference_level, target_level])].copy()
    df_sub["T_bin"] = (df_sub[treatment_col] == target_level).astype(int)

    if origin_order is not None:
        df_sub["origin_group"] = pd.Categorical(
            df_sub["origin_group"], categories=origin_order, ordered=False
        )

    perf_table = evaluate_binary_nuisance_models(
        df_sub=df_sub, other_parent_col=other_parent_col,
        cluster_col=cluster_col, origin_order=origin_order
    )

    print(f"\nPerformance metrics for {model_name}: {edu_labels[target_level]} vs {edu_labels[reference_level]}")
    print(perf_table)

    origin_dummies = pd.get_dummies(
        df_sub["origin_group"], prefix="origin", drop_first=True, dtype=float
    )

    X = pd.concat([
        df_sub[["child_female", "age_c", "city"]].astype(float),
        origin_dummies
    ], axis=1)

    W = pd.concat([
        df_sub[[other_parent_col]].astype(float),
        pd.get_dummies(df_sub["land"], prefix="land", drop_first=True, dtype=float),
        pd.get_dummies(df_sub["year"], prefix="year", drop_first=True, dtype=float)
    ], axis=1)

    Y = df_sub["gymnasium_Y"].astype(float).values
    T = df_sub["T_bin"].astype(int).values
    groups = df_sub[cluster_col].values

    cf = CausalForestDML(
        model_y=RandomForestRegressor(
            n_estimators=200, min_samples_leaf=30, random_state=42, n_jobs=-1
        ),
        model_t=RandomForestClassifier(
            n_estimators=200, min_samples_leaf=30, random_state=42, n_jobs=-1
        ),
        n_estimators=1000,
        min_samples_leaf=20,
        max_depth=None,
        cv=3,
        random_state=42,
        discrete_treatment=True,
        honest=True
    )

    print(f"\nFitting {model_name}: {edu_labels[target_level]} vs {edu_labels[reference_level]}")
    print(f"N = {len(df_sub)} | Households (clusters) = {df_sub[cluster_col].nunique()}")

    # Outer cross-fitting: every observation receives predictions from models
    # trained on other households only.
    outer_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    X_np = X.to_numpy(dtype=float)
    W_np = W.to_numpy(dtype=float)
    Z_np = np.column_stack([X_np, W_np])

    tau_hat = np.full(len(df_sub), np.nan)
    m_hat = np.full(len(df_sub), np.nan)
    e_hat = np.full(len(df_sub), np.nan)

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(Z_np, T, groups=groups), start=1
    ):
        if np.unique(T[train_idx]).size != 2:
            raise ValueError(
                f"Outer fold {fold}: training data must contain both "
                "treatment levels."
            )

        if np.unique(groups[train_idx]).size < 3:
            raise ValueError(
                f"Outer fold {fold}: insufficient household clusters "
                "for the internal three-fold cross-fitting."
            )

        # The causal forest itself performs internal, group-aware
        # cross-fitting on the outer training sample.
        cf_fold = copy.deepcopy(cf)
        cf_fold.fit(
            Y[train_idx], T[train_idx],
            X=X_np[train_idx], W=W_np[train_idx], groups=groups[train_idx],
        )

        tau_hat[test_idx] = np.asarray(cf_fold.effect(X_np[test_idx])).ravel()

        # Separately fitted nuisance predictions for the outer holdout.
        model_y_fold = RandomForestRegressor(
            n_estimators=200, min_samples_leaf=30, random_state=42, n_jobs=-1,
        )
        model_t_fold = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=30, random_state=42, n_jobs=-1,
        )

        model_y_fold.fit(Z_np[train_idx], Y[train_idx])
        model_t_fold.fit(Z_np[train_idx], T[train_idx])

        m_hat[test_idx] = model_y_fold.predict(Z_np[test_idx])

        treated_col = list(model_t_fold.classes_).index(1)
        e_hat[test_idx] = model_t_fold.predict_proba(Z_np[test_idx])[:, treated_col]

    if not (
        np.isfinite(tau_hat).all()
        and np.isfinite(m_hat).all()
        and np.isfinite(e_hat).all()
    ):
        raise RuntimeError("Outer cross-fitting produced invalid predictions.")

    # Construct conditional outcome predictions from E[Y|X,W], propensity,
    # and the cross-fitted conditional treatment-effect prediction.
    mu0_hat = m_hat - e_hat * tau_hat
    mu1_hat = m_hat + (1.0 - e_hat) * tau_hat

    # Clipping limits extreme weights but can introduce bias. Report its extent.
    e_hat_clipped = np.clip(e_hat, 0.02, 0.98)
    n_clipped = int(np.sum(e_hat != e_hat_clipped))

    print(
        f"Propensity clipping: {n_clipped}/{len(e_hat)} observations "
        "outside [0.02, 0.98]."
    )

    dr_score = (
        mu1_hat - mu0_hat
        + T * (Y - mu1_hat) / e_hat_clipped
        - (1.0 - T) * (Y - mu0_hat) / (1.0 - e_hat_clipped)
    )

    df_sub["dr_score"] = dr_score

    ate_ols = smf.ols("dr_score ~ 1", data=df_sub).fit(
        cov_type="cluster", cov_kwds={"groups": df_sub[cluster_col]}
    )
    ate = float(ate_ols.params["Intercept"])
    ate_se = float(ate_ols.bse["Intercept"])
    ate_lb, ate_ub = ate_ols.conf_int(alpha=0.05).loc["Intercept"].values

    gender_map = {0: "Boy", 1: "Girl"}
    df_sub["child_gender"] = df_sub["child_female"].map(gender_map)
    df_sub["gender_origin_group"] = df_sub["child_gender"] + " x " + df_sub["origin_group"].astype(str)

    groups_to_eval = [f"{g} x {o}" for o in origin_order for g in ["Boy", "Girl"]]

    gate_ols = smf.ols("dr_score ~ 0 + C(gender_origin_group)", data=df_sub).fit(
        cov_type="cluster", cov_kwds={"groups": df_sub[cluster_col]}
    )
    gate_ci = gate_ols.conf_int(alpha=0.05)

    gate_rows = []
    for grp in groups_to_eval:
        n_grp = int((df_sub["gender_origin_group"] == grp).sum())
        param_name = f"C(gender_origin_group)[{grp}]"

        if n_grp > 0 and param_name in gate_ols.params.index:
            mean_val = float(gate_ols.params[param_name])
            se_val = float(gate_ols.bse[param_name])
            ci_low = float(gate_ci.loc[param_name, 0])
            ci_high = float(gate_ci.loc[param_name, 1])
            pval = float(gate_ols.pvalues[param_name])

            gender_part, origin_part = grp.split(" x ")

            # 1. Contrast versus German boy (H1 / H2 / general difference)
            if grp == "Boy x German":
                diff_val, pval_diff = 0.0, np.nan
            else:
                ref_p = "C(gender_origin_group)[Boy x German]"
                if ref_p in gate_ols.params.index:
                    t_test_res = gate_ols.t_test(f"{param_name} - {ref_p} = 0")
                    diff_val = float(np.squeeze(t_test_res.effect))
                    pval_diff = float(np.squeeze(t_test_res.pvalue))
                else:
                    diff_val, pval_diff = np.nan, np.nan

            # 2. Exact t-test: girl versus boy of the same origin group (H3)
            gender_diff = np.nan
            if gender_part == "Girl":
                boy_peer_p = f"C(gender_origin_group)[Boy x {origin_part}]"
                if boy_peer_p in gate_ols.params.index:
                    t_test_peer = gate_ols.t_test(f"{param_name} - {boy_peer_p} = 0")
                    gender_diff = float(np.squeeze(t_test_peer.effect))
                    pval_gender_diff = float(np.squeeze(t_test_peer.pvalue))
                else:
                    pval_gender_diff = np.nan
            else:
                pval_gender_diff = np.nan

        else:
            mean_val, se_val, ci_low, ci_high, pval = np.nan, np.nan, np.nan, np.nan, np.nan
            diff_val, pval_diff = np.nan, np.nan
            gender_diff = np.nan
            pval_gender_diff = np.nan

        gate_rows.append({
            "gender_origin_group": grp,
            "mean": mean_val,
            "se": se_val,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "pval": pval,
            "diff_vs_ref": diff_val,
            "pval_diff": pval_diff,
            "gender_diff": gender_diff,
            "pval_gender_diff": pval_gender_diff,
            "count": n_grp
        })

    cate_gender_origin = pd.DataFrame(gate_rows).set_index("gender_origin_group").round(6)

    result_summary = pd.DataFrame({
        "model": [model_name],
        "comparison": [f"{edu_labels[target_level]} vs {edu_labels[reference_level]}"],
        "reference_level": [reference_level],
        "target_level": [target_level],
        "ate": [ate],
        "ate_se": [ate_se],
        "ci_lower": [float(ate_lb)],
        "ci_upper": [float(ate_ub)],
        "n_obs": [len(df_sub)],
        "n_clusters": [df_sub[cluster_col].nunique()]
    })

    return {
        "summary": result_summary,
        "cate_gender_origin": cate_gender_origin,
        "performance": perf_table
    }


# =============================================================================
# 4. EXECUTION & CACHING
# =============================================================================
if __name__ == "__main__":
    df_mother = df_cf.dropna(subset=[
        CLUSTER_COL, "gymnasium_Y", "mother_edu", "father_edu", "child_female",
        "origin_group", "age_c", "city", "land", "year"
    ]).copy()

    df_father = df_cf.dropna(subset=[
        CLUSTER_COL, "gymnasium_Y", "father_edu", "mother_edu", "child_female",
        "origin_group", "age_c", "city", "land", "year"
    ]).copy()

    print("Fitting Mother Models...")
    m_voc = run_cf_binary_reference(df_mother, "mother_edu", "father_edu", 0, 1, "mother_edu", CLUSTER_COL, origin_order)
    m_hs  = run_cf_binary_reference(df_mother, "mother_edu", "father_edu", 0, 2, "mother_edu", CLUSTER_COL, origin_order)
    m_uni = run_cf_binary_reference(df_mother, "mother_edu", "father_edu", 0, 3, "mother_edu", CLUSTER_COL, origin_order)

    print("\nFitting Father Models...")
    f_voc = run_cf_binary_reference(df_father, "father_edu", "mother_edu", 0, 1, "father_edu", CLUSTER_COL, origin_order)
    f_hs  = run_cf_binary_reference(df_father, "father_edu", "mother_edu", 0, 2, "father_edu", CLUSTER_COL, origin_order)
    f_uni = run_cf_binary_reference(df_father, "father_edu", "mother_edu", 0, 3, "father_edu", CLUSTER_COL, origin_order)

    gate_models_ordered = {
        "Father -- Vocational": f_voc,
        "Father -- High school": f_hs,
        "Father -- University": f_uni,
        "Mother -- Vocational": m_voc,
        "Mother -- High school": m_hs,
        "Mother -- University": m_uni,
    }

    cache_data = {
        "gate_models_ordered": gate_models_ordered,
        "origin_order": origin_order
    }

    with open(CACHE_FILE, "wb") as f:
        pickle.dump(cache_data, f)

    print(f"\nAll DML models successfully estimated and saved to {CACHE_FILE}!")

sys.stdout = original_stdout
sys.stderr = original_stderr
log_file.close()