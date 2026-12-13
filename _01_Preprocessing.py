import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# =============================================================================
# LOGGING
# =============================================================================
class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for file in self.files:
            file.write(obj)
            file.flush()

    def flush(self):
        for file in self.files:
            file.flush()


# =============================================================================
# CONSTANTS
# =============================================================================
ORIGIN_LABELS = {
    0: "German",
    1: "EU",
    2: "Resettler",
    3: "Turkey",
    4: "Ex-Yugoslavia",
    5: "MENA",
    9: "Other non-EU",
}

ORIGIN_ORDER = [
    "German", "EU", "Resettler", "Turkey",
    "Ex-Yugoslavia", "MENA", "Other non-EU",
]

EDU_LABELS = {
    0: "Low",
    1: "Vocational",
    2: "High school",
    3: "University",
}

EDU_ORDER = ["Low", "Vocational", "High school", "University"]

SPECIFIC_ORIGIN_GROUPS = {
    163: 3,  # Turkey
    122: 4,  # Bosnia and Herzegovina
    130: 4,  # Croatia
    140: 4,  # Montenegro
    144: 4,  # North Macedonia
    150: 4,  # Kosovo
    170: 4,  # Serbia
}

MENA_CODES = [
    221,  # Algeria
    252,  # Morocco
    285,  # Tunisia
    287,  # Egypt
    421,  # Yemen
    438,  # Iraq
    439,  # Iran
    441,  # Israel
    445,  # Jordan
    447,  # Qatar
    448,  # Kuwait
    451,  # Lebanon
    456,  # Oman
    469,  # Emirates
    472,  # Saudi Arabia
    475,  # Syria
]

EU15_PLUS_CODES = [
    124,  # Belgium
    143,  # Luxembourg
    126,  # Denmark
    128,  # Finland
    135,  # Ireland
    157,  # Sweden
    129,  # France
    134,  # Greece
    137,  # Italy
    148,  # Netherlands
    151,  # Austria
    153,  # Portugal
    161,  # Spain
    168,  # United Kingdom
    136,  # Iceland
    149,  # Norway
    158,  # Switzerland
    348,  # Canada
    368,  # USA
]

VALID_SCHOOL_TYPES = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
GYMNASIUM_TYPES = [9, 10, 13, 14, 15]

EAST_CODES = [12, 13, 14, 15, 16]
WEST_CODES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

FAMILY_KEYS = ["idhh", "tl0001l"]

PARENT_COLUMNS = [
    "idhh", "tl0001l", "idpers", "edu_4cat",
    "birth_country_exact", "tpalter_1", "year", "tpberichtsquartal",
]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def make_parent_dominance(df):
    df = df.copy()

    df["parent_edu_diff"] = df["mother_edu"] - df["father_edu"]

    conditions = [
        df["mother_edu"] > df["father_edu"],
        df["father_edu"] > df["mother_edu"],
        df["mother_edu"] == df["father_edu"],
    ]

    df["parent_dominance"] = pd.Series(
        np.select(
            conditions,
            ["Mother higher", "Father higher", "Equal education"],
            default=None,
        ),
        index=df.index,
        dtype="object",
    )

    df["mother_higher"] = np.where(df["mother_edu"] > df["father_edu"], 1, 0)
    df["father_higher"] = np.where(df["father_edu"] > df["mother_edu"], 1, 0)
    df["equal_education"] = np.where(df["mother_edu"] == df["father_edu"], 1, 0)

    return df


def map_parent_origin(val):
    """
    Parent-level origin:

    0 = German
    1 = EU15+
    2 = Resettler, assigned later by override
    3 = Turkey
    4 = Ex-Yugoslavia
    5 = MENA
    9 = Other non-EU
    NaN = missing or not classifiable
    """
    if pd.isna(val) or val == 999:
        return np.nan

    try:
        val = int(val)
    except Exception:
        return np.nan

    if val == 1:
        return 0

    if val in EU15_PLUS_CODES:
        return 1

    if val in SPECIFIC_ORIGIN_GROUPS:
        return SPECIFIC_ORIGIN_GROUPS[val]

    if val in MENA_CODES:
        return 5

    if val >= 200 or val in [146, 160, 166]:
        return 9

    return np.nan


def build_origin_variables(df):
    """
    Create parent-level origin and the child's grouped origin.
    """
    df = df.copy()

    father_origin = pd.Series(
        df["father_birth_country"].apply(map_parent_origin),
        index=df.index,
        dtype="float64",
    )

    mother_origin = pd.Series(
        df["mother_birth_country"].apply(map_parent_origin),
        index=df.index,
        dtype="float64",
    )

    father_resettler = (
        df["tm0004p"].between(21, 29)
        if "tm0004p" in df.columns
        else pd.Series(False, index=df.index)
    )

    mother_resettler = (
        df["tm0005p"].between(21, 29)
        if "tm0005p" in df.columns
        else pd.Series(False, index=df.index)
    )

    father_origin = father_origin.mask(father_resettler, 2.0)
    mother_origin = mother_origin.mask(mother_resettler, 2.0)

    df["father_origin_raw"] = father_origin
    df["mother_origin_raw"] = mother_origin

    father_non_eu = father_origin.isin([2.0, 3.0, 4.0, 5.0, 9.0])
    mother_non_eu = mother_origin.isin([2.0, 3.0, 4.0, 5.0, 9.0])

    any_non_eu = father_non_eu | mother_non_eu
    any_eu = (father_origin == 1.0) | (mother_origin == 1.0)

    conditions = [
        (father_origin == 0.0) & (mother_origin == 0.0),
        (father_origin == 2.0) & (mother_origin == 2.0),
        (~any_non_eu) & any_eu,
        (father_origin == 3.0) & (mother_origin == 3.0),
        (father_origin == 4.0) & (mother_origin == 4.0),
        (father_origin == 5.0) & (mother_origin == 5.0),
        any_non_eu,
    ]

    choices = [
        0.0,  # German
        2.0,  # Resettler
        1.0,  # EU
        3.0,  # Turkey
        4.0,  # Ex-Yugoslavia
        5.0,  # MENA
        9.0,  # Other non-EU
    ]

    df["origin_code"] = np.select(conditions, choices, default=np.nan)
    df["origin_group"] = df["origin_code"].map(ORIGIN_LABELS)

    return df


def code_education(df):
    df = df.copy()

    school_conditions = [
        df["ep0200p"].isin([-1, -3, -4, -5, -7, -9]),
        df["ep0200p"].isin([1, 8]),
        df["ep0200p"].isin([2, 3]),
        df["ep0200p"].isin([4, 5]),
        df["ep0200p"].isin([6, 7]),
    ]

    df["school23"] = np.select(
        school_conditions, [0, 1, 3, 4, 5], default=np.nan
    )
    df["school23"] = np.where(df["ep0100p"] == 8, 1, df["school23"])

    vocational_conditions = [
        df["ep0800p"].isin([-1, -3, -4, -5, -7, -9]),
        df["ep0800p"].isin([1, 2, 3]),
        df["ep0800p"].isin(range(4, 15)),
        df["ep0800p"] == 16,
        df["ep0800p"].isin([15, 17]),
        df["ep0800p"].isin([18, 19]),
    ]

    df["voc23"] = np.select(
        vocational_conditions, [0, 3, 4, 5, 6, 7], default=np.nan
    )
    df["voc23"] = np.where(df["ep0500p"] == 8, 2, df["voc23"])

    df["cas23"] = np.where(
        df["school23"].notna() & df["voc23"].notna(), 99.0, np.nan
    )
    df["cas23"] = np.where(
        (df["school23"] == 0) | (df["voc23"] == 0), 99.0, df["cas23"]
    )
    df["cas23"] = np.where(
        (
            df["school23"].isin([0, 1])
            & df["voc23"].isin([1, 2, 3])
        )
        | (
            (df["school23"] == 1)
            & (df["voc23"] == 0)
        ),
        0.0, df["cas23"],
    )
    df["cas23"] = np.where(
        df["school23"].isin([2, 3]) & df["voc23"].isin([0, 1, 2, 3]),
        1.0, df["cas23"],
    )
    df["cas23"] = np.where(
        df["school23"].isin([0, 1, 2, 3]) & df["voc23"].isin([4, 5]),
        2.0, df["cas23"],
    )
    df["cas23"] = np.where(
        (df["school23"] == 4) & df["voc23"].isin([0, 1, 2, 3]),
        3.0, df["cas23"],
    )
    df["cas23"] = np.where(
        (df["school23"] == 4) & df["voc23"].isin([4, 5]),
        4.0, df["cas23"],
    )
    df["cas23"] = np.where(
        (df["school23"] == 5) & df["voc23"].isin([0, 1, 2, 3]),
        5.0, df["cas23"],
    )
    df["cas23"] = np.where(
        (df["school23"] == 5) & df["voc23"].isin([4, 5]),
        6.0, df["cas23"],
    )
    df["cas23"] = np.where(df["voc23"] == 6, 7.0, df["cas23"])
    df["cas23"] = np.where(df["voc23"] == 7, 8.0, df["cas23"])

    df["edu_4cat"] = np.where(df["cas23"].isin([7, 8]), 3, np.nan)
    df["edu_4cat"] = np.where(df["cas23"].isin([5, 6]), 2, df["edu_4cat"])
    df["edu_4cat"] = np.where(df["cas23"].isin([2, 3, 4]), 1, df["edu_4cat"])
    df["edu_4cat"] = np.where(df["cas23"].isin([0, 1]), 0, df["edu_4cat"])

    return df


def make_parent_data(df, valid_family_keys, parent_code, prefix):
    """Build the parent merge table."""
    return (
        df.loc[df["tl0002p"] == parent_code, PARENT_COLUMNS]
        .merge(valid_family_keys, on=FAMILY_KEYS, how="inner")
        .sort_values(
            by=FAMILY_KEYS + ["year", "tpberichtsquartal"],
            ascending=[True, True, False, False],
        )
        .drop_duplicates(subset=FAMILY_KEYS, keep="first")
        .rename(
            columns={
                "idpers": f"{prefix}_id",
                "edu_4cat": f"{prefix}_edu",
                "birth_country_exact": f"{prefix}_birth_country",
                "tpalter_1": f"{prefix}_age",
            }
        )
    )


def make_education_heatmap(df):
    heat = pd.crosstab(
        df["mother_edu_label"],
        df["father_edu_label"],
        normalize="all",
    ) * 100

    return heat.reindex(index=EDU_ORDER, columns=EDU_ORDER, fill_value=0)


# =============================================================================
# MAIN PROGRAM
# =============================================================================
def main():
    # -------------------------------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------------------------------
    mz22 = pd.read_stata("mz2022.dta", convert_categoricals=False)
    mz23 = pd.read_stata("mz2023.dta", convert_categoricals=False)
    mz24 = pd.read_stata("mz2024.dta", convert_categoricals=False)

    mz22["year"] = 2022
    mz23["year"] = 2023
    mz24["year"] = 2024

    mz = pd.concat([mz22, mz23, mz24], axis=0, ignore_index=True)
    df = mz[mz["tpprivathh"] == 1].copy()

    # -------------------------------------------------------------------------
    # 2. BASIC VARIABLES
    # -------------------------------------------------------------------------
    df["child_female"] = np.where(df["tpgeschlecht"] == 2, 1, 0)

    df["city"] = np.select(
        [
            df["gemeindegroessenklasse"].isin([1, 2, 6]),
            df["gemeindegroessenklasse"].isin([3, 4, 5, 7, 8, 9]),
        ],
        [0, 1],
        default=np.nan,
    )

    df["east_west"] = pd.Series(np.nan, index=df.index, dtype="object")
    df.loc[df["land"].isin(EAST_CODES), "east_west"] = "East"
    df.loc[df["land"].isin(WEST_CODES), "east_west"] = "West"

    df["east"] = np.where(
        df["land"].isin(EAST_CODES),
        1,
        np.where(df["land"].isin(WEST_CODES), 0, np.nan),
    )

    print("\nCheck child_female coding:")
    print(pd.crosstab(df["tpgeschlecht"], df["child_female"], dropna=False))

    # -------------------------------------------------------------------------
    # 3. EDUCATION AND COUNTRY OF BIRTH
    # -------------------------------------------------------------------------
    df = code_education(df)

    if "db0303t" in df.columns:
        df["birth_country_exact"] = np.where(
            df["db0200p"] == 1, 1, df["db0303t"]
        )
    else:
        df["birth_country_exact"] = np.where(
            df["db0200p"] == 1, 1, np.nan
        )

    # -------------------------------------------------------------------------
    # 4. TARGET SAMPLE: CHILDREN
    # -------------------------------------------------------------------------
    target_kids = df[
        (df["tpprivathh"] == 1)
        & df["tl0102p"].isin([2, 4])
        & df["tpalter_1"].between(10, 18)
        & df["tl0102l"].isin([1, 3])
        & (df["db0200p"] == 1)
    ].copy()

    target_kids = target_kids[
        target_kids["dc0301p"].isin(VALID_SCHOOL_TYPES)
    ].copy()

    target_kids["gymnasium_Y"] = np.where(
        target_kids["dc0301p"].isin(GYMNASIUM_TYPES), 1, 0
    )

    print(f"\nInitial child observations: {len(target_kids)}")
    print(
        "Unique children before deduplication: "
        f"{target_kids['idpers'].nunique()}"
    )

    # -------------------------------------------------------------------------
    # 5. CHECK UNIQUE PARENTS
    # -------------------------------------------------------------------------
    mother_id_check = (
        df[df["tl0002p"] == 1]
        .groupby(FAMILY_KEYS)["idpers"]
        .nunique()
        .reset_index(name="n_unique_mothers")
    )

    father_id_check = (
        df[df["tl0002p"] == 3]
        .groupby(FAMILY_KEYS)["idpers"]
        .nunique()
        .reset_index(name="n_unique_fathers")
    )

    print("\nDistribution n_unique_mothers:")
    print(mother_id_check["n_unique_mothers"].value_counts().sort_index())

    print("\nDistribution n_unique_fathers:")
    print(father_id_check["n_unique_fathers"].value_counts().sort_index())

    target_kids = (
        target_kids
        .merge(mother_id_check, on=FAMILY_KEYS, how="left")
        .merge(father_id_check, on=FAMILY_KEYS, how="left")
    )

    target_kids["n_unique_mothers"] = (
        target_kids["n_unique_mothers"].fillna(0).astype(int)
    )
    target_kids["n_unique_fathers"] = (
        target_kids["n_unique_fathers"].fillna(0).astype(int)
    )

    target_kids["has_unique_mother"] = (
        target_kids["n_unique_mothers"] == 1
    ).astype(int)
    target_kids["has_unique_father"] = (
        target_kids["n_unique_fathers"] == 1
    ).astype(int)
    target_kids["has_both_parents"] = (
        (target_kids["has_unique_mother"] == 1)
        & (target_kids["has_unique_father"] == 1)
    ).astype(int)

    print("\nChildren observations by number of unique mothers:")
    print(target_kids["n_unique_mothers"].value_counts().sort_index())

    print("\nChildren observations by number of unique fathers:")
    print(target_kids["n_unique_fathers"].value_counts().sort_index())

    print("\nHas both unique parents:")
    print(target_kids["has_both_parents"].value_counts(dropna=False))

    # -------------------------------------------------------------------------
    # 6. SELECT THE BEST OBSERVATION PER CHILD
    # -------------------------------------------------------------------------
    target_kids = (
        target_kids
        .sort_values(
            by=["idpers", "has_both_parents", "year", "tpberichtsquartal"],
            ascending=[True, False, False, False],
        )
        .drop_duplicates(subset=["idpers"], keep="first")
        .reset_index(drop=True)
    )

    print(f"\nChildren after selecting one observation: {len(target_kids)}")
    print("Distribution has_both_parents after selection:")
    print(target_kids["has_both_parents"].value_counts(dropna=False))

    target_kids = target_kids[target_kids["has_both_parents"] == 1].copy()

    print(f"\nChildren with both unique parents: {len(target_kids)}")

    # -------------------------------------------------------------------------
    # 7. BUILD AND MERGE PARENT DATA
    # -------------------------------------------------------------------------
    valid_family_keys = target_kids[FAMILY_KEYS].drop_duplicates()

    # tm0004p and tm0005p remain from the child dataset.
    mothers_merge = make_parent_data(
        df, valid_family_keys, parent_code=1, prefix="mother"
    )
    fathers_merge = make_parent_data(
        df, valid_family_keys, parent_code=3, prefix="father"
    )

    print(f"\nUnique mothers for merge: {len(mothers_merge)}")
    print(f"Unique fathers for merge: {len(fathers_merge)}")

    sample = (
        target_kids
        .merge(
            mothers_merge[
                FAMILY_KEYS
                + ["mother_id", "mother_edu", "mother_birth_country", "mother_age"]
            ],
            on=FAMILY_KEYS,
            how="left",
        )
        .merge(
            fathers_merge[
                FAMILY_KEYS
                + ["father_id", "father_edu", "father_birth_country", "father_age"]
            ],
            on=FAMILY_KEYS,
            how="left",
        )
    )

    print(f"\nRows in merged sample: {len(sample)}")
    print(f"Unique children in merged sample: {sample['idpers'].nunique()}")

    dup_kids = sample[sample.duplicated(subset=["idpers"], keep=False)]
    print(f"Duplicated children after merge: {dup_kids['idpers'].nunique()}")

    for column in ["tm0004p", "tm0005p"]:
        print(f"\nDistribution of {column}:")
        print(sample[column].value_counts(dropna=False).sort_index())

        print(f"\n{column} in 21–29:")
        print(sample[column].between(21, 29).value_counts(dropna=False))

    # -------------------------------------------------------------------------
    # 8. COMPLETE-CASE SAMPLE AND ORIGIN GROUPS
    # -------------------------------------------------------------------------
    final_sample = sample[
        sample["mother_edu"].notnull()
        & sample["father_edu"].notnull()
        & sample["city"].notnull()
        & sample["land"].notnull()
    ].copy()

    final_sample = make_parent_dominance(final_sample)
    final_sample = build_origin_variables(final_sample)

    df_groups = final_sample[
        final_sample["origin_group"].isin(ORIGIN_ORDER)
    ].copy()

    # -------------------------------------------------------------------------
    # 9. CHECKS
    # -------------------------------------------------------------------------
    print("\n====================================================")
    print("DATA PREPARATION COMPLETED")
    print("====================================================")
    print(f"Final sample before origin filtering: {len(final_sample)}")
    print(f"Grouped sample: {len(df_groups)}")

    print("\nDistribution of father_origin_raw:")
    print(final_sample["father_origin_raw"].value_counts(dropna=False).sort_index())

    print("\nDistribution of mother_origin_raw:")
    print(final_sample["mother_origin_raw"].value_counts(dropna=False).sort_index())

    print("\nCross-tab mother vs father raw origin:")
    print(
        pd.crosstab(
            final_sample["mother_origin_raw"],
            final_sample["father_origin_raw"],
            dropna=False,
        )
    )

    print("\nDistribution of origin_group:")
    print(df_groups["origin_group"].value_counts(dropna=False))

    print("\nDistribution of parent_dominance:")
    print(final_sample["parent_dominance"].value_counts(dropna=False))

    print("\nEast / West:")
    print(final_sample["east_west"].value_counts(dropna=False))

    print("\nChild gender vs gymnasium:")
    print(
        pd.crosstab(
            final_sample["child_female"],
            final_sample["gymnasium_Y"],
            normalize="index",
        )
    )

    preview_columns = [
        "gymnasium_Y", "child_female", "tpalter_1", "city", "land",
        "east", "east_west", "mother_edu", "father_edu", "parent_edu_diff",
        "parent_dominance", "mother_age", "father_age", "mother_origin_raw",
        "father_origin_raw", "origin_code", "origin_group",
    ]

    print("\nPreview of key variables:")
    print(final_sample[preview_columns].head())

    # -------------------------------------------------------------------------
    # 10. EDUCATION CORRELATION AND DOMINANCE
    # -------------------------------------------------------------------------
    analysis_df = df_groups.copy()

    analysis_df["mother_edu_label"] = analysis_df["mother_edu"].map(EDU_LABELS)
    analysis_df["father_edu_label"] = analysis_df["father_edu"].map(EDU_LABELS)

    overall_corr = analysis_df[["mother_edu", "father_edu"]].corr().iloc[0, 1]

    print("\n====================================================")
    print("PARENTAL EDUCATION CORRELATION")
    print("====================================================")
    print(f"Overall Pearson correlation: {overall_corr:.3f}")

    corr_by_origin = (
        analysis_df
        .groupby("origin_group")[["mother_edu", "father_edu"]]
        .corr()
        .iloc[0::2, -1]
        .reset_index()
        .rename(columns={"father_edu": "mother_father_corr"})
    )

    print("\nCorrelation by origin group:")
    print(corr_by_origin)

    dominance_table = (
        pd.crosstab(
            analysis_df["origin_group"],
            analysis_df["parent_dominance"],
            normalize="index",
        ).round(3)
        * 100
    )

    print("\nDominance shares by origin group (%):")
    print(dominance_table)

    # -------------------------------------------------------------------------
    # 11. HEATMAPS
    # -------------------------------------------------------------------------
    sns.set_theme(style="white")

    # Overall distribution
    heat_all = make_education_heatmap(analysis_df)

    plt.figure(figsize=(8, 6))
    sns.heatmap(heat_all, annot=True, fmt=".1f", cmap="Blues")
    plt.title("Mother vs father education: overall distribution (%)")
    plt.xlabel("Father education")
    plt.ylabel("Mother education")
    plt.tight_layout()
    plt.savefig("heatmap_mother_father_education_overall.png", dpi=300)
    plt.show()

    # By origin group
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    axes = axes.flatten()

    for i, origin in enumerate(ORIGIN_ORDER):
        ax = axes[i]
        sub = analysis_df[analysis_df["origin_group"] == origin].copy()

        if len(sub) == 0:
            ax.axis("off")
            continue

        heat = make_education_heatmap(sub)

        sns.heatmap(
            heat, annot=True, fmt=".1f", cmap="Reds", ax=ax, cbar=False
        )

        ax.set_title(f"{origin}\nN={len(sub)}")
        ax.set_xlabel("Father education")
        ax.set_ylabel("Mother education")

    for j in range(len(ORIGIN_ORDER), len(axes)):
        axes[j].axis("off")

    plt.suptitle(
        "Mother vs father education by origin group (%)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("heatmap_mother_father_education_by_origin.png", dpi=300)
    plt.show()

    # Dominance by origin group
    dominance_heat = (
        pd.crosstab(
            analysis_df["origin_group"],
            analysis_df["parent_dominance"],
            normalize="index",
        )
        * 100
    )

    dominance_heat = dominance_heat.reindex(
        index=ORIGIN_ORDER,
        columns=["Mother higher", "Equal education", "Father higher"],
    )

    plt.figure(figsize=(10, 6))
    sns.heatmap(dominance_heat, annot=True, fmt=".1f", cmap="Greens")
    plt.title("Parental education dominance by origin group (%)")
    plt.xlabel("")
    plt.ylabel("Origin group")
    plt.tight_layout()
    plt.savefig("heatmap_parent_dominance_by_origin.png", dpi=300)
    plt.show()

    # -------------------------------------------------------------------------
    # 12. EXPORT: GROUPED SAMPLE ONLY
    # -------------------------------------------------------------------------
    df_groups.to_pickle("prepared_data_grouped_origin_categories.pkl")

    print("\nSaved files:")
    print(" - prepared_data_grouped_origin_categories.pkl")
    print(" - heatmap_mother_father_education_overall.png")
    print(" - heatmap_mother_father_education_by_origin.png")
    print(" - heatmap_parent_dominance_by_origin.png")


if __name__ == "__main__":
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open("preprocessing_output_log.txt", "w", encoding="utf-8") as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)

        try:
            main()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr