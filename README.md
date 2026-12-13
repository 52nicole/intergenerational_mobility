# Heterogenous Maternal and Paternal Effects in Intergenerational Mobility

This repository contains the replication scripts for the master's thesis examining intergenerational educational mobility and academic-track attendance (*Gymnasium*) in Germany across child gender, parental lineage, and migration background using the German Microcensus. The empirical analysis combines descriptive mobility matrices, parametric logistic regressions, and non-parametric Causal Forest Double Machine Learning (DML).

## Repository Structure

All scripts are located in the `Code_final/` directory and are organized sequentially:

├── _01_Preprocessing/        # Data cleaning, sample selection, and variable recoding
├── _02_Descr_Logit/          # Descriptive statistics, mobility tables, and logistic regressions
├── _03_Logit_Output/    # Scripts generating LaTeX tables and figures for the parametric models
├── _04_DML/                  # Non-parametric Causal Forest DML estimation (CATEs and GATEs)
└── _05_DML_Output/           # Scripts generating LaTeX tables and figures for the DML robustness checks

## Data Availability

This study uses pooled Scientific Use Files (SUF) of the German Microcensus (2022–2024). Due to data protection regulations, the microdata cannot be shared in this repository. Researchers can apply for access to the Scientific Use Files through the Research Data Centres of the Federal Statistical Office and the Statistical Offices of the Länder (FDZ): https://www.forschungsdatenzentrum.de