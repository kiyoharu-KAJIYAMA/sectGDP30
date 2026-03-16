"""
10_compare_with_dose.py
Compare SectGDP30 (LUB-method) and PB-method GDP estimates against DOSE reference.

For each administrative unit (GADM Level 1):
1. Load municipality-aggregated GDP from SectGDP30 and PB-method
2. Load reference GDP from DOSE dataset (per-capita * population)
3. Compute absolute and relative errors
4. Compute delta-E (improvement of LUB over PB)

Output: comparison CSV with all sectors and metrics.

Reference: Shoji et al. (2025), Section 2.2, Eq. (5)
"""
import os
import numpy as np
import pandas as pd
from config import (
    DOSE_CSV_PATH, MUNICIPALITY_DIR, DOSE_DIR, YEARS, ensure_dir
)


def compare_with_dose(dose_path, output_path, agri_lub_csv, serv_lub_csv,
                      indu_lub_csv, agri_pop_csv, serv_pop_csv, indu_pop_csv,
                      target_year):
    """Compare all sectors against DOSE reference data."""
    dose_df = pd.read_csv(dose_path)
    dose_year = dose_df[dose_df['year'] == target_year][
        ['GID_1', 'pop', 'ag_grp_pc_usd_2015', 'man_grp_pc_usd_2015', 'serv_grp_pc_usd_2015']
    ].copy()

    gdp_categories = [
        {"dose_col": "ag_grp_pc_usd_2015", "prefix": "ag",
         "lub_csv": agri_lub_csv, "pop_csv": agri_pop_csv},
        {"dose_col": "man_grp_pc_usd_2015", "prefix": "man",
         "lub_csv": indu_lub_csv, "pop_csv": indu_pop_csv},
        {"dose_col": "serv_grp_pc_usd_2015", "prefix": "serv",
         "lub_csv": serv_lub_csv, "pop_csv": serv_pop_csv},
    ]

    merged_final = None

    for cat in gdp_categories:
        prefix = cat['prefix']
        dose_col = cat['dose_col']

        try:
            lub_df = pd.read_csv(cat['lub_csv'])
            pop_df = pd.read_csv(cat['pop_csv'])
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}")
            continue

        # DOSE reference: per-capita * population -> total (million USD)
        base = dose_year[['GID_1', dose_col, 'pop']].copy()

        # Merge LUB
        m_lub = pd.merge(base, lub_df[['GID_1', 'gdp']], on='GID_1', how='inner')
        m_lub[f'{prefix}_usd(2015 constant)_DOSE'] = (m_lub[dose_col] * m_lub['pop']) / 1e6
        m_lub[f'{prefix}_usd(2015 constant)_SectGDP30'] = m_lub['gdp']

        # Merge PB
        m_pop = pd.merge(base, pop_df[['GID_1', 'gdp']], on='GID_1', how='inner')
        m_pop[f'{prefix}_usd(2015 constant)_GDP-POP'] = m_pop['gdp']

        # Errors for LUB
        dose_val = f'{prefix}_usd(2015 constant)_DOSE'
        lub_val = f'{prefix}_usd(2015 constant)_SectGDP30'
        pop_val = f'{prefix}_usd(2015 constant)_GDP-POP'

        m_lub[f'{prefix}_diff_SectGDP30_vs_DOSE'] = m_lub[lub_val] - m_lub[dose_val]
        m_lub[f'{prefix}_ratio_SectGDP30_vs_DOSE'] = (
            m_lub[f'{prefix}_diff_SectGDP30_vs_DOSE'] / m_lub[dose_val]
        )

        m_pop[f'{prefix}_diff_GDP-POP_vs_DOSE'] = m_pop[pop_val] - m_pop[f'{prefix}_usd(2015 constant)_DOSE']
        m_pop[f'{prefix}_ratio_GDP-POP_vs_DOSE'] = (
            m_pop[f'{prefix}_diff_GDP-POP_vs_DOSE'] / m_pop[f'{prefix}_usd(2015 constant)_DOSE']
        )

        # Select columns
        lub_cols = ['GID_1', dose_val, lub_val,
                    f'{prefix}_diff_SectGDP30_vs_DOSE', f'{prefix}_ratio_SectGDP30_vs_DOSE']
        pop_cols = ['GID_1', pop_val,
                    f'{prefix}_diff_GDP-POP_vs_DOSE', f'{prefix}_ratio_GDP-POP_vs_DOSE']

        # Need to compute DOSE val for pop_df too
        m_pop[dose_val] = (m_pop[dose_col] * m_pop['pop']) / 1e6

        current = pd.merge(
            m_lub[lub_cols], m_pop[pop_cols], on='GID_1', how='outer'
        )

        if merged_final is None:
            merged_final = current
        else:
            merged_final = pd.merge(merged_final, current, on='GID_1', how='outer')

    if merged_final is None:
        print("  [ERROR] No data processed.")
        return

    # Total GDP columns
    for method in ['DOSE', 'SectGDP30', 'GDP-POP']:
        cols = [c for c in merged_final.columns if c.endswith(f'_usd(2015 constant)_{method}')]
        merged_final[f'total_usd(2015 constant)_{method}'] = (
            sum(merged_final[c].fillna(0) for c in cols)
        )

    # Total errors
    for method in ['SectGDP30', 'GDP-POP']:
        merged_final[f'total_diff_{method}_vs_DOSE'] = (
            merged_final[f'total_usd(2015 constant)_{method}'] -
            merged_final['total_usd(2015 constant)_DOSE']
        )
        merged_final[f'total_ratio_{method}_vs_DOSE'] = (
            merged_final[f'total_diff_{method}_vs_DOSE'] /
            merged_final['total_usd(2015 constant)_DOSE']
        )

    # Filter out zero-DOSE rows
    merged_final = merged_final[merged_final['ag_usd(2015 constant)_DOSE'].fillna(0) != 0]

    merged_final.to_csv(output_path, index=False)
    print(f"  Saved: {output_path} ({len(merged_final)} units)")


if __name__ == '__main__':
    ensure_dir(DOSE_DIR)

    for year in YEARS:
        print(f"\n=== Year: {year} ===")

        def muni_csv(sector, method):
            return os.path.join(MUNICIPALITY_DIR, f"gdp_by_municipality_{sector}GDP_{year}_{method}.csv")

        output_path = os.path.join(DOSE_DIR, f"comparison_{year}.csv")

        compare_with_dose(
            dose_path=DOSE_CSV_PATH,
            output_path=output_path,
            agri_lub_csv=muni_csv("agri", "SectGDP30"),
            serv_lub_csv=muni_csv("serv", "SectGDP30"),
            indu_lub_csv=muni_csv("indu", "SectGDP30"),
            agri_pop_csv=muni_csv("agri", "GDP-POP"),
            serv_pop_csv=muni_csv("serv", "GDP-POP"),
            indu_pop_csv=muni_csv("indu", "GDP-POP"),
            target_year=year
        )
