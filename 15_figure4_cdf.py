"""
15_figure4_cdf.py
Figure 4 (d): CDF of absolute error rates for SectGDP30 vs PB-method.

Plots the cumulative distribution function of |error ratio| for each sector
and method, comparing SectGDP30 (LUB) against PB-method (GDP-POP).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import DOSE_DIR, FIG_DIR, ensure_dir

YEAR = 2010


def plot_error_cdf(csv_path, output_path):
    plt.rcParams['font.size'] = 12
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()

    lines = [
        ('ag_ratio_SectGDP30_vs_DOSE',   'AgricultureGDP_SectGDP30 vs DOSE', 'seagreen', '-'),
        ('ag_ratio_GDP-POP_vs_DOSE',     'AgricultureGDP_PB-method vs DOSE', 'mediumseagreen', '--'),
        ('serv_ratio_SectGDP30_vs_DOSE', 'ServiceGDP_SectGDP30 vs DOSE',     'royalblue', '-'),
        ('serv_ratio_GDP-POP_vs_DOSE',   'ServiceGDP_PB-method vs DOSE',     'steelblue', '--'),
        ('man_ratio_SectGDP30_vs_DOSE',  'IndustryGDP_SectGDP30 vs DOSE',    'firebrick', '-'),
        ('man_ratio_GDP-POP_vs_DOSE',    'IndustryGDP_PB-method vs DOSE',    'indianred', '--'),
        ('total_ratio_SectGDP30_vs_DOSE','TotalGDP_SectGDP30 vs DOSE',       'black', '-'),
        ('total_ratio_GDP-POP_vs_DOSE',  'TotalGDP_PB-method vs DOSE',       'gray', '--'),
    ]

    plt.figure(figsize=(8, 6))

    for col, label, color, ls in lines:
        if col not in df.columns:
            continue
        abs_vals = np.sort(np.abs(df[col].dropna()))
        cdf_x = np.linspace(0, 1, len(abs_vals), endpoint=False)
        plt.plot(cdf_x, abs_vals, label=label, color=color, linestyle=ls, linewidth=1.0)

    plt.xlabel('Cumulative Share of Samples', fontsize=14)
    plt.ylabel('Absolute Error Rate', fontsize=14)
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == '__main__':
    ensure_dir(FIG_DIR)
    csv_path = os.path.join(DOSE_DIR, f"comparison_{YEAR}.csv")
    output_path = os.path.join(FIG_DIR, f"cdf_{YEAR}.png")
    plot_error_cdf(csv_path, output_path)
