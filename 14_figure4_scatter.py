"""
14_figure4_scatter.py
Figure 4 (a-c): Scatter plots comparing SectGDP30 vs DOSE reference.

Generates scatter plots for each sector showing:
- X axis: DOSE reference GDP (billion USD)
- Y axis: SectGDP30 estimated GDP (billion USD)
- R^2 and RMSE statistics
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

from config import DOSE_DIR, FIG_DIR, ensure_dir

YEAR = 2010


def plot_scatter(csv_path, target_year, sector, output_dir):
    sector_label = {'ag': 'Agriculture', 'man': 'Industry', 'serv': 'Service'}
    sector_color = {'ag': 'seagreen', 'man': 'firebrick', 'serv': 'darkblue'}

    col_ref = f'{sector}_usd(2015 constant)_DOSE'
    col_est = f'{sector}_usd(2015 constant)_SectGDP30'

    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    df_valid = df[[col_ref, col_est]].dropna()

    # Convert to billion USD
    x = df_valid[col_ref].values / 1e3
    y = df_valid[col_est].values / 1e3

    r2 = r2_score(x, y)
    rmse = np.sqrt(mean_squared_error(x, y))

    min_val = min(np.min(x), np.min(y))
    max_val = max(np.max(x), np.max(y))

    plt.figure(figsize=(7.5, 6.5))
    plt.plot([min_val, max_val], [min_val, max_val], color='k', linestyle=(0, (10, 2)))
    plt.scatter(x, y, alpha=0.6, color=sector_color[sector], edgecolor='none', s=45)

    plt.text(0.05, 0.95, f'$R^2$ = {r2:.3f}\nRMSE = {rmse:.2f}',
             transform=plt.gca().transAxes, ha='left', va='top', fontsize=11,
             bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))

    plt.xlabel('DOSE (billion USD)')
    plt.ylabel('SectGDP30 (billion USD)')
    plt.title(f'{sector_label[sector]} GDP Comparison (Year: {target_year})')
    plt.grid(False)

    fimg = os.path.join(output_dir, f"scatter_{sector}_{target_year}.png")
    plt.savefig(fimg, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fimg}")


if __name__ == '__main__':
    ensure_dir(FIG_DIR)
    csv_path = os.path.join(DOSE_DIR, f"comparison_{YEAR}.csv")

    for sector in ['ag', 'serv', 'man']:
        plot_scatter(csv_path, YEAR, sector, FIG_DIR)
