"""
Script to generate Fig 13: Image Feature Redundancy & Discriminative Power Analysis
Visualizing ANOVA F-scores and collinearity among the 7 physical features.
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
os.makedirs('/tmp/matplotlib_cache', exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import f_classif

import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import clean_physical_outliers

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
REPORT_FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_FIG_DIR, exist_ok=True)

def generate_figure_13():
    print("Loading data...")
    df_raw = pd.read_excel(os.path.join(DATA_DIR, "Calibration_set_challenge.xlsx"))
    df = clean_physical_outliers(df_raw, is_train=True)
    
    phys_cols = ['volume [mm^3]', 'length [mm]', 'width [mm]', 'thickness [mm]', 'L', 'A', 'B']
    labels = ['Volume', 'Length', 'Width', 'Thickness\n(Noise)', 'Lightness (L*)', 'Color a*\n(Green-Red)', 'Color b*\n(Blue-Yellow)']
    
    # 1. ANOVA F-values
    y = df['Variety'].factorize()[0]
    f_vals, _ = f_classif(df[phys_cols], y)
    
    # 2. Correlation
    corr = df[phys_cols].corr()
    corr_labels = ['Volume', 'Length', 'Width', 'Thickness', 'L*', 'a*', 'b*']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    
    # Panel A: ANOVA F-scores
    colors = ['#1f77b4', '#1f77b4', '#1f77b4', '#d62728', '#2ca02c', '#2ca02c', '#2ca02c']
    bars = axes[0].barh(range(len(phys_cols)), f_vals, color=colors, edgecolor='black', alpha=0.85, height=0.6)
    axes[0].set_yticks(range(len(phys_cols)))
    axes[0].set_yticklabels(labels, fontsize=10, fontweight='bold')
    axes[0].invert_yaxis()
    axes[0].set_xlabel("ANOVA Discriminative Power ($F$-score)", fontsize=11, fontweight='bold')
    axes[0].set_title("(a) Univariate Varietal Discriminative Power", fontsize=12, fontweight='bold', pad=10)
    axes[0].grid(axis='x', linestyle='--', alpha=0.5)
    
    for bar, val in zip(bars, f_vals):
        axes[0].text(val + 15, bar.get_y() + bar.get_height()/2, f"F = {val:.1f}", 
                     va='center', ha='left', fontsize=9, fontweight='bold', color='#333333')
    axes[0].set_xlim(0, 880)
    
    # Panel B: Correlation Heatmap
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, ax=axes[1], annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.3, vmax=1.0,
                xticklabels=corr_labels, yticklabels=corr_labels, cbar_kws={'label': 'Pearson Correlation $r$'},
                linewidths=1.0, linecolor='white')
    axes[1].set_title("(b) Collinearity Matrix ($r=0.97$ between Volume and Width)", fontsize=12, fontweight='bold', pad=10)
    axes[1].tick_params(axis='both', labelsize=10)
    
    plt.tight_layout()
    
    for out_dir in [FIG_DIR, REPORT_FIG_DIR]:
        path = os.path.join(out_dir, "fig13_image_feature_importance.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved: {path}")
    plt.close()

if __name__ == '__main__':
    generate_figure_13()

