"""
Regenerate Figures 1, 2 (PCA Biplot), and 3 (Batch Distribution) with:
- Large, crisp publication-grade typography (readable when printed on paper)
- English labels throughout (consistent with the IEEE English paper)
- Grayscale / Black-and-White print compatibility (distinct markers & linestyles)
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
os.makedirs('/tmp/matplotlib_cache', exist_ok=True)

import sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from preprocessing import clean_physical_outliers, extract_modalities

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
REPORT_FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_FIG_DIR, exist_ok=True)

PALETTE = {
    'Altarus':   '#1f77b4',
    'Atoll':     '#ff7f0e',
    'Avatar':    '#2ca02c',
    'Greenway':  '#d62728',
    'Kameleon':  '#9467bd',
    'Orchestra': '#8c564b',
    'Tiberius':  '#e377c2',
}

MARKERS = {
    'Altarus':   'o',
    'Atoll':     's',
    'Avatar':    '^',
    'Greenway':  'D',
    'Kameleon':  'v',
    'Orchestra': 'P',
    'Tiberius':  '*',
}

LINESTYLES = {
    'Altarus':   '-',
    'Atoll':     '--',
    'Avatar':    '-.',
    'Greenway':  ':',
    'Kameleon':  (0, (5, 1)),
    'Orchestra': (0, (3, 1, 1, 1)),
    'Tiberius':  (0, (1, 1)),
}


def save_both(filename):
    for d in [FIG_DIR, REPORT_FIG_DIR]:
        p = os.path.join(d, filename)
        plt.savefig(p, dpi=300, bbox_inches='tight')
        print(f"  -> Saved: {p}")


def make_fig1_nir(mod):
    X_nir = mod['X_nir']
    wl = mod['wavelengths']
    y = mod['y']
    varieties = sorted(np.unique(y))

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)

    # (a) 250 raw individual spectra
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_nir), size=250, replace=False)
    for i in idx:
        axes[0].plot(wl, X_nir[i], color=PALETTE[y[i]], alpha=0.22, lw=0.7)
    axes[0].set_title("(a) Raw Individual NIR Spectra (250 seeds)", fontsize=14, fontweight='bold', pad=10)
    axes[0].set_xlabel("Wavelength (nm)", fontsize=13, fontweight='bold')
    axes[0].set_ylabel("Absorbance", fontsize=13, fontweight='bold')
    axes[0].tick_params(labelsize=12)
    axes[0].grid(True, linestyle='--', alpha=0.45)

    # (b) Mean spectra per variety with distinct linestyles for B&W print
    for var in varieties:
        mask = y == var
        mean_spec = X_nir[mask].mean(axis=0)
        std_spec = X_nir[mask].std(axis=0)
        axes[1].plot(wl, mean_spec, label=var, color=PALETTE[var],
                     linestyle=LINESTYLES[var], lw=2.3)
        axes[1].fill_between(wl, mean_spec - std_spec, mean_spec + std_spec,
                             color=PALETTE[var], alpha=0.07)

    # Highlight key absorption bands
    for band_x, band_txt in [(1200, "1200 nm\n(C-H)"), (1450, "1450 nm\n(O-H / N-H)"), (1650, "1650 nm\n(C-H)")]:
        axes[1].axvline(band_x, color='#444444', linestyle=':', lw=1.2, alpha=0.8)
        axes[1].text(band_x, axes[1].get_ylim()[1] * 0.96, band_txt,
                     ha='center', va='top', fontsize=10, fontweight='bold',
                     color='#222222', bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5))

    axes[1].set_title("(b) Mean Absorbance Spectra by Variety (±1 SD)", fontsize=14, fontweight='bold', pad=10)
    axes[1].set_xlabel("Wavelength (nm)", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Absorbance", fontsize=13, fontweight='bold')
    axes[1].tick_params(labelsize=12)
    axes[1].grid(True, linestyle='--', alpha=0.45)
    axes[1].legend(title="Variety", fontsize=11, title_fontsize=12, loc='upper left', framealpha=0.95)

    plt.tight_layout(w_pad=2.5)
    save_both("fig1_nir_raw_spectra.png")
    plt.close()


def make_fig2_pca(df):
    morpho_cols = ['volume [mm^3]', 'length [mm]', 'width [mm]', 'thickness [mm]']
    color_cols = ['L', 'A', 'B']
    phys_cols = morpho_cols + color_cols

    X_sc = StandardScaler().fit_transform(df[phys_cols])
    pca = PCA(n_components=2)
    scores = pca.fit_transform(X_sc)
    ev = pca.explained_variance_ratio_ * 100
    varieties = sorted(df['Variety'].unique())

    plt.figure(figsize=(13.0, 6.8), dpi=300)
    plt.grid(True, linestyle='--', alpha=0.45, color='#bbbbbb', zorder=1)

    for var in varieties:
        mask = df['Variety'] == var
        plt.scatter(
            scores[mask, 0], scores[mask, 1],
            label=var, color=PALETTE[var], marker=MARKERS[var],
            alpha=0.52, s=42, edgecolors='white', linewidths=0.3, zorder=2
        )

    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    scale_arrow = 2.7

    feature_config = {
        'volume [mm^3]':  {'label': 'Volume (mm³)',            'arrow': loadings[0]*scale_arrow, 'text_pos': (3.7, -1.25), 'ha': 'left',   'va': 'top'},
        'length [mm]':    {'label': 'Length (mm)',             'arrow': loadings[1]*scale_arrow, 'text_pos': (3.9, -0.35), 'ha': 'left',   'va': 'center'},
        'width [mm]':     {'label': 'Width (mm)',              'arrow': loadings[2]*scale_arrow, 'text_pos': (3.6,  0.55), 'ha': 'left',   'va': 'bottom'},
        'thickness [mm]': {'label': 'Thickness (mm)',          'arrow': loadings[3]*scale_arrow, 'text_pos': (-0.9, -1.9), 'ha': 'center', 'va': 'top'},
        'L':              {'label': 'Color L* (Lightness)',    'arrow': loadings[4]*scale_arrow, 'text_pos': (2.1, -2.25), 'ha': 'left',   'va': 'top'},
        'A':              {'label': 'Color a* (Green → Red)',  'arrow': loadings[5]*scale_arrow, 'text_pos': (2.4,  2.65), 'ha': 'left',   'va': 'bottom'},
        'B':              {'label': 'Color b* (Blue → Yellow)','arrow': loadings[6]*scale_arrow, 'text_pos': (0.5,  3.65), 'ha': 'center', 'va': 'bottom'},
    }

    for _, cfg in feature_config.items():
        x_end, y_end = cfg['arrow']
        x_txt, y_txt = cfg['text_pos']
        plt.annotate(
            '', xy=(x_end, y_end), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', color='#B00000', lw=2.8, mutation_scale=18),
            zorder=10
        )
        plt.plot([x_end, x_txt], [y_end, y_txt], color='#B00000', linestyle=':', lw=1.3, alpha=0.8, zorder=9)
        plt.text(
            x_txt, y_txt, cfg['label'],
            color='#700000', fontsize=12, fontweight='bold',
            ha=cfg['ha'], va=cfg['va'],
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#B00000', linewidth=1.4, alpha=0.96),
            zorder=12
        )

    plt.xlabel(f"PC1 ({ev[0]:.1f}% explained variance)", fontsize=14, fontweight='bold')
    plt.ylabel(f"PC2 ({ev[1]:.1f}% explained variance)", fontsize=14, fontweight='bold')
    plt.title("PCA Biplot of Physical Features (Morphology + CIELAB Color)", fontsize=15, fontweight='bold', pad=12)
    plt.tick_params(labelsize=12)
    plt.legend(title="Variety", loc="upper left", fontsize=11.5, title_fontsize=12.5,
               markerscale=1.45, framealpha=0.96, edgecolor='#999999')
    plt.xlim(-10.5, 8.2)
    plt.ylim(-5.2, 10.8)
    plt.tight_layout()

    save_both("fig6_pca_morpho_color.png")
    save_both("fig6.png")
    plt.close()


def make_fig3_batches(df):
    ct = pd.crosstab(df['Variety'], df['Batch'])
    plt.figure(figsize=(13.5, 5.4), dpi=300)
    ax = sns.heatmap(
        ct, annot=True, fmt="d", cmap="YlGnBu",
        linewidths=0.8, linecolor='white',
        annot_kws={'size': 12, 'weight': 'bold'},
        cbar_kws={'label': 'Number of Seeds'}
    )
    ax.figure.axes[-1].yaxis.label.set_size(13)
    ax.figure.axes[-1].yaxis.label.set_weight('bold')
    ax.figure.axes[-1].tick_params(labelsize=11.5)

    plt.title("Distribution of Calibration Seeds Across the 12 Experimental Batches", fontsize=15, fontweight='bold', pad=12)
    plt.xlabel("Experimental Batch ID", fontsize=13, fontweight='bold', labelpad=8)
    plt.ylabel("Pea Variety", fontsize=13, fontweight='bold')
    plt.xticks(rotation=35, ha='right', fontsize=11.5)
    plt.yticks(rotation=0, fontsize=12)
    plt.tight_layout()

    save_both("fig4_batch_distribution.png")
    save_both("batch_distribution.png")
    plt.close()


def main():
    print("Loading calibration dataset...")
    df_raw = pd.read_excel(os.path.join(DATA_DIR, "Calibration_set_challenge.xlsx"))
    df = clean_physical_outliers(df_raw, is_train=True)
    mod = extract_modalities(df)

    print("\n[1/3] Regenerating Fig 1 (NIR Spectra)...")
    make_fig1_nir(mod)

    print("\n[2/3] Regenerating Fig 2 (PCA Biplot)...")
    make_fig2_pca(df)

    print("\n[3/3] Regenerating Fig 3 (Batch Distribution)...")
    make_fig3_batches(df)

    print("\nAll print-friendly figures regenerated successfully!")


if __name__ == '__main__':
    main()

