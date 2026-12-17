"""
Script pour régénérer fig6_pca_morpho_color.png avec une lisibilité parfaite :
- Flèches nettes, contrastées et bien visibles
- Étiquettes décalées avec cadre blanc propre (zéro chevauchement de texte)
- Textes en anglais de qualité publication
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
os.makedirs('/tmp/matplotlib_cache', exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import clean_physical_outliers

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
REPORT_FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_FIG_DIR, exist_ok=True)

def generate_clean_pca_biplot():
    print("Chargement des données...")
    df_raw = pd.read_excel(os.path.join(DATA_DIR, "Calibration_set_challenge.xlsx"))
    df = clean_physical_outliers(df_raw, is_train=True)
    
    morpho_cols = ['volume [mm^3]', 'length [mm]', 'width [mm]', 'thickness [mm]']
    color_cols = ['L', 'A', 'B']
    phys_cols = morpho_cols + color_cols
    
    scaler = StandardScaler()
    X_phys_scaled = scaler.fit_transform(df[phys_cols])
    
    pca = PCA(n_components=2)
    scores = pca.fit_transform(X_phys_scaled)
    ev = pca.explained_variance_ratio_ * 100
    
    # Palette de couleurs distinctes par variété
    varieties = sorted(df['Variety'].unique())
    palette = {
        'Altarus': '#1f77b4',
        'Atoll': '#ff7f0e',
        'Avatar': '#2ca02c',
        'Greenway': '#d62728',
        'Kameleon': '#9467bd',
        'Orchestra': '#8c564b',
        'Tiberius': '#e377c2'
    }
    
    plt.figure(figsize=(10, 7.2), dpi=300)
    plt.grid(True, linestyle='--', alpha=0.5, color='#cccccc', zorder=1)
    
    # Nuage de points des échantillons
    for var in varieties:
        mask = df['Variety'] == var
        plt.scatter(
            scores[mask, 0], 
            scores[mask, 1], 
            label=var, 
            alpha=0.45, 
            s=32, 
            color=palette[var],
            edgecolors='none',
            zorder=2
        )
        
    # Calcul des loadings des variables
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    scale_arrow = 2.6
    
    # Configuration des étiquettes et décalages manuels pour un rendu lisible
    feature_config = {
        'volume [mm^3]': {
            'label': 'Volume (mm³)',
            'arrow': loadings[0] * scale_arrow,
            'text_pos': (3.6, -1.25),
            'ha': 'left', 'va': 'top'
        },
        'length [mm]': {
            'label': 'Length (mm)',
            'arrow': loadings[1] * scale_arrow,
            'text_pos': (3.8, -0.45),
            'ha': 'left', 'va': 'center'
        },
        'width [mm]': {
            'label': 'Width (mm)',
            'arrow': loadings[2] * scale_arrow,
            'text_pos': (3.5, 0.40),
            'ha': 'left', 'va': 'bottom'
        },
        'thickness [mm]': {
            'label': 'Thickness (mm)',
            'arrow': loadings[3] * scale_arrow,
            'text_pos': (-0.6, -1.5),
            'ha': 'center', 'va': 'top'
        },
        'L': {
            'label': 'Color L* (Lightness)',
            'arrow': loadings[4] * scale_arrow,
            'text_pos': (2.1, -1.9),
            'ha': 'left', 'va': 'top'
        },
        'A': {
            'label': 'Color a* (Green → Red)',
            'arrow': loadings[5] * scale_arrow,
            'text_pos': (2.4, 2.5),
            'ha': 'left', 'va': 'bottom'
        },
        'B': {
            'label': 'Color b* (Blue → Yellow)',
            'arrow': loadings[6] * scale_arrow,
            'text_pos': (0.8, 3.2),
            'ha': 'center', 'va': 'bottom'
        }
    }
    
    # Tracer chaque vecteur avec une flèche rouge vive et une étiquette encadrée
    for feat, cfg in feature_config.items():
        x_end, y_end = cfg['arrow']
        x_txt, y_txt = cfg['text_pos']
        
        # Flèche rouge vive bien visible au premier plan (zorder=10)
        plt.annotate(
            '',
            xy=(x_end, y_end),
            xytext=(0, 0),
            arrowprops=dict(
                arrowstyle='->',
                color='#C00000',
                lw=2.2,
                mutation_scale=16
            ),
            zorder=10
        )
        
        # Ligne de guidage fine en pointillés si l'étiquette est décalée
        plt.plot([x_end, x_txt], [y_end, y_txt], color='#C00000', linestyle=':', lw=1.0, alpha=0.7, zorder=9)
        
        # Boîte de texte avec fond blanc pour éviter tout chevauchement avec les points
        plt.text(
            x_txt, 
            y_txt, 
            cfg['label'],
            color='#800000',
            fontsize=10,
            fontweight='bold',
            ha=cfg['ha'],
            va=cfg['va'],
            bbox=dict(
                boxstyle='round,pad=0.35',
                facecolor='white',
                edgecolor='#C00000',
                linewidth=1.2,
                alpha=0.95
            ),
            zorder=12
        )
        
    plt.xlabel(f"PC1 ({ev[0]:.1f} % explained variance)", fontsize=11, fontweight='semibold')
    plt.ylabel(f"PC2 ({ev[1]:.1f} % explained variance)", fontsize=11, fontweight='semibold')
    plt.title("PCA Biplot: Physical Characteristics (Morphology + CIELAB Color)", fontsize=13, fontweight='bold', pad=12)
    
    # Légende claire
    plt.legend(
        title="Variety", 
        loc="upper left", 
        fontsize=9, 
        title_fontsize=10, 
        framealpha=0.95,
        edgecolor='#cccccc'
    )
    
    # Ajustement des marges
    plt.xlim(-11, 7.5)
    plt.ylim(-5.5, 11)
    plt.tight_layout()
    
    # Sauvegarde dans les deux dossiers
    for out_dir in [FIG_DIR, REPORT_FIG_DIR]:
        path = os.path.join(out_dir, "fig6_pca_morpho_color.png")
        plt.savefig(path, dpi=300)
        print(f"  -> Figure sauvegardée : {path}")
        
    plt.close()
    print("Génération terminée avec succès !")

if __name__ == '__main__':
    generate_clean_pca_biplot()
