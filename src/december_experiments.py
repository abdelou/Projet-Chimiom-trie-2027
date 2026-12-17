"""
December Milestone Experiments - Chimiométrie 2027
Génère les graphiques d'approfondissement chimiométrique pour le jalon de décembre :
1. fig10_plsda_latent_variables.png : Optimisation du nombre de variables latentes PLS-DA
2. fig11_svm_hyperparameter_heatmap.png : Carte thermique GridSearch (C vs gamma)
3. fig12_preprocessing_comparison.png : Comparatif rigoureux des prétraitements spectraux NIR
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
os.makedirs('/tmp/matplotlib_cache', exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import ChemometricPreprocessor, BlockScaler, clean_physical_outliers, extract_modalities
from models import PLSDA

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
REPORT_FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "report", "figures")

def run_december_experiments():
    print("="*70)
    print("GÉNÉRATION DES EXPÉRIENCES D'APPROFONDISSEMENT (JALON DÉCEMBRE)")
    print("="*70)
    
    # 1. Chargement des données
    df_raw = pd.read_excel(os.path.join(DATA_DIR, "Calibration_set_challenge.xlsx"))
    df = clean_physical_outliers(df_raw, is_train=True)
    mod = extract_modalities(df)
    X_nir = mod['X_nir']
    X_morpho = mod['X_morpho']
    X_color = mod['X_color']
    y = mod['y']
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # -------------------------------------------------------------
    # EXPÉRIENCE 1 : Optimisation des variables latentes PLS-DA
    # -------------------------------------------------------------
    print("\n[1/3] Évaluation du nombre de variables latentes PLS-DA (1 à 25 LVs)...")
    prep_nir = ChemometricPreprocessor(apply_snv=True, sg_window=15, sg_poly=2, sg_deriv=1)
    X_nir_preproc = prep_nir.transform(X_nir)
    
    lv_range = [1, 2, 3, 5, 8, 10, 12, 15, 18, 20, 22, 25]
    lv_scores = []
    lv_stds = []
    
    for n_lv in lv_range:
        fold_accs = []
        for tr_idx, te_idx in skf.split(X_nir_preproc, y):
            model = PLSDA(n_components=n_lv)
            model.fit(X_nir_preproc[tr_idx], y[tr_idx])
            acc = accuracy_score(y[te_idx], model.predict(X_nir_preproc[te_idx]))
            fold_accs.append(acc)
        mean_acc = np.mean(fold_accs) * 100
        std_acc = np.std(fold_accs) * 100
        lv_scores.append(mean_acc)
        lv_stds.append(std_acc)
        print(f"  -> LVs = {n_lv:>2} : {mean_acc:.2f}% ± {std_acc:.2f}%")
        
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(lv_range, lv_scores, 'o-', color='#1f77b4', lw=2.2, markersize=7, label='PLS-DA Accuracy')
    plt.fill_between(
        lv_range, 
        np.array(lv_scores) - np.array(lv_stds), 
        np.array(lv_scores) + np.array(lv_stds), 
        color='#1f77b4', 
        alpha=0.2, 
        label='± 1 Écart-type'
    )
    # Point optimal
    opt_idx = np.argmax(lv_scores)
    plt.plot(lv_range[opt_idx], lv_scores[opt_idx], 'r*', markersize=14, label=f'Optimal ({lv_range[opt_idx]} LVs : {lv_scores[opt_idx]:.2f}%)')
    plt.axvline(lv_range[opt_idx], color='red', linestyle='--', alpha=0.6)
    
    plt.xlabel('Nombre de Variables Latentes (LVs)', fontsize=11, fontweight='semibold')
    plt.ylabel('Précision en Validation Croisée (%)', fontsize=11, fontweight='semibold')
    plt.title('Optimisation Chimiométrique du Nombre de Variables Latentes (PLS-DA)', fontsize=12, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    
    for d in [FIG_DIR, REPORT_FIG_DIR]:
        plt.savefig(os.path.join(d, "fig10_plsda_latent_variables.png"), dpi=300)
    plt.close()
    print("  -> fig10_plsda_latent_variables.png enregistrée !")
    
    # -------------------------------------------------------------
    # EXPÉRIENCE 2 : Comparatif des méthodes de prétraitement NIR
    # -------------------------------------------------------------
    print("\n[2/3] Comparaison des prétraitements chimiométriques spectraux...")
    preproc_configs = {
        'Brut (Sans prétraitement)': ChemometricPreprocessor(apply_snv=False, sg_window=None),
        'SNV seul': ChemometricPreprocessor(apply_snv=True, sg_window=None),
        'Savitzky-Golay 1ère dérivée seule': ChemometricPreprocessor(apply_snv=False, sg_window=15, sg_poly=2, sg_deriv=1),
        'SNV + Savitzky-Golay 1d (Retenu)': ChemometricPreprocessor(apply_snv=True, sg_window=15, sg_poly=2, sg_deriv=1),
        'SNV + Savitzky-Golay 2nde dérivée': ChemometricPreprocessor(apply_snv=True, sg_window=15, sg_poly=2, sg_deriv=2),
    }
    
    preproc_results = []
    for name, prep in preproc_configs.items():
        X_p = prep.transform(X_nir)
        fold_accs = []
        for tr_idx, te_idx in skf.split(X_p, y):
            m = PLSDA(n_components=20)
            m.fit(X_p[tr_idx], y[tr_idx])
            fold_accs.append(accuracy_score(y[te_idx], m.predict(X_p[te_idx])))
        acc_m = np.mean(fold_accs) * 100
        std_m = np.std(fold_accs) * 100
        preproc_results.append({'Méthode': name, 'Accuracy': acc_m, 'Std': std_m})
        print(f"  -> {name:<35} : {acc_m:.2f}% ± {std_m:.2f}%")
        
    df_preproc = pd.DataFrame(preproc_results)
    
    plt.figure(figsize=(9, 5.2), dpi=300)
    colors = ['#7f7f7f', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
    bars = plt.barh(df_preproc['Méthode'], df_preproc['Accuracy'], xerr=df_preproc['Std'], color=colors, alpha=0.85, capsize=5)
    plt.xlim(0, 90)
    plt.xlabel('Précision PLS-DA à 20 LVs (%)', fontsize=11, fontweight='semibold')
    plt.title('Impact Comparatif des Prétraitements Chimiométriques sur les Spectres NIR', fontsize=12, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5, axis='x')
    
    # Ajouter les valeurs sur les barres
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.1f} %", va='center', fontweight='bold', fontsize=9.5)
        
    plt.tight_layout()
    for d in [FIG_DIR, REPORT_FIG_DIR]:
        plt.savefig(os.path.join(d, "fig12_preprocessing_comparison.png"), dpi=300)
    plt.close()
    print("  -> fig12_preprocessing_comparison.png enregistrée !")
    
    # -------------------------------------------------------------
    # EXPÉRIENCE 3 : Heatmap Grid Search SVM (C vs gamma)
    # -------------------------------------------------------------
    print("\n[3/3] Génération de la Heatmap Grid Search SVM (C vs gamma)...")
    blocks = {'nir': X_nir_preproc, 'morpho': X_morpho, 'color': X_color}
    scaler = BlockScaler()
    scaler.fit(blocks)
    X_fused = scaler.transform(blocks)
    
    C_values = [1.0, 5.0, 10.0, 25.0, 50.0]
    gamma_values = [0.005, 0.01, 0.02, 0.05, 0.1]
    
    heatmap_matrix = np.zeros((len(C_values), len(gamma_values)))
    
    for i, c in enumerate(C_values):
        for j, g in enumerate(gamma_values):
            fold_accs = []
            for tr_idx, te_idx in skf.split(X_fused, y):
                svm = SVC(C=c, gamma=g, kernel='rbf', random_state=42)
                svm.fit(X_fused[tr_idx], y[tr_idx])
                fold_accs.append(accuracy_score(y[te_idx], svm.predict(X_fused[te_idx])))
            acc = np.mean(fold_accs) * 100
            heatmap_matrix[i, j] = acc
            print(f"  -> C = {c:>4}, gamma = {g:>5} : {acc:.2f}%")
            
    plt.figure(figsize=(8, 6), dpi=300)
    sns.heatmap(
        heatmap_matrix, 
        annot=True, 
        fmt=".2f", 
        cmap="YlGnBu", 
        xticklabels=gamma_values, 
        yticklabels=C_values,
        cbar_kws={'label': 'Précision en Validation Croisée (%)'}
    )
    plt.xlabel('Paramètre de Largeur de Bande du Noyau RBF (gamma)', fontsize=11, fontweight='semibold')
    plt.ylabel('Paramètre de Régularisation (C)', fontsize=11, fontweight='semibold')
    plt.title('Carte Thermique : Optimisation des Hyperparamètres SVM RBF', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    for d in [FIG_DIR, REPORT_FIG_DIR]:
        plt.savefig(os.path.join(d, "fig11_svm_hyperparameter_heatmap.png"), dpi=300)
    plt.close()
    print("  -> fig11_svm_hyperparameter_heatmap.png enregistrée !")
    
    print("\n" + "="*70)
    print("TOUTES LES EXPÉRIENCES DE DÉCEMBRE SONT PRÊTES ET SAUVEGARDÉES !")
    print("="*70)

if __name__ == '__main__':
    run_december_experiments()

