"""
December Milestone Optimization Script - Chimiométrie 2027 Challenge
Systematic evaluation of:
1. Savitzky-Golay 2nd derivative window sizes
2. Block weighting (alpha_NIR, beta_color, gamma_morpho) & removing noisy 'thickness'
3. Strict zero-leakage Stratified 5-Fold CV & confusion matrix comparison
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
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocessing import ChemometricPreprocessor, extract_modalities

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
REPORT_FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_FIG_DIR, exist_ok=True)


def impute_morpho_fold(X_tr, X_va):
    """Label-free train-only median imputation for physical values <= 0."""
    X_tr = X_tr.copy()
    X_va = X_va.copy()
    for j in range(X_tr.shape[1]):
        valid = X_tr[:, j] > 0
        med = np.median(X_tr[valid, j])
        X_tr[X_tr[:, j] <= 0, j] = med
        X_va[X_va[:, j] <= 0, j] = med
    return X_tr, X_va


def eval_config(X_nir_raw, X_morpho_raw, X_color_raw, y,
                sg_window=15, sg_poly=2, sg_deriv=2,
                weights=(1.0, 1.0, 1.0), drop_thickness=False,
                C=50.0, gamma=0.05):
    """Evaluate a multiblock SVM configuration with strict zero-leakage 5-fold CV."""
    preproc = ChemometricPreprocessor(
        apply_snv=True, sg_window=sg_window, sg_poly=sg_poly, sg_deriv=sg_deriv
    )
    # SNV and SG are strictly row-wise (per spectrum), so no cross-sample leakage
    X_nir = preproc.transform(X_nir_raw)
    X_m_in = X_morpho_raw[:, :3] if drop_thickness else X_morpho_raw

    w_nir, w_col, w_mor = weights
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs = []
    y_preds = np.empty_like(y)

    for tr_idx, va_idx in skf.split(X_nir, y):
        n_tr_raw, n_va_raw = X_nir[tr_idx], X_nir[va_idx]
        c_tr_raw, c_va_raw = X_color_raw[tr_idx], X_color_raw[va_idx]
        m_tr_raw, m_va_raw = impute_morpho_fold(X_m_in[tr_idx], X_m_in[va_idx])

        blocks_tr, blocks_va = [], []
        N_tr = len(tr_idx)

        for raw_tr, raw_va, w in [
            (n_tr_raw, n_va_raw, w_nir),
            (c_tr_raw, c_va_raw, w_col),
            (m_tr_raw, m_va_raw, w_mor),
        ]:
            if w <= 0:
                continue
            mean = raw_tr.mean(axis=0)
            std = raw_tr.std(axis=0)
            std[std == 0] = 1.0
            sc_tr = (raw_tr - mean) / std
            sc_va = (raw_va - mean) / std
            frob = np.linalg.norm(sc_tr, 'fro') / np.sqrt(N_tr)
            blocks_tr.append(np.sqrt(w) * (sc_tr / frob))
            blocks_va.append(np.sqrt(w) * (sc_va / frob))

        X_tr = np.hstack(blocks_tr)
        X_va = np.hstack(blocks_va)

        clf = SVC(C=C, gamma=gamma, kernel='rbf', random_state=42)
        clf.fit(X_tr, y[tr_idx])
        preds = clf.predict(X_va)
        y_preds[va_idx] = preds
        accs.append(accuracy_score(y[va_idx], preds))

    return np.mean(accs) * 100, np.std(accs) * 100, y_preds


def main():
    print("=" * 72)
    print("OPTIMISATION DÉCEMBRE - DÉRIVÉE 2NDE & PONDÉRATION DES BLOCS")
    print("=" * 72)

    df = pd.read_excel(os.path.join(DATA_DIR, "Calibration_set_challenge.xlsx"))
    mod = extract_modalities(df)
    X_nir_raw = mod['X_nir']
    X_morpho_raw = mod['X_morpho']
    X_color_raw = mod['X_color']
    y = mod['y']

    print("\n[1/3] Test de la fenêtre Savitzky-Golay (dérivée 2nde, poly=2)...")
    best_w, best_w_acc = 15, 0.0
    for w in [11, 15, 19, 21, 25]:
        mean_acc, std_acc, _ = eval_config(
            X_nir_raw, X_morpho_raw, X_color_raw, y,
            sg_window=w, sg_poly=2, sg_deriv=2,
            weights=(1.0, 1.0, 1.0), drop_thickness=True
        )
        print(f"  -> window={w:2d} : {mean_acc:.2f}% ± {std_acc:.2f}%")
        if mean_acc > best_w_acc:
            best_w_acc, best_w = mean_acc, w

    print(f"  => Meilleure fenêtre : w={best_w} ({best_w_acc:.2f}%)")

    print("\n[2/3] Test des pondérations (w_NIR, w_Color, w_Morpho) sans 'thickness'...")
    weight_grid = [
        ("Égal (1, 1, 1) + thickness",       (1.0, 1.0, 1.0), False),
        ("Égal (1, 1, 1) sans thickness",    (1.0, 1.0, 1.0), True),
        ("NIR + Couleur (1, 1, 0)",          (1.0, 1.0, 0.0), True),
        ("Focus NIR (2, 1, 0.5)",            (2.0, 1.0, 0.5), True),
        ("Focus NIR (3, 1, 0.5)",            (3.0, 1.0, 0.5), True),
        ("Focus NIR+Col (2, 1, 0)",          (2.0, 1.0, 0.0), True),
        ("Focus NIR+Col (3, 1, 0)",          (3.0, 1.0, 0.0), True),
    ]

    best_cfg = None
    best_acc = 0.0
    best_preds = None

    for label, weights, drop_th in weight_grid:
        mean_acc, std_acc, preds = eval_config(
            X_nir_raw, X_morpho_raw, X_color_raw, y,
            sg_window=best_w, sg_poly=2, sg_deriv=2,
            weights=weights, drop_thickness=drop_th
        )
        print(f"  -> {label:32s} : {mean_acc:.2f}% ± {std_acc:.2f}%")
        if mean_acc > best_acc:
            best_acc = mean_acc
            best_cfg = (label, weights, drop_th, mean_acc, std_acc)
            best_preds = preds

    print("\n[3/3] Rapport détaillé du meilleur modèle :", best_cfg[0])
    classes = sorted(np.unique(y))
    print(classification_report(y, best_preds, target_names=classes, digits=3))

    # Génération de la matrice de confusion fig14
    cm = confusion_matrix(y, best_preds, labels=classes)
    plt.figure(figsize=(8, 6.5), dpi=300)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        linewidths=0.5, linecolor='white'
    )
    plt.title(
        f"Confusion Matrix - Adapted Model (SNV + SG 2nd Deriv., {best_cfg[3]:.2f}%)",
        fontsize=12, fontweight='bold', pad=12
    )
    plt.xlabel("Predicted Variety", fontsize=11)
    plt.ylabel("True Variety", fontsize=11)
    plt.tight_layout()

    for out_dir in [FIG_DIR, REPORT_FIG_DIR]:
        path = os.path.join(out_dir, "fig14_confusion_matrix_sg2.png")
        plt.savefig(path, dpi=300)
        print(f"  -> Figure sauvegardée : {path}")
    plt.close()


if __name__ == "__main__":
    main()

