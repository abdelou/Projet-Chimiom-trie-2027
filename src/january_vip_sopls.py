"""
January Final Milestone Experiments - Chimiométrie 2027 Challenge
1. SO-PLS (Sequential & Orthogonalized PLS) with SG 2nd derivative
2. VIP (Variable Importance in Projection) wavelength selection (strict train-only)
3. Hybrid Ensemble (Adapted RBF SVM + SO-PLS)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

from preprocessing import ChemometricPreprocessor, extract_modalities
from sopls import SOPLSClassifier

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def compute_vip_scores(pls_model):
    """Compute Variable Importance in Projection (VIP) scores from a fitted PLSRegression."""
    t = pls_model.x_scores_          # (N, A)
    w = pls_model.x_weights_         # (P, A)
    q = pls_model.y_loadings_        # (C, A)
    p, a = w.shape
    ssy = np.sum(t ** 2, axis=0) * np.sum(q ** 2, axis=0)
    total_ssy = np.sum(ssy)
    w_norm = w / np.linalg.norm(w, axis=0, keepdims=True)
    vip = np.sqrt(p * np.sum((w_norm ** 2) * ssy[None, :], axis=1) / total_ssy)
    return vip


def impute_morpho_fold(X_tr, X_va):
    X_tr, X_va = X_tr.copy(), X_va.copy()
    for j in range(X_tr.shape[1]):
        med = np.median(X_tr[X_tr[:, j] > 0, j])
        X_tr[X_tr[:, j] <= 0, j] = med
        X_va[X_va[:, j] <= 0, j] = med
    return X_tr, X_va


def scale_block(tr, va):
    mu, sd = tr.mean(axis=0), tr.std(axis=0)
    sd[sd == 0] = 1.0
    return (tr - mu) / sd, (va - mu) / sd


def main():
    print("=" * 72)
    print("EXPÉRIENCES JANVIER : SO-PLS, SÉLECTION VIP & ENSEMBLE HYBRIDE")
    print("=" * 72)

    df = pd.read_excel(os.path.join(DATA_DIR, "Calibration_set_challenge.xlsx"))
    mod = extract_modalities(df)
    y = mod['y']
    X_morpho = mod['X_morpho'][:, :3]  # drop noisy thickness
    X_color = mod['X_color']

    prep = ChemometricPreprocessor(apply_snv=True, sg_window=11, sg_poly=2, sg_deriv=2)
    X_nir = prep.transform(mod['X_nir'])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ------------------------------------------------------------------
    # 1. Benchmark SO-PLS (SG 2nd derivative)
    # ------------------------------------------------------------------
    print("\n[1/3] Benchmark SO-PLS (SNV + SG 2nde dérivée w=11)...")
    for n1 in [15, 20, 25, 30]:
        accs = []
        for tr, va in skf.split(X_nir, y):
            m_tr, m_va = impute_morpho_fold(X_morpho[tr], X_morpho[va])
            n_tr, n_va = scale_block(X_nir[tr], X_nir[va])
            p_tr, p_va = scale_block(
                np.hstack([m_tr, X_color[tr]]),
                np.hstack([m_va, X_color[va]])
            )
            clf = SOPLSClassifier(n_comp_x1=n1, n_comp_x2=5)
            clf.fit((n_tr, p_tr), y[tr])
            accs.append(accuracy_score(y[va], clf.predict((n_va, p_va))))
        print(f"  -> SO-PLS (LVs_NIR={n1:2d}, LVs_Phys=5) : {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")

    # ------------------------------------------------------------------
    # 2. VIP Wavelength Selection on Adapted SVM RBF (strict train-only)
    # ------------------------------------------------------------------
    print("\n[2/3] Sélection de longueurs d'onde par score VIP (train-only)...")
    classes = np.unique(y)
    Y_oh = (y[:, None] == classes).astype(float)

    for vip_thresh in [0.0, 0.5, 0.7, 0.85, 1.0]:
        accs = []
        n_kept_list = []
        for tr, va in skf.split(X_nir, y):
            m_tr, m_va = impute_morpho_fold(X_morpho[tr], X_morpho[va])
            n_tr, n_va = scale_block(X_nir[tr], X_nir[va])
            c_tr, c_va = scale_block(X_color[tr], X_color[va])
            m_tr, m_va = scale_block(m_tr, m_va)

            if vip_thresh > 0:
                pls_vip = PLSRegression(n_components=20)
                pls_vip.fit(n_tr, Y_oh[tr])
                vip = compute_vip_scores(pls_vip)
                keep = vip >= vip_thresh
                n_tr, n_va = n_tr[:, keep], n_va[:, keep]
                n_kept_list.append(int(keep.sum()))
            else:
                n_kept_list.append(n_tr.shape[1])

            N_tr = len(tr)
            fn = np.linalg.norm(n_tr, 'fro') / np.sqrt(N_tr)
            fc = np.linalg.norm(c_tr, 'fro') / np.sqrt(N_tr)
            fm = np.linalg.norm(m_tr, 'fro') / np.sqrt(N_tr)

            X_tr = np.hstack([np.sqrt(3.0) * n_tr / fn, np.sqrt(1.0) * c_tr / fc, np.sqrt(0.5) * m_tr / fm])
            X_va = np.hstack([np.sqrt(3.0) * n_va / fn, np.sqrt(1.0) * c_va / fc, np.sqrt(0.5) * m_va / fm])

            clf = SVC(C=50.0, gamma=0.05, kernel='rbf', random_state=42)
            clf.fit(X_tr, y[tr])
            accs.append(accuracy_score(y[va], clf.predict(X_va)))

        avg_kept = int(np.mean(n_kept_list))
        print(f"  -> VIP >= {vip_thresh:.2f} (~{avg_kept:3d}/512 bandes) : {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")

    # ------------------------------------------------------------------
    # 3. Hybrid Ensemble (Adapted RBF SVM + Linear SVM + SO-PLS)
    # ------------------------------------------------------------------
    print("\n[3/3] Ensemble Hybride (SVM RBF + SVM Linéaire + SO-PLS)...")
    accs_ens = []
    for tr, va in skf.split(X_nir, y):
        m_tr, m_va = impute_morpho_fold(X_morpho[tr], X_morpho[va])
        n_tr, n_va = scale_block(X_nir[tr], X_nir[va])
        c_tr, c_va = scale_block(X_color[tr], X_color[va])
        m_tr_sc, m_va_sc = scale_block(m_tr, m_va)

        N_tr = len(tr)
        fn = np.linalg.norm(n_tr, 'fro') / np.sqrt(N_tr)
        fc = np.linalg.norm(c_tr, 'fro') / np.sqrt(N_tr)
        fm = np.linalg.norm(m_tr_sc, 'fro') / np.sqrt(N_tr)

        X_tr = np.hstack([np.sqrt(3.0) * n_tr / fn, np.sqrt(1.0) * c_tr / fc, np.sqrt(0.5) * m_tr_sc / fm])
        X_va = np.hstack([np.sqrt(3.0) * n_va / fn, np.sqrt(1.0) * c_va / fc, np.sqrt(0.5) * m_va_sc / fm])

        svm_rbf = SVC(C=50.0, gamma=0.05, kernel='rbf', probability=True, random_state=42)
        svm_lin = SVC(C=1.0, kernel='linear', probability=True, random_state=42)
        sopls = SOPLSClassifier(n_comp_x1=25, n_comp_x2=5)

        svm_rbf.fit(X_tr, y[tr])
        svm_lin.fit(X_tr, y[tr])
        sopls.fit((n_tr, np.hstack([m_tr_sc, c_tr])), y[tr])

        p = (0.60 * svm_rbf.predict_proba(X_va) +
             0.25 * svm_lin.predict_proba(X_va) +
             0.15 * sopls.predict_proba((n_va, np.hstack([m_va_sc, c_va]))))
        preds = svm_rbf.classes_[np.argmax(p, axis=1)]
        accs_ens.append(accuracy_score(y[va], preds))

    print(f"  -> Hybrid Ensemble (0.60 RBF + 0.25 Lin + 0.15 SO-PLS) : {np.mean(accs_ens)*100:.2f}% ± {np.std(accs_ens)*100:.2f}%")


if __name__ == "__main__":
    main()

