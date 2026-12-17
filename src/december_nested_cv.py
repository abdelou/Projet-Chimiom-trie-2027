# Validation croisee imbriquee (Nested CV : 5 plis externes x 3 plis internes)
# Permet de verifier que le choix des hyperparametres (w, poids, C, gamma)
# ne fait pas de sur-apprentissage sur le jeu de calibration.

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score


def pretraiter_nir(X_nir, fenetre):
    # SNV ligne par ligne + Savitzky-Golay derivee 2nde
    moy = np.mean(X_nir, axis=1, keepdims=True)
    std = np.std(X_nir, axis=1, keepdims=True)
    std[std == 0] = 1.0
    X_snv = (X_nir - moy) / std
    return savgol_filter(X_snv, window_length=fenetre, polyorder=2, deriv=2, axis=1)


def corriger_negatifs(X_tr, X_va):
    # Remplace les valeurs <= 0 par la mediane du pli d'entrainement
    tr, va = X_tr.copy(), X_va.copy()
    for j in range(tr.shape[1]):
        med = np.median(tr[tr[:, j] > 0, j])
        tr[tr[:, j] <= 0, j] = med
        va[va[:, j] <= 0, j] = med
    return tr, va


def fusionner_blocs(n_tr, n_va, c_tr, c_va, m_tr, m_va, poids):
    # Standardisation + Frobenius block scaling sur le train uniquement
    w_n, w_c, w_m = poids
    N = n_tr.shape[0]
    blocs_tr, blocs_va = [], []

    for r_tr, r_va, w in [(n_tr, n_va, w_n), (c_tr, c_va, w_c), (m_tr, m_va, w_m)]:
        if w <= 0:
            continue
        moy = np.mean(r_tr, axis=0)
        std = np.std(r_tr, axis=0)
        std[std == 0] = 1.0
        s_tr = (r_tr - moy) / std
        s_va = (r_va - moy) / std
        frob = np.linalg.norm(s_tr, 'fro') / np.sqrt(N)
        blocs_tr.append(np.sqrt(w) * (s_tr / frob))
        blocs_va.append(np.sqrt(w) * (s_va / frob))

    return np.hstack(blocs_tr), np.hstack(blocs_va)


if __name__ == "__main__":
    print("Lancement de la Nested CV (5 plis externes x 3 plis internes)...")
    df = pd.read_excel("data/Calibration_set_challenge.xlsx")

    # On garde volume, length, width (sans thickness) + couleur L, A, B + 512 bandes NIR
    cols_morpho = ['volume [mm^3]', 'length [mm]', 'width [mm]']
    cols_col = ['L', 'A', 'B']
    cols_meta = ['ID', 'Batch', 'Variety', 'ImageName', 'thickness [mm]']
    cols_nir = [c for c in df.columns if c not in cols_morpho + cols_col + cols_meta]

    y = df['Variety'].astype(str).values
    X_nir_brut = df[cols_nir].values.astype(float)
    X_morpho = df[cols_morpho].values.astype(float)
    X_col = df[cols_col].values.astype(float)

    # Precalcul des spectres SNV + SG derivee 2nde (traitement graine par graine -> zero fuite)
    fenetres = [11, 15]
    nir_par_w = {w: pretraiter_nir(X_nir_brut, w) for w in fenetres}

    # Grille d'hyperparametres testee dans la boucle interne
    grille_poids = [(1.0, 1.0, 0.0), (2.0, 1.0, 0.5), (3.0, 1.0, 0.5)]
    grille_C = [25.0, 50.0, 100.0]
    grille_gamma = [0.02, 0.05]

    cv_externe = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_externes = []
    f1_externes = []

    for pli, (idx_tr, idx_te) in enumerate(cv_externe.split(X_nir_brut, y), 1):
        cv_interne = StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + pli)
        meilleur_score = -1.0
        meilleurs_params = None

        # Boucle interne : recherche des meilleurs hyperparametres sur le train externe
        for w in fenetres:
            for poids in grille_poids:
                for C in grille_C:
                    for gamma in grille_gamma:
                        scores_in = []
                        for i_tr, i_va in cv_interne.split(nir_par_w[w][idx_tr], y[idx_tr]):
                            m_itr, m_iva = corriger_negatifs(X_morpho[idx_tr][i_tr], X_morpho[idx_tr][i_va])
                            X_itr, X_iva = fusionner_blocs(
                                nir_par_w[w][idx_tr][i_tr], nir_par_w[w][idx_tr][i_va],
                                X_col[idx_tr][i_tr], X_col[idx_tr][i_va],
                                m_itr, m_iva, poids
                            )
                            clf = SVC(kernel='rbf', C=C, gamma=gamma, random_state=42)
                            clf.fit(X_itr, y[idx_tr][i_tr])
                            scores_in.append(accuracy_score(y[idx_tr][i_va], clf.predict(X_iva)))

                        moy_in = np.mean(scores_in)
                        if moy_in > meilleur_score:
                            meilleur_score = moy_in
                            meilleurs_params = (w, poids, C, gamma)

        # Evaluation finale du meilleur modele sur le pli externe (jamais vu)
        bw, bpoids, bC, bgamma = meilleurs_params
        m_tr, m_te = corriger_negatifs(X_morpho[idx_tr], X_morpho[idx_te])
        X_tr, X_te = fusionner_blocs(
            nir_par_w[bw][idx_tr], nir_par_w[bw][idx_te],
            X_col[idx_tr], X_col[idx_te],
            m_tr, m_te, bpoids
        )
        clf = SVC(kernel='rbf', C=bC, gamma=bgamma, random_state=42)
        clf.fit(X_tr, y[idx_tr])
        preds = clf.predict(X_te)

        acc = accuracy_score(y[idx_te], preds)
        f1 = f1_score(y[idx_te], preds, average='macro')
        scores_externes.append(acc)
        f1_externes.append(f1)
        print(f"  Pli externe {pli} | Meilleurs params={meilleurs_params} -> Acc = {acc*100:.2f} %, F1 = {f1:.3f}")

    print(f"\nAccuracy Nested CV (5x3) : {np.mean(scores_externes)*100:.2f} % (+/- {np.std(scores_externes)*100:.2f} %)")
    print(f"Macro-F1 Nested CV (5x3) : {np.mean(f1_externes):.3f} (+/- {np.std(f1_externes):.3f})")
