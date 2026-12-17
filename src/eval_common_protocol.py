# Protocole commun d'evaluation demande par les professeurs
# 20 repetitions d'une validation croisee stratifiee 5-fold (100 splits train/test)
# Tous les pretraitements (normalisation, mediane) sont faits sur le train uniquement.

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.svm import SVC
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score


def pretraiter_nir(X_nir, utiliser_snv=True, fenetre=15, derivee=1):
    # SNV : centrage-reduction ligne par ligne (chaque graine separement)
    X = X_nir.copy()
    if utiliser_snv:
        moy = np.mean(X, axis=1, keepdims=True)
        std = np.std(X, axis=1, keepdims=True)
        std[std == 0] = 1.0
        X = (X - moy) / std

    # Filtre de Savitzky-Golay (si demande)
    if derivee is not None:
        X = savgol_filter(X, window_length=fenetre, polyorder=2, deriv=derivee, axis=1)
    return X


def corriger_negatifs(X_tr, X_va):
    # Remplace les valeurs <= 0 par la mediane du train
    tr, va = X_tr.copy(), X_va.copy()
    for j in range(tr.shape[1]):
        med = np.median(tr[tr[:, j] > 0, j])
        tr[tr[:, j] <= 0, j] = med
        va[va[:, j] <= 0, j] = med
    return tr, va


def normaliser_bloc(X_tr, X_va, poids=1.0):
    # Standardisation + Frobenius block scaling sur le train uniquement
    moy = np.mean(X_tr, axis=0)
    std = np.std(X_tr, axis=0)
    std[std == 0] = 1.0
    tr = (X_tr - moy) / std
    va = (X_va - moy) / std
    frob = np.linalg.norm(tr, 'fro') / np.sqrt(tr.shape[0])
    return tr * (np.sqrt(poids) / frob), va * (np.sqrt(poids) / frob)


def evaluer_20x5_svm(X_nir, X_morpho, X_col, y, poids=(3.0, 1.0, 0.5), C=50.0, gamma=0.05):
    # Boucle sur les 20 repetitions avec 20 graines aleatoires differentes
    moyennes_repetitions = []
    w_n, w_c, w_m = poids

    for rep in range(20):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + rep)
        scores_plis = []

        for idx_tr, idx_va in skf.split(X_nir, y):
            m_tr, m_va = corriger_negatifs(X_morpho[idx_tr], X_morpho[idx_va])

            blocs_tr, blocs_va = [], []
            if w_n > 0:
                a, b = normaliser_bloc(X_nir[idx_tr], X_nir[idx_va], w_n)
                blocs_tr.append(a); blocs_va.append(b)
            if w_c > 0:
                a, b = normaliser_bloc(X_col[idx_tr], X_col[idx_va], w_c)
                blocs_tr.append(a); blocs_va.append(b)
            if w_m > 0:
                a, b = normaliser_bloc(m_tr, m_va, w_m)
                blocs_tr.append(a); blocs_va.append(b)

            clf = SVC(kernel='rbf', C=C, gamma=gamma, random_state=42)
            clf.fit(np.hstack(blocs_tr), y[idx_tr])
            scores_plis.append(accuracy_score(y[idx_va], clf.predict(np.hstack(blocs_va))))

        # On fait la moyenne des 5 plis pour cette repetition
        moyennes_repetitions.append(np.mean(scores_plis))

    # On retourne la moyenne et l'ecart-type sur les 20 repetitions
    return np.mean(moyennes_repetitions) * 100, np.std(moyennes_repetitions, ddof=1) * 100


if __name__ == "__main__":
    print("Chargement du jeu de calibration...")
    df = pd.read_excel("data/Calibration_set_challenge.xlsx")

    cols_morpho_sans_th = ['volume [mm^3]', 'length [mm]', 'width [mm]']
    cols_morpho_toutes = cols_morpho_sans_th + ['thickness [mm]']
    cols_col = ['L', 'A', 'B']
    cols_meta = ['ID', 'Batch', 'Variety', 'ImageName']
    cols_nir = [c for c in df.columns if c not in cols_morpho_toutes + cols_col + cols_meta]

    y = df['Variety'].astype(str).values
    X_nir_brut = df[cols_nir].values.astype(float)
    X_col = df[cols_col].values.astype(float)
    X_m_toutes = df[cols_morpho_toutes].values.astype(float)
    X_m_sans_th = df[cols_morpho_sans_th].values.astype(float)

    # Exemple d'evaluation du modele final adapte sur les 20 repetitions x 5 folds
    print("Evaluation du modele final (20 x 5-fold = 100 splits)...")
    X_nir_sg2 = pretraiter_nir(X_nir_brut, utiliser_snv=True, fenetre=11, derivee=2)
    moy, std = evaluer_20x5_svm(X_nir_sg2, X_m_sans_th, X_col, y, poids=(3.0, 1.0, 0.5))
    print(f"Resultat officiel (20 x 5-fold) : {moy:.2f} % +/- {std:.2f} %")
