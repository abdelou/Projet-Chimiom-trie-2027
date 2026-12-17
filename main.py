# Projet Chimiometrie 2027 (MARO-200 - UMons)
# Etudiants : Abdelouahad ALLA et Marcos FUNEZ FAMOSO
# Ce script lance notre modele principal et cree le fichier de predictions final.

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# --- 1. Fonctions simples de pretraitement ---

def appliquer_snv_et_sg(X_nir, fenetre=11, ordre=2, derivee=2):
    # Etape 1 : SNV (on centre et reduit chaque graine toute seule, ligne par ligne)
    moyenne = np.mean(X_nir, axis=1, keepdims=True)
    ecart_type = np.std(X_nir, axis=1, keepdims=True)
    ecart_type[ecart_type == 0] = 1.0
    X_snv = (X_nir - moyenne) / ecart_type

    # Etape 2 : filtre de Savitzky-Golay (lissage + derivee 2nde)
    X_sg = savgol_filter(X_snv, window_length=fenetre, polyorder=ordre, deriv=derivee, axis=1)
    return X_sg


def corriger_valeurs_negatives(X_train, X_test):
    # On remplace les valeurs <= 0 (erreur de mesure, ex: ligne 950) par la mediane du train
    X_tr = X_train.copy()
    X_te = X_test.copy()
    for col in range(X_tr.shape[1]):
        valeurs_valides = X_tr[X_tr[:, col] > 0, col]
        mediane = np.median(valeurs_valides)
        X_tr[X_tr[:, col] <= 0, col] = mediane
        X_te[X_te[:, col] <= 0, col] = mediane
    return X_tr, X_te


def normaliser_bloc_frobenius(X_train, X_test, poids=1.0):
    # Standardisation classique (moyenne 0, ecart-type 1) calculee sur le train seulement
    moy = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1.0
    X_tr = (X_train - moy) / std
    X_te = (X_test - moy) / std

    # Frobenius block scaling : on divise par la norme de Frobenius / sqrt(N)
    # pour que chaque bloc ait une variance totale de 1, puis on applique son poids
    N = X_tr.shape[0]
    norme_frob = np.linalg.norm(X_tr, 'fro') / np.sqrt(N)
    facteur = np.sqrt(poids) / norme_frob
    return X_tr * facteur, X_te * facteur


# --- 2. Chargement des fichiers Excel ---

print("Chargement des donnees...")
df_train = pd.read_excel("data/Calibration_set_challenge.xlsx")
df_test = pd.read_excel("data/Prediction_set_challenge.xlsx")

# Colonnes physiques (on enleve 'thickness [mm]' car elle apporte surtout du bruit)
cols_morpho = ['volume [mm^3]', 'length [mm]', 'width [mm]']
cols_couleur = ['L', 'A', 'B']
cols_meta = ['ID', 'Batch', 'Variety', 'ImageName', 'thickness [mm]']
cols_nir = [c for c in df_train.columns if c not in cols_morpho + cols_couleur + cols_meta]

# Extraction des matrices numpy
y_train = df_train['Variety'].astype(str).values
X_nir_train = appliquer_snv_et_sg(df_train[cols_nir].values.astype(float))
X_nir_test = appliquer_snv_et_sg(df_test[cols_nir].values.astype(float))

X_morpho_train = df_train[cols_morpho].values.astype(float)
X_morpho_test = df_test[cols_morpho].values.astype(float)

X_col_train = df_train[cols_couleur].values.astype(float)
X_col_test = df_test[cols_couleur].values.astype(float)

# Poids choisis pour les 3 blocs : NIR = 3, Couleur = 1, Morphologie = 0.5
w_nir, w_col, w_morpho = 3.0, 1.0, 0.5

# --- 3. Validation croisee stratifiee 5-fold (sans fuite de donnees) ---

print("Lancement de la validation croisee 5-fold...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = []

for numero_pli, (idx_tr, idx_va) in enumerate(skf.split(X_nir_train, y_train), 1):
    # Correction des valeurs aberrantes sur le pli d'entrainement uniquement
    m_tr, m_va = corriger_valeurs_negatives(X_morpho_train[idx_tr], X_morpho_train[idx_va])

    # Normalisation Frobenius de chaque bloc sur le train uniquement
    n_tr, n_va = normaliser_bloc_frobenius(X_nir_train[idx_tr], X_nir_train[idx_va], w_nir)
    c_tr, c_va = normaliser_bloc_frobenius(X_col_train[idx_tr], X_col_train[idx_va], w_col)
    m_tr, m_va = normaliser_bloc_frobenius(m_tr, m_va, w_morpho)

    # Fusion des 3 blocs
    X_tr = np.hstack([n_tr, c_tr, m_tr])
    X_va = np.hstack([n_va, c_va, m_va])

    # Entrainement du SVM RBF
    modele = SVC(kernel='rbf', C=50.0, gamma=0.05, random_state=42)
    modele.fit(X_tr, y_train[idx_tr])

    # Prediction et score du pli
    pred = modele.predict(X_va)
    acc = accuracy_score(y_train[idx_va], pred)
    scores.append(acc)
    print(f"  Pli {numero_pli} : {acc * 100:.2f} %")

print(f"\nAccuracy moyenne (5-fold) : {np.mean(scores) * 100:.2f} % (+/- {np.std(scores) * 100:.2f} %)")

# --- 4. Entrainement final sur les 1750 graines et prediction des 700 graines de test ---

print("\nCalcul des predictions finales sur les 700 graines de test...")
m_tr_final, m_te_final = corriger_valeurs_negatives(X_morpho_train, X_morpho_test)
n_tr_final, n_te_final = normaliser_bloc_frobenius(X_nir_train, X_nir_test, w_nir)
c_tr_final, c_te_final = normaliser_bloc_frobenius(X_col_train, X_col_test, w_col)
m_tr_final, m_te_final = normaliser_bloc_frobenius(m_tr_final, m_te_final, w_morpho)

X_train_final = np.hstack([n_tr_final, c_tr_final, m_tr_final])
X_test_final = np.hstack([n_te_final, c_te_final, m_te_final])

modele_final = SVC(kernel='rbf', C=50.0, gamma=0.05, random_state=42)
modele_final.fit(X_train_final, y_train)
predictions = modele_final.predict(X_test_final)

# Sauvegarde dans le fichier Excel officiel
resultat = pd.DataFrame({
    'ID': df_test['ID'],
    'Prediction': predictions
})
resultat.to_excel("data/My_contribution.xlsx", index=False)

print("Fichier sauvegarde : data/My_contribution.xlsx")
print("\nNombre de graines predites par variete :")
print(resultat['Prediction'].value_counts())
