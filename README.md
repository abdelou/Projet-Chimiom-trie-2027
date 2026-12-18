# Projet Chimiométrie 2027 🌱

**Cours :** MARO-200 — Research Project on Algorithms for Data Science  
**Université :** Université de Mons (UMons)  
**Encadrants :** Prof. Nicolas Gillis & Prof. Arnaud Vandaele  
**Data Challenge :** [Chimiométrie 2027](https://chemom2027.sciencesconf.org/resource/page/id/16) (Société Française de Statistique — SFDS)  
**Auteurs :** Abdelouahad ALLA & Marcos FUNEZ FAMOSO  

---

## 📌 Objectif du Défi

Classifier individuellement des graines de pois secs parmi **7 variétés** (*Altarus, Atoll, Avatar, Greenway, Kameleon, Orchestra, Tiberius*) à partir de données multimodales :
- **Spectres proche infrarouge (NIR)** : 512 longueurs d'onde ($884.25$ – $1709.70$ nm)
- **Mesures morphologiques** : volume, longueur, largeur, épaisseur
- **Composantes couleur** : CIELAB ($L^*, a^*, b^*$)

- **Jeu de calibration :** 1 750 pois étiquetés (250 par variété).
- **Jeu de test :** 700 pois non étiquetés (`VAL_001` à `VAL_700`).
- **Protocole commun d'évaluation :** Validation croisée stratifiée 5-fold répétée **20 fois** (100 splits train/test, zéro fuite de données), moyenne $\pm$ écart-type sur les 20 répétitions.

---

## 📊 Résultats Principaux ($20 \times 5$-Fold Stratified CV, 100 Splits)

| Pipeline / Modèle | Prétraitement & Fusion | Accuracy ($20\times 5$-fold) | Écart-type ($\pm$) |
| :--- | :--- | :---: | :---: |
| **SVM RBF + 6 Descripteurs RGB (Final)** | **SNV + SG 2nde dériv. ($w=11$) + sans `thickness` + RGB (Forme, $L^*$, GLCM)** | **94.48 %** | **$\pm$ 0.22 %** |
| **Nested CV stricte + RGB ($5 \times 3$)** | **Tuning interne ($w, C, \gamma$, poids + $w_{\mathrm{RGB}}$ optionnel)** | **93.94 %** | **$\pm$ 1.45 %** |
| SVM RBF Adapté (sans RGB) | SNV + SG 2nde dériv. ($w=11$) + sans `thickness` + poids $(3, 1, 0.5)$ | 94.09 % | $\pm$ 0.32 % |
| Nested CV stricte sans RGB ($5 \times 3$) | Tuning interne ($w, C, \gamma$, poids) — zéro biais | 93.71 % | $\pm$ 1.56 % |
| SVM RBF (NIR + Couleur) | SNV + SG 2nde dériv. ($w=11$) + poids $(1, 1, 0)$ | 93.53 % | $\pm$ 0.30 % |
| SVM RBF (sans `thickness`) | SNV + SG 2nde dériv. ($w=11$) + blocs égaux | 92.97 % | $\pm$ 0.42 % |
| SVM RBF (SG 2nde dérivée) | SNV + SG 2nde dériv. ($w=15$) + blocs égaux | 92.74 % | $\pm$ 0.41 % |
| SVM RBF (SG 1ère dérivée) | SNV + SG 1ère dériv. ($w=15$) + blocs égaux | 88.04 % | $\pm$ 0.44 % |
| SVM Linéaire (Block-Scaled) | SNV + SG 1ère dériv. ($w=15$) + blocs égaux | 85.31 % | $\pm$ 0.26 % |
| PLS-DA (NIR seul, 20 LVs) | SNV + SG 2nde dériv. ($w=15$) | 82.27 % | $\pm$ 0.46 % |
| **Baseline Concaténation Brute** | **NIR brut + Morpho + Couleur (SVM Linéaire $C=1$)** | **78.27 %** | **$\pm$ 0.50 %** |
| SVM RBF (Morpho + Couleur) | StandardScaler (sans NIR) | 53.19 % | $\pm$ 0.56 % |

---

## 📁 Structure du Projet

```
projet_chimiometrie_2027/
├── main.py                              # Exécution complète du pipeline adapté -> data/My_contribution.xlsx
├── requirements.txt                     # Dépendances Python
├── data/
│   ├── Calibration_set_challenge.xlsx   # 1 750 pois étiquetés (calibration)
│   ├── Prediction_set_challenge.xlsx    # 700 pois non étiquetés (test)
│   └── My_contribution.xlsx             # 700 prédictions finales
├── figures/                             # Figures haute résolution (compatibles impression N&B)
└── src/
    ├── preprocessing.py                 # SNV, Savitzky-Golay, Frobenius Block Scaling, extraction
    ├── eval_common_protocol.py          # Protocole officiel 20 x 5-fold Stratified CV (100 splits)
    ├── december_nested_cv.py            # Validation croisée imbriquée stricte (5 x 3 Nested CV)
    ├── chimiometrie_2027_final.py       # Pipeline combiné SVM + 6 descripteurs RGB classiques (Otsu + GLCM)
    ├── optimize_december.py             # Étude fenêtre SG 2nde dérivée, poids des blocs & matrice fig14
    ├── january_vip_sopls.py             # Expériences SO-PLS, sélection spectrale VIP & ensemble hybride
    ├── regenerate_print_figures.py      # Génération des figures haute lisibilité (Fig. 1, 2, 3)
    ├── generate_fig13.py                # Analyse ANOVA & colinéarité des 7 variables physiques
    ├── sopls.py                         # Implémentation SO-PLS (Sequential & Orthogonalized PLS)
    └── eda.py / models.py               # Scripts initiaux d'exploration et benchmarks
```

---

## ⚙️ Installation & Reproduction

```bash
# 1. Créer l'environnement virtuel et installer les dépendances
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Exécuter le pipeline principal et régénérer data/My_contribution.xlsx
python main.py

# 3. Reproduire le protocole commun officiel (20 répétitions x 5-fold CV = 100 splits)
python src/eval_common_protocol.py

# 4. Reproduire la validation croisée imbriquée stricte (Nested CV 5 x 3)
python src/december_nested_cv.py

# 5. Régénérer les figures haute lisibilité (Fig. 1, 2, 3)
python src/regenerate_print_figures.py
```

---

## 👥 Équipe

- **Abdelouahad ALLA** (`abdelouahad.alla@student.umons.ac.be`)
- **Marcos FUNEZ FAMOSO** (`Marcos.FUNEZFAMOSO@student.umons.ac.be`)  
*Université de Mons (UMons) — MARO-200*
