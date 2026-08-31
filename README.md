# PFE — Analyse des Séries Temporelles Financières via Deep Learning

**Master MADA — Université Mohammed V / UHP | ELHAJAJI SAID | Dir. Pr. JAOUAD DANANE (2025-2026)**

Implémentation des chapitres 2 et 3 de `main.pdf` : étude comparative de **8 modèles** sur deux marchés contrastés.

### 1. Contexte
Problématique : prévoir rendements/prix et volatilité en tenant compte de la non-stationnarité, du clustering de volatilité et des non-linéarités. Quatre familles comparées (Ch.1 de `main.pdf` §1.1-1.8) :

| Famille | Modèles |
|---|---|
| Économétrique | **ARIMA**, **GARCH(1,1)** |
| Apprentissage statistique | **SVR** (RBF/linéaire), **XGBoost** |
| Deep Learning récurrent | **MLP**, **LSTM**, **GRU** |
| Attention | **Transformer** encoder-only |

Métriques : RMSE / MAE / MAPE / R² / U-Theil / Directional Accuracy (DA) + test de **Diebold-Mariano** vs meilleur modèle.

### 2. Les deux notebooks

| Notebook | Dataset | Période | Taille | Cible | Features |
|---|---|---|---|---|---|
| `MASI_huit_8_modeles.ipynb` (Ch.3) | MASI — Bourse de Casablanca | 2018-01-02 → 2023 | **1 310** jours, 15 colonnes | `Close` (MASI) | 13 indices sectoriels (AGRO, BANK, BMC...) |
| `KO_TimeSeries_Comparative_Study_8_Models (1).ipynb` (Ch.2) | Coca-Cola (KO) — NYSE / Kaggle 100 Years | 1962-01-02 → 2025-09-12 | **16 618** jours | `adj_close` | Univarié (prix seul) |

> **Différence clé :** MASI = multivarié court (marché émergent), KO = univarié long (marché mature). Protocole identique 80/20 chronologique, sans shuffle.

### 3. Protocole commun
EDA → ADF (stationnarité) → ACF/PACF → prétraitement (`StandardScaler` pour MLP/SVR, `MinMaxScaler` pour LSTM/GRU/Transformer, brut pour XGBoost) → fenêtre glissante 10j (MASI) / 60j (KO) → entraînement → walk-forward 1-pas (ARIMA) / expanding-window 50-pas (GARCH) → évaluation hors-échantillon.

### 4. Résultats clés

**MASI (test 262 obs) :** ARIMA(3,1,1) > GRU > SVR > XGBoost. R² > 0.91 pour 7/8 modèles. DA jusqu'à 94% pour SVR/MLP (biais : indices sectoriels composent le MASI par construction — cf. `main.pdf` §3.1.3).

**KO (test 3 324 obs) :** ARIMA(1,1,1) > GRU > LSTM > Transformer. GARCH/XGBoost/SVR divergent (reconstruction prix depuis rendement moyen / incapacité arbres-noyaux à extrapoler tendance). DA ≈ 43-50% pour les 8 modèles → marche aléatoire (efficience faible).

> GARCH : meilleur en volatilité (usage natif, VaR §1.2.6), non en niveau de prix. Transformer pénalisé par fenêtre courte et peu de données.

DM test significatif (p < 0.05) sur les deux études, à lire comme indicatif (hypothèse i.i.d. non vérifiée).

### 5. Structure
```
Datasets_COCA_MASI/
├── MASI_huit_8_modeles.ipynb
├── KO_TimeSeries_Comparative_Study_8_Models (1).ipynb
├── Masi.csv / KO_*.csv (non versionnés — voir Kaggle)
├── main.pdf
└── README.md
```

### 6. Lancement
```bash
pip install -q arch kaggle statsmodels xgboost torch scikit-learn pmdarima
# MASI : ouvrir MASI_huit_8_modeles.ipynb → Run All (CPU suffit)
# KO   : placer kaggle.json → KO_...ipynb → Run All (GPU T4 recommandé pour LSTM/GRU/Transformer, 80 epochs)
```

### 7. Référence
Mémoire complet : `main.pdf` (Ch.1 théorie, Ch.2 KO, Ch.3 MASI, Conclusion & perspectives Transformer/Informer, hybrides, explicabilité).
