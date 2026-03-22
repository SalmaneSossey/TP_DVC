# TP MLOps DVC - Air Quality UCI

## Objectif

Ce projet met en place un pipeline MLOps complet avec `DVC` autour du dataset **UCI Air Quality** (`id=360`), en respectant la logique du TP et avec une adaptation imposée: la récupération des données se fait via `ucimlrepo`.

Le pipeline produit:

- un dataset brut local `data/raw/AirQualityUCI.csv`,
- un versionnement du CSV brut avec `dvc add`,
- un pipeline DVC à 4 stages: `prepare`, `featurize`, `train`, `evaluate`,
- un classifieur `RandomForestClassifier` pour prédire `high_pollution`,
- des métriques validation et test dans `metrics/`.

La cible binaire est définie comme suit:

`high_pollution = 1 si CO(GT) >= 2.0, sinon 0`

## Structure du projet

```text
.
├── .gitignore
├── README.md
├── dvc.yaml
├── params.yaml
├── requirements.txt
├── data/
│   ├── features/
│   ├── processed/
│   └── raw/
├── metrics/
├── models/
├── notebooks/
│   └── tp_dvc_airquality.ipynb
└── src/
    ├── download_data.py
    ├── evaluate.py
    ├── featurize.py
    ├── prepare.py
    └── train.py
```

## Installation

### 1. Créer et activer un environnement Python

Python 3.11 est recommandé. Si une autre version récente est utilisée, vérifier la compatibilité des dépendances installées.

Sous Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si la création de l'environnement échoue sur `ensurepip`, une alternative pragmatique consiste à installer les dépendances dans l'environnement Python utilisateur:

```powershell
python -m pip install -r requirements.txt
```

### 2. Installer les dépendances

```powershell
python -m pip install -r requirements.txt
```

## Initialisation Git et DVC

Si nécessaire:

```powershell
git init
dvc init
```

## Récupération des données

Le dataset doit être téléchargé via `ucimlrepo` et exporté localement au format attendu par le TP:

```powershell
python src/download_data.py
```

Le CSV brut ne doit pas être versionné directement avec Git. Il faut utiliser DVC:

```powershell
dvc add data/raw/AirQualityUCI.csv
git add data/raw/.gitignore data/raw/AirQualityUCI.csv.dvc
```

## Exécution du pipeline

```powershell
dvc repro
```

Le graphe du pipeline:

```powershell
dvc dag
```

Les métriques:

```powershell
dvc metrics show
```

## Stages DVC

- `prepare`: nettoyage, remplacement de `-200`, création de `high_pollution`, split stratifié train/val/test.
- `featurize`: création des variables temporelles, suppression des lignes trop incomplètes, imputation médiane, normalisation min-max.
- `train`: entraînement du `RandomForestClassifier(class_weight="balanced")` et sauvegarde des métriques de validation.
- `evaluate`: calcul des métriques de test, matrice de confusion et rapport de classification.

## Comparaison d'expérience

Une expérience comparative peut être réalisée en modifiant `train.n_estimators` dans `params.yaml`, puis en relançant:

```powershell
dvc repro
dvc metrics diff HEAD
```

## Remote DVC local

Si vous souhaitez configurer un remote local plus tard, par exemple dans un dossier voisin du dépôt:

```powershell
dvc remote add -d localremote ..\TP_DVC_remote
dvc push
```

## Rappel important

Ne pas faire:

```powershell
git add data/raw/AirQualityUCI.csv
```

Faire:

```powershell
dvc add data/raw/AirQualityUCI.csv
```
