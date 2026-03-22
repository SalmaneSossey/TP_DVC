# REPORT - TP MLOps DVC sur Air Quality UCI

## 1. Contexte et objectif

L'objectif de ce TP est de construire un projet MLOps complet, reproductible et versionne avec Git + DVC autour du dataset **UCI Air Quality** (`id=360`).

Le projet devait respecter la logique pedagogique du TP, avec une adaptation imposee :

- le dataset ne doit pas etre telecharge manuellement au format ZIP,
- l'import doit obligatoirement se faire via la librairie `ucimlrepo`,
- le CSV brut local doit ensuite etre sauvegarde dans `data/raw/AirQualityUCI.csv`,
- ce CSV doit etre versionne avec `dvc add` et non avec `git add`.

Le pipeline principal devait etre implemente sous forme de scripts Python orchestres par DVC, et non sous forme de notebook seul.

## 2. Objectif fonctionnel du projet

Le projet final devait permettre de :

1. recuperer le dataset UCI Air Quality via `ucimlrepo`,
2. sauvegarder localement le dataset brut dans `data/raw/AirQualityUCI.csv`,
3. versionner ce fichier avec DVC,
4. construire un pipeline DVC compose de 4 stages : `prepare`, `featurize`, `train`, `evaluate`,
5. entrainer un modele `RandomForestClassifier` pour predire la cible binaire `high_pollution`,
6. produire les metriques de validation et de test,
7. conserver un depot propre, lisible et pret a etre rendu.

## 3. Dataset utilise

- **Nom** : Air Quality
- **Source** : UCI Machine Learning Repository
- **Identifiant** : `360`
- **URL UCI** : `https://archive.ics.uci.edu/dataset/360/air+quality`
- **Mode de recuperation** : `fetch_ucirepo(id=360)`

Le dataset contient des mesures horaires de pollution de l'air et de capteurs chimiques deployes dans une ville italienne.

Contraintes importantes respectees :

- les valeurs manquantes sentinelles sont codees avec `-200`,
- la cible a predire est :

```text
high_pollution = 1 si CO(GT) >= 2.0, sinon 0
```

### 3.1 Observation sur le nombre de lignes

La metadata UCI annonce `9358` instances. Apres recuperation via `ucimlrepo` et sauvegarde CSV, le fichier local produit contient `9357` lignes et `15` colonnes.

Cette legere difference ne bloque pas le TP. Le pipeline a ete construit sur le CSV reellement obtenu via `ucimlrepo`, ce qui respecte l'adaptation imposee.

### 3.2 Statistiques brutes observees

Lors de l'execution de `src/download_data.py`, les informations suivantes ont ete affichees :

- shape du CSV sauvegarde : `9357 x 15`
- nombre total de valeurs `-200` : `16701`
- colonnes :
  - `Date`
  - `Time`
  - `CO(GT)`
  - `PT08.S1(CO)`
  - `NMHC(GT)`
  - `C6H6(GT)`
  - `PT08.S2(NMHC)`
  - `NOx(GT)`
  - `PT08.S3(NOx)`
  - `NO2(GT)`
  - `PT08.S4(NO2)`
  - `PT08.S5(O3)`
  - `T`
  - `RH`
  - `AH`

## 4. Technologies et dependances

Le projet repose sur les dependances suivantes :

- `dvc`
- `pandas`
- `scikit-learn`
- `pyyaml`
- `ucimlrepo`
- `jupyter`
- `ipykernel`

Un fichier `requirements.txt` propre a ete cree.

## 5. Structure du projet

La structure obtenue est la suivante :

```text
.
??? .dvc/
??? .dvcignore
??? .gitignore
??? README.md
??? REPORT.md
??? data/
?   ??? features/
?   ??? processed/
?   ??? raw/
??? dvc.lock
??? dvc.yaml
??? metrics/
??? models/
??? notebooks/
?   ??? tp_dvc_airquality.ipynb
??? params.yaml
??? requirements.txt
??? src/
    ??? download_data.py
    ??? evaluate.py
    ??? featurize.py
    ??? prepare.py
    ??? train.py
```

## 6. Parametrage du pipeline

Le fichier `params.yaml` contient la configuration suivante :

```yaml
prepare:
  test_size: 0.2
  val_size: 0.1
  random_state: 42
  target_col: "CO(GT)"
  missing_value: -200
  co_high_threshold: 2.0

featurize:
  normalize: true
  drop_na_rows: true
  add_time_features: true

train:
  n_estimators: 200
  max_depth: 8
  min_samples_split: 4
  random_state: 42

evaluate:
  threshold: 0.80
```

Remarque : la valeur actuelle de `train.n_estimators` est `200`, car une experience comparative a ete realisee apres le premier run fonctionnel.

## 7. Description detaillee des scripts

### 7.1 `src/download_data.py`

Ce script :

- importe le dataset avec `fetch_ucirepo(id=360)`,
- affiche la metadata et les variables UCI,
- reconstruit le dataframe brut complet,
- cree `data/raw/` si necessaire,
- sauvegarde le CSV dans le format compatible avec le TP :
  - `sep=';'`
  - `decimal=','`
  - `encoding='latin-1'`
  - `index=False`
- relit le CSV pour verification,
- affiche la shape, les colonnes, le nombre de `-200` et le chemin du fichier sauvegarde.

### 7.2 `src/prepare.py`

Ce script correspond au stage `prepare` du pipeline DVC.

Traitements effectues :

- lecture du CSV brut avec :
  - `sep=';'`
  - `decimal=','`
  - `encoding='latin-1'`
- suppression des lignes et colonnes completement vides,
- remplacement de `-200` par `NaN`,
- suppression des lignes dont `CO(GT)` est manquant,
- creation de la cible binaire `high_pollution`,
- split stratifie `train / val / test`.

### 7.3 `src/featurize.py`

Ce script correspond au stage `featurize`.

Traitements effectues :

- lecture de `train.csv`, `val.csv`, `test.csv`,
- creation de variables temporelles a partir de `Date` et `Time` :
  - `hour`
  - `dayofweek`
  - `month`
  - `is_weekend`
  - `is_rushhour`
- exclusion des colonnes non predictives directes :
  - `CO(GT)`
  - `high_pollution`
  - `Date`
  - `Time`
- suppression des lignes trop incompletes si `drop_na_rows=true`,
- imputation mediane calculee uniquement sur le train,
- normalisation min-max calculee uniquement sur le train,
- sauvegarde des jeux features dans `data/features/`.

### 7.4 `src/train.py`

Ce script correspond au stage `train`.

Traitements effectues :

- lecture de `train_feat.csv` et `val_feat.csv`,
- separation entre variables explicatives et cible,
- entrainement d'un `RandomForestClassifier` avec :
  - `class_weight='balanced'`
  - `n_estimators`, `max_depth`, `min_samples_split`, `random_state` issus de `params.yaml`,
- calcul des metriques de validation :
  - accuracy
  - f1
  - roc_auc
- sauvegarde du modele dans `models/model.pkl`,
- sauvegarde des metriques dans `metrics/scores.json`,
- affichage des 5 features importances principales.

### 7.5 `src/evaluate.py`

Ce script correspond au stage `evaluate`.

Traitements effectues :

- chargement du modele depuis `models/model.pkl`,
- lecture de `data/features/test_feat.csv`,
- calcul des metriques de test,
- calcul de `threshold_ok` selon le seuil `0.80`,
- sauvegarde du rapport complet dans `metrics/report.json`,
- affichage de la matrice de confusion et du `classification_report`.

## 8. Pipeline DVC

Le pipeline DVC contient exactement 4 stages :

1. `prepare`
2. `featurize`
3. `train`
4. `evaluate`

### 8.1 Graphe logique

```text
data/raw/AirQualityUCI.csv.dvc
        |
     prepare
        |
    featurize
        |
      train
        |
    evaluate
```

### 8.2 Fichiers d'entree et de sortie

- **Entree brute** : `data/raw/AirQualityUCI.csv`
- **Sorties prepare** :
  - `data/processed/train.csv`
  - `data/processed/val.csv`
  - `data/processed/test.csv`
- **Sorties featurize** :
  - `data/features/train_feat.csv`
  - `data/features/val_feat.csv`
  - `data/features/test_feat.csv`
- **Sortie train** :
  - `models/model.pkl`
  - `metrics/scores.json`
- **Sortie evaluate** :
  - `metrics/report.json`

## 9. Nettoyage des donnees et split

### 9.1 Etat apres nettoyage

Le stage `prepare` a produit les informations suivantes :

- shape brute : `9357 x 15`
- shape apres nettoyage : `7674 x 16`

La colonne supplementaire est la cible `high_pollution`.

### 9.2 Valeurs manquantes observees apres remplacement de `-200`

Les principales colonnes touchant le plus les valeurs manquantes sont :

- `NMHC(GT)` : `6784`
- `NO2(GT)` : `416`
- `NOx(GT)` : `413`
- plusieurs autres colonnes capteurs / meteo : `330`

### 9.3 Distribution de la cible

Distribution de `high_pollution` :

- classe `0` : `4125` observations, soit `53.75 %`
- classe `1` : `3549` observations, soit `46.25 %`

Le jeu est donc relativement equilibre, mais `class_weight='balanced'` a tout de meme ete conserve conformement au TP.

### 9.4 Tailles des splits

Apres le split stratifie :

- train : `5371`
- validation : `768`
- test : `1535`

Apres featurization et suppression des lignes trop incompletes :

- train final : `5128`
- validation finale : `737`
- test final : `1479`

## 10. Feature engineering

Les nouvelles variables temporelles ajoutees sont :

- `hour`
- `dayofweek`
- `month`
- `is_weekend`
- `is_rushhour`

La liste finale des features utilisees pour l'apprentissage est :

- `PT08.S1(CO)`
- `NMHC(GT)`
- `C6H6(GT)`
- `PT08.S2(NMHC)`
- `NOx(GT)`
- `PT08.S3(NOx)`
- `NO2(GT)`
- `PT08.S4(NO2)`
- `PT08.S5(O3)`
- `T`
- `RH`
- `AH`
- `hour`
- `dayofweek`
- `month`
- `is_weekend`
- `is_rushhour`

Soit un total de `17` features.

## 11. Modele retenu

Le modele choisi est :

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=4,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)
```

### 11.1 Particularite d'execution observee

Dans cet environnement Windows, l'execution reelle avec `n_jobs=-1` echoue a cause d'une restriction systeme (`WinError 5`) lors de la creation du thread pool.

Pour conserver un pipeline robuste, le script `src/train.py` effectue automatiquement un repli sur `n_jobs=1` si l'execution parallele est refusee.

Dans les metriques sauvegardees :

- `requested_n_jobs = -1`
- `used_n_jobs = 1`

## 12. Resultats obtenus

### 12.1 Metriques de validation finales

Experience courante (`n_estimators=200`) :

- `val_accuracy = 0.919946`
- `val_f1 = 0.912072`
- `val_roc_auc = 0.981467`

### 12.2 Metriques de test finales

- `test_accuracy = 0.931034`
- `test_f1 = 0.926087`
- `test_roc_auc = 0.981858`
- `threshold_ok = true`
- `n_test = 1479`

Le seuil d'acceptation demande par le TP etait :

```text
test_accuracy >= 0.80
```

Ce critere est donc largement satisfait.

### 12.3 Matrice de confusion

La matrice de confusion finale est :

```text
[[738, 59],
 [ 43, 639]]
```

Interpretation :

- `738` vrais negatifs,
- `639` vrais positifs,
- `59` faux positifs,
- `43` faux negatifs.

### 12.4 Rapport de classification

Classe `0` :

- precision : `0.944942`
- recall : `0.925972`
- f1-score : `0.935361`

Classe `1` :

- precision : `0.915473`
- recall : `0.936950`
- f1-score : `0.926087`

Moyenne macro :

- precision : `0.930208`
- recall : `0.931461`
- f1-score : `0.930724`

## 13. Importance des variables

Lors du run final, les 5 features les plus importantes affichees par le modele sont :

1. `PT08.S2(NMHC)`
2. `C6H6(GT)`
3. `PT08.S1(CO)`
4. `PT08.S5(O3)`
5. `NOx(GT)`

Cela est coherent avec la nature du probleme, puisque plusieurs capteurs chimiques et concentrations liees a la pollution contribuent fortement a la prediction de `high_pollution`.

## 14. Experience comparative demandee

Une experience comparative a ete realisee en modifiant :

- `train.n_estimators : 100 -> 200`

### 14.1 Baseline de reference

- commit : `3299fb9`
- parametre : `n_estimators = 100`
- validation :
  - `val_accuracy = 0.915875`
  - `val_f1 = 0.908012`
  - `val_roc_auc = 0.981579`
- test :
  - `test_accuracy = 0.931711`
  - `test_f1 = 0.927076`
  - `test_roc_auc = 0.981538`

### 14.2 Experience courante

- commit courant : `f548da4`
- parametre : `n_estimators = 200`
- validation :
  - `val_accuracy = 0.919946`
  - `val_f1 = 0.912072`
  - `val_roc_auc = 0.981467`
- test :
  - `test_accuracy = 0.931034`
  - `test_f1 = 0.926087`
  - `test_roc_auc = 0.981858`

### 14.3 Lecture des differences

Sortie `dvc metrics diff HEAD` :

- la validation progresse legerement en accuracy et en f1,
- l'accuracy test et le f1 test baissent tres legerement,
- le roc_auc test progresse legerement,
- dans les deux cas, le modele reste largement au-dessus du seuil minimal de `0.80`.

Conclusion sur cette comparaison :

- `200` arbres n'apportent pas un gain decisif sur le test,
- la difference est faible,
- le pipeline DVC permet cependant de tracer proprement l'experience et de comparer les resultats.

## 15. Notebook de synthese

Un notebook pedagogique a ete cree dans :

- `notebooks/tp_dvc_airquality.ipynb`

Son role est uniquement de :

- rappeler la structure du pipeline,
- verifier la presence des donnees,
- charger les fichiers JSON de metriques,
- afficher eventuellement la matrice de confusion.

Le notebook ne remplace pas le pipeline de production, qui repose bien sur les scripts Python + DVC.

## 16. Commandes principales executees

Les commandes importantes executees pendant la realisation du TP sont les suivantes :

```powershell
git init
python -m pip install -r requirements.txt
python -m dvc init -f
python src/download_data.py
python -m dvc add data/raw/AirQualityUCI.csv
python -m dvc repro
python -m dvc dag
python -m dvc metrics show
python -m dvc metrics diff HEAD
```

## 17. Versionnement Git et DVC

Le depot Git contient deux commits principaux utiles pour la lecture du travail :

1. `3299fb9` - baseline initiale du pipeline DVC avec `n_estimators=100`
2. `f548da4` - experience comparative avec `n_estimators=200`

Regles respectees :

- le CSV brut n'a pas ete ajoute directement a Git,
- le fichier brut a ete suivi avec :

```powershell
python -m dvc add data/raw/AirQualityUCI.csv
```

Fichiers DVC importants :

- `data/raw/AirQualityUCI.csv.dvc`
- `dvc.yaml`
- `dvc.lock`

## 18. Difficultes rencontrees et solutions

### 18.1 Installation / environnement Python

La creation d'un environnement virtuel local `.venv` a echoue a cause de restrictions de permissions Windows sur `ensurepip`.

Solution retenue : installation pragmatique des dependances dans l'environnement Python utilisateur pour finaliser le TP sans bloquer le projet.

### 18.2 Initialisation DVC sous Windows

`dvc init` a initialement echoue en tentant d'acceder a `C:\ProgramData\iterative`.

Solution retenue : utiliser un cache DVC local dans le workspace via la variable d'environnement `DVC_SITE_CACHE_DIR` lors des commandes DVC executees dans ce contexte.

### 18.3 Telechargement reseau du dataset UCI

Le script `src/download_data.py` a necessite un acces reseau autorise pour recuperer les donnees depuis UCI via `ucimlrepo`.

### 18.4 Parallellisme RandomForest

Le mode `n_jobs=-1` a provoque un `WinError 5` dans cet environnement.

Solution retenue : fallback automatique vers `n_jobs=1` dans `src/train.py`, tout en conservant la configuration pedagogique demandee.

## 19. Remote DVC

Un remote DVC local n'a pas ete configure directement dans ce workspace car la creation d'un dossier voisin sortait du perimetre d'ecriture autorise.

La commande recommandee pour le faire manuellement plus tard est :

```powershell
dvc remote add -d localremote ..\TP_DVC_remote
dvc push
```

## 20. Conclusion

Le TP a ete mene a son terme avec succes.

Le projet final fournit :

- un import du dataset UCI Air Quality via `ucimlrepo`,
- une sauvegarde locale du CSV brut au format attendu,
- un versionnement DVC correct du dataset brut,
- un pipeline DVC complet a 4 stages,
- un modele de classification binaire fonctionnel,
- des metriques de validation et de test satisfaisantes,
- une experience comparative tracee entre deux configurations du modele,
- un notebook de synthese,
- une documentation exploitable pour la redaction du rapport PDF.

Le resultat final est conforme a l'objectif pedagogique du TP et au cahier des charges technique impose.
