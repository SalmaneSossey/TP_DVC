# Experience comparative RandomForest

## Baseline

- Commit de reference: `3299fb9`
- Parametre: `train.n_estimators = 100`
- Validation: `val_accuracy = 0.915875`, `val_f1 = 0.908012`, `val_roc_auc = 0.981579`
- Test: `test_accuracy = 0.931711`, `test_f1 = 0.927076`, `test_roc_auc = 0.981538`

## Experience courante

- Parametre: `train.n_estimators = 200`
- Validation: `val_accuracy = 0.919946`, `val_f1 = 0.912072`, `val_roc_auc = 0.981467`
- Test: `test_accuracy = 0.931034`, `test_f1 = 0.926087`, `test_roc_auc = 0.981858`

## Lecture rapide

- La validation progresse legerement avec 200 arbres.
- Le test reste au-dessus du seuil de 0.80, mais baisse tres legerement en accuracy et f1.
- Le roc_auc test progresse legerement.
- Dans ce workspace Windows, `n_jobs=-1` echoue pour RandomForest a cause d'une restriction systeme; le script retombe automatiquement sur `n_jobs=1`.
