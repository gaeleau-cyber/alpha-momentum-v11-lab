# Alpha Momentum V1.2 — déploiement indépendant

## Fichiers requis à la racine du dépôt GitHub
- `app.py`
- `alpha_momentum_v11.py`
- `alpha_momentum_v1_reference.py`
- `universe_groups.json`
- `requirements.txt`

## Déploiement
1. Créer un dépôt GitHub indépendant, par exemple `alpha-momentum-v12-lab`.
2. Déposer les cinq fichiers à la racine.
3. Dans Streamlit Community Cloud, créer une application depuis ce dépôt, branche `main`, fichier `app.py`.
4. Déployer. L'application télécharge les cours elle-même depuis Yahoo Finance ; aucun CSV utilisateur n'est requis.

## Fonctionnement
- Sélection des univers CAC 40, SRD/grandes et moyennes valeurs, Euronext Paris/valeurs moyennes, Euronext Growth/petites valeurs et univers historique Atlantique.
- Possibilité d'ajouter des symboles Yahoo Finance manuellement, par exemple `GNFT.PA` ou `DEZ.DE`.
- Les listes sont une sélection élargie, non un export exhaustif et garanti de tous les titres de chaque marché. Les codes sans données sont signalés dans l'application.
- Le scanner affiche le nom de la société, son code, la décision, le score, les niveaux d'entrée/stop/objectif, la quantité, le risque estimé et le ratio rendement/risque.

Aucune modification de l'application de production Atlantique V2.2.
