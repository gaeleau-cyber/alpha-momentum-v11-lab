# Alpha Momentum V1.1 — application autonome

## Déploiement Streamlit Community Cloud

1. Créer un dépôt GitHub distinct de `atlantique-algo` (ne pas modifier le dépôt Atlantique V2.2).
2. Y déposer `app.py`, `alpha_momentum_v11.py`, `alpha_momentum_v1_reference.py`, `universe.txt` et `requirements.txt`.
3. Dans Streamlit Community Cloud, créer une application depuis ce dépôt et choisir `app.py` comme fichier principal.
4. L'application télécharge elle-même les cours Yahoo Finance au clic sur **Télécharger / actualiser les cours**. Aucun CSV n'est à uploader.

## Fonctionnalités

- Téléchargement groupé des cours quotidiens OHLCV pour l'univers de 100 actions du laboratoire, plus l'indice proxy `^STOXX50E`.
- Calcul des indicateurs et du score V1.1.
- Affichage du nom de la société (via les métadonnées Yahoo Finance) et du code.
- Zone d'achat technique indicative basée sur MM20 et Kijun.
- Prompt d'analyse IA copiable, plus liens d'ouverture ChatGPT et Gemini.

## Limites

Les noms peuvent rester sous forme de code si Yahoo Finance ne fournit pas de métadonnées. Les cours peuvent être retardés, indisponibles ou incomplets. La zone MM20/Kijun est un repère de travail, pas une recommandation d'achat. Le benchmark est un proxy. L'application est indépendante d'Atlantique V2.2 et ne transmet aucun ordre.
