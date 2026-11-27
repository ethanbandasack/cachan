# Aller en prépa, mais encore ?

Site de l'intervention au lycée de Cachan (30 novembre 2026) : diapositives, jeu « même photo ? », questions et avis.

## Mettre à jour

- Diapositives : déposer le PDF à la racine sous le nom `slides.pdf`.
- Formulaires : dans `index.html`, remplacer `LIEN_FORMULAIRE_QUESTIONS` et `LIEN_FORMULAIRE_AVIS` par les liens des formulaires (Google Forms, sans connexion requise ni collecte d'adresse mail).
- Photos du jeu : `uv run --with pillow python -I outils/preparer_photos.py` (les originaux téléchargés restent hors du dépôt, dans `outils/telechargees/`).

## Formulaires proposés

Questions : un seul champ « Ta question » (paragraphe).

Avis :
1. Niveau (Seconde, Première, Terminale).
2. La séance m'a plu (1 à 5).
3. Je sais dire ce qu'est une paire « même photo » pour une IA (1 à 5).
4. Je sais ce qu'est un faux positif et un faux négatif (1 à 5).
5. Je vois mieux ce qu'est la prépa (1 à 5).
6. Une chose à améliorer ? (texte libre)
