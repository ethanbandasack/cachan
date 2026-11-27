"""Prépare les photos du jeu (photos/*.jpg, 800 px de côté au plus) et photos.json (familles, crédits).

Sources : photos des diapositives (Slides/images/sources, crédits dans credits.json) et photos
téléchargées sur Wikimedia Commons par chercher_commons.py (outils/telechargees, commons_meta.json).
Les familles regroupent des photos qui se ressemblent : le jeu y pioche les paires « différentes ».

Usage (depuis Site/) : uv run --with pillow python -I outils/preparer_photos.py
"""
import html, json, os, re
from PIL import Image, ImageOps

ICI = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(ICI)
SLIDES = os.path.join(SITE, "..", "Slides", "images")

# nom affiché -> (fichier source, clé de crédit, famille)
DIAPOS = {
    "chien": "chien", "chat": "chat", "renard": "renard", "ara": "ara", "croissant": "croissant",
    "pizza": "pizza", "voiture1": "voiture", "voiture2": "voiture", "huskies": "chien",
    "chevaux": "cheval", "patte": "chien", "tanche_a": "poisson",
}
COMMONS = {
    "golden_0": "chien", "golden_1": "chien", "labrador_0": "chien", "labrador_1": "chien",
    "siamois_0": "chat", "siamois_1": "chat", "tigre_chat_0": "chat", "tigre_chat_1": "chat",
    "renard2_0": "renard", "renard2_1": "renard", "ara2_0": "ara", "ara2_1": "ara",
    "croissant2_0": "viennoiserie", "croissant2_1": "viennoiserie", "pain_choc_0": "viennoiserie",
    "pain_choc_1": "viennoiserie", "pizza2_0": "pizza", "pizza2_1": "pizza",
    "berline_0": "voiture", "berline_1": "voiture", "cheval_0": "cheval", "zebre_0": "cheval",
    "zebre_1": "cheval", "tigre_0": "tigre", "tigre_1": "tigre", "hibou_0": "hibou", "hibou_1": "hibou",
    "eiffel_0": "monument", "eiffel_1": "monument", "phare_0": "monument", "phare_1": "monument",
    "tournesol_0": "fleur", "tournesol_1": "fleur", "tulipes_0": "fleur", "tulipes_1": "fleur",
    "fraise_0": "fruit", "fraise_1": "fruit", "pomme_0": "fruit", "pomme_1": "fruit",
    "velo_0": "velo", "velo_1": "velo", "macarons_0": "macaron", "macarons_1": "macaron",
}


def sans_balises(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def enregistrer(src, nom):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.thumbnail((800, 800), Image.LANCZOS)
    im.save(os.path.join(SITE, "photos", f"{nom}.jpg"), quality=82, optimize=True)


credits_diapos = json.load(open(os.path.join(SLIDES, "credits.json")))
# auteur tronqué dans credits.json (balise HTML coupée)
credits_diapos["renard"]["auteur"] = "ClaudiaTen"
meta = json.load(open(os.path.join(ICI, "commons_meta.json")))
sortie = []
for nom, famille in DIAPOS.items():
    c = credits_diapos[nom]
    enregistrer(os.path.join(SLIDES, c["fichier"]), nom)
    sortie.append({"nom": nom, "famille": famille, "titre": sans_balises(c["titre"]).removeprefix("File:"),
                   "auteur": sans_balises(c["auteur"]), "licence": c["licence"], "page": c["page"]})
for nom, famille in COMMONS.items():
    c = meta[nom]
    enregistrer(os.path.join(ICI, "telechargees", f"{nom}.jpg"), nom)
    sortie.append({"nom": nom, "famille": famille, "titre": c["titre"].removeprefix("File:"),
                   "auteur": sans_balises(c["auteur"]), "licence": c["licence"], "page": c["page"]})
# second lot (telecharger_lot2.py) : trois photos par sujet, sauf celles écartées à la relecture
lot2 = os.path.join(ICI, "lot2.json")
for nom, c in (json.load(open(lot2)).items() if os.path.exists(lot2) else []):
    if c["exclu"]:
        continue
    enregistrer(os.path.join(ICI, "telechargees", f"{nom}.jpg"), nom)
    sortie.append({"nom": nom, "famille": c["famille"], "groupe": c["groupe"], "titre": c["titre"],
                   "auteur": c["auteur"], "licence": c["licence"], "page": c["page"]})
json.dump(sortie, open(os.path.join(SITE, "photos.json"), "w"), ensure_ascii=False, indent=1)
print(len(sortie), "photos")
