"""Banque de paires du jeu « même photo ? » (site et feuillets), jugées par SimCLR.

Principe : la catégorie ne doit pas trahir la réponse.
- « Même photo » : deux recadrages de la même photo, retouchés indépendamment ; aux niveaux 2 et 3,
  les deux zones ne se recouvrent pas, donc elles peuvent montrer des choses différentes.
- « Photos différentes » : les vues de deux photos que SimCLR trouve les plus semblables, quelle que
  soit leur catégorie (aucune règle de famille).
Niveau d'une paire (1 facile à 3 très difficile) : d'après la similarité SimCLR (cosinus des projections,
seuil 0,54 calibré dans Slides/test_simclr/RESULTATS.md). Niveau 3 : SimCLR se trompe.

Sorties :
- site : paires/<id>_{a,b}.jpg (400 x 300) et paires.json ;
- feuillets et diapositives : Slides/images/jeu3_*.jpg, rendus depuis les photos d'origine, et
  Slides/test_simclr/jeu_v3.json.

Usage (depuis Site/) : uv run --with torch --with torchvision --with pillow --with numpy python outils/generer_paires.py <ckpt>
"""
import json, os, random, sys
import numpy as np
import torch
from PIL import Image, ImageOps

ICI = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(ICI)
SLIDES = os.path.join(SITE, "..", "Slides")
sys.path.insert(0, os.path.join(SLIDES, "test_simclr"))
from simclr import charger, plonger, appliquer  # noqa: E402

SEUIL = json.load(open(os.path.join(SLIDES, "test_simclr", "calibration.json")))["seuil"]
N_VUES = 60
PAR_CASE = 40  # paires par niveau et par type
device = "mps" if torch.backends.mps.is_available() else "cpu"
enc, proj = charger(sys.argv[1], device)
rng = random.Random(3)

# --- photos et fichiers d'origine
photos = json.load(open(os.path.join(SITE, "photos.json")))
credits_diapos = json.load(open(os.path.join(SLIDES, "images", "credits.json")))
def origine(nom):
    f = os.path.join(ICI, "telechargees", f"{nom}.jpg")
    return f if os.path.exists(f) else os.path.join(SLIDES, "images", credits_diapos[nom]["fichier"])
noms = [p["nom"] for p in photos]
petites = {n: ImageOps.exif_transpose(Image.open(os.path.join(SITE, "photos", f"{n}.jpg"))).convert("RGB") for n in noms}


def boite(im, part_min, part_max):
    W, H = im.size
    s = rng.uniform(part_min, part_max)
    cw = (s * W * H * 4 / 3) ** 0.5; ch = cw * 3 / 4
    if cw > W: cw, ch = W, W * 3 / 4
    if ch > H: ch, cw = H, H * 4 / 3
    x, y = rng.uniform(0, W - cw), rng.uniform(0, H - ch)
    return [x / W, y / H, (x + cw) / W, (y + ch) / H]


def tirer_vue(im):
    v = {"boite": boite(im, 0.08, 0.5), "miroir": rng.random() < 0.5}
    if rng.random() < 0.8:
        v["couleur"] = [rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.4), rng.uniform(0, 1.8), rng.uniform(-0.15, 0.15)]
    v["gris"] = rng.random() < 0.2
    v["solarisation"] = rng.random() < 0.2
    v["flou"] = rng.uniform(1, 2) if rng.random() < 0.2 else 0
    return v


def rendu(im, v, larg=400):
    x = appliquer(im, v).resize((larg, larg * 3 // 4), Image.LANCZOS)
    return x


def recouvrement(b1, b2):
    ix = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0])); iy = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    inter = ix * iy
    aire = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aire(b1) + aire(b2) - inter)


# --- vues : on écarte les zones presque unies (ciel, fond), illisibles pour l'humain
vues, qui, images = [], [], []
for n in noms:
    k = 0
    while k < N_VUES:
        v = tirer_vue(petites[n]); x = rendu(petites[n], v, 224)
        if np.asarray(x.convert("L"), dtype=np.float32).std() < 22:
            continue
        vues.append(v); qui.append(n); images.append(x); k += 1
Z = plonger(enc, proj, images, device)
S = (Z @ Z.T).numpy()
qui_np = np.array(qui)
famille = {p["nom"]: p["famille"] for p in photos}
print("vues :", len(vues), flush=True)

# --- candidates
pos, neg = [], []
for n in noms:
    idx = np.where(qui_np == n)[0]
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            a, b = idx[i], idx[j]
            pos.append((float(S[a, b]), recouvrement(vues[a]["boite"], vues[b]["boite"]), a, b))
for a in range(len(vues)):
    autres = np.where(qui_np != qui[a])[0]
    for b in autres[np.argsort(-S[a, autres])[:15]]:
        if a < b:
            neg.append((float(S[a, b]), 0.0, a, int(b)))
    for b in rng.sample(list(autres), 3):  # quelques paires quelconques pour le niveau facile
        neg.append((float(S[a, b]), 0.0, a, int(b)))


def niveau_pos(s, r):
    if s >= 0.85 and r > 0.2: return 1
    if r == 0 and SEUIL <= s < 0.85: return 2
    if r == 0 and s < SEUIL: return 3
    return 0


def niveau_neg(s):
    if s < 0.15: return 1
    if 0.3 <= s < SEUIL: return 2
    if s >= SEUIL: return 3
    return 0


def choisir(cands, niv_fn, meme):
    """PAR_CASE paires par niveau ; chaque photo au plus 2 fois par niveau et par type."""
    choix = {1: [], 2: [], 3: []}
    usage = {1: {}, 2: {}, 3: {}}
    rng.shuffle(cands)
    for s, r, a, b in cands:
        niv = niv_fn(s, r) if meme else niv_fn(s)
        if not niv or len(choix[niv]) >= PAR_CASE:
            continue
        u = usage[niv]
        if u.get(qui[a], 0) >= 2 or u.get(qui[b], 0) >= 2:
            continue
        u[qui[a]] = u.get(qui[a], 0) + 1; u[qui[b]] = u.get(qui[b], 0) + 1
        choix[niv].append((s, a, b))
    return choix


cp, cn = choisir(pos, niveau_pos, True), choisir(neg, niveau_neg, False)
os.makedirs(os.path.join(SITE, "paires"), exist_ok=True)
for f in os.listdir(os.path.join(SITE, "paires")):
    os.remove(os.path.join(SITE, "paires", f))
banque, k = [], 0
for meme, choix in ((True, cp), (False, cn)):
    for niv, liste in choix.items():
        for s, a, b in liste:
            for cote, i in (("a", a), ("b", b)):
                rendu(petites[qui[i]], vues[i]).save(os.path.join(SITE, "paires", f"{k}_{cote}.jpg"), quality=80, optimize=True)
            banque.append({"id": k, "niveau": niv, "meme": meme, "a": qui[a], "b": qui[b],
                           "meme_famille": famille[qui[a]] == famille[qui[b]], "simclr": round(s, 3)})
            k += 1
json.dump(banque, open(os.path.join(SITE, "paires.json"), "w"), ensure_ascii=False)
for niv in (1, 2, 3):
    for meme in (True, False):
        l = [p for p in banque if p["niveau"] == niv and p["meme"] == meme]
        print(f"niveau {niv} {'même' if meme else 'diff'} : {len(l)} paires, même famille {sum(p['meme_famille'] for p in l)}")

# --- feuillets : ligne 1 facile, ligne 2 très difficile (SimCLR se trompe), rendus depuis l'origine
def meilleur(liste, cle):
    return max(liste, key=cle)
l1_meme = meilleur([(s, a, b) for s, a, b in cp[1]], lambda t: t[0])
l1_diff = min(cn[1], key=lambda t: t[0])
l2_meme = min(cp[3], key=lambda t: t[0])
l2_diff = max([t for t in cn[3] if famille[qui[t[1]]] != famille[qui[t[2]]]], key=lambda t: t[0])
IMG = os.path.join(SLIDES, "images")
sortie = {"seuil": SEUIL}
for nom, (s, a, b), meme in (("ligne1_meme", l1_meme, True), ("ligne1_diff", l1_diff, False),
                              ("ligne2_meme", l2_meme, True), ("ligne2_diff", l2_diff, False)):
    ims = []
    for cote, i in (("a", a), ("b", b)):
        im = appliquer(Image.open(origine(qui[i])).convert("RGB"), vues[i]); im.thumbnail((900, 900))
        im.save(os.path.join(IMG, f"jeu3_{nom}_{cote}.jpg"), quality=90); ims.append(im)
    za, zb = plonger(enc, proj, ims, device)
    s2 = float(za @ zb)
    sortie[nom] = {"a": [qui[a], vues[a]], "b": [qui[b], vues[b]], "meme_photo": meme, "similarite": round(s2, 3),
                   "verdict_simclr": "même photo" if s2 >= SEUIL else "photos différentes"}
    print(nom, qui[a], qui[b], round(s2, 3), sortie[nom]["verdict_simclr"])
json.dump(sortie, open(os.path.join(SLIDES, "test_simclr", "jeu_v3.json"), "w"), ensure_ascii=False, indent=1)
