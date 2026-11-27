"""Banque de paires du jeu « même photo ? » (site et feuillets), jugées par SimCLR.

Principe : la catégorie ne doit pas trahir la réponse.
- « Même photo » : deux recadrages de la même photo, retouchés indépendamment ; au niveau 1, ils ne se
  recouvrent qu'en partie (indice de Jaccard de 0,15 à 0,45) ; aux niveaux 2 et 3, pas du tout.
- « Photos différentes » : niveau 1, deux photos de catégories différentes ; niveau 2, même catégorie
  ou photos que SimCLR juge semblables ; niveau 3, deux photos sosies (même sujet, prise de vue
  proche : deux berlines blanches, deux fraises du même photographe), donc ni la catégorie ni
  l'aspect général ne trahissent la réponse.
Niveau d'une paire (1 facile à 3 très difficile) : d'après deux modèles contrastifs, SimCLR (ResNet-50,
seuil 0,54) et MoCo v3 (ViT-B/16, seuil de moco.json), calibrés dans Slides/test_simclr/RESULTATS.md.
Niveau 3 et paire 2 des feuillets : les deux modèles se trompent.
Les retouches des paires difficiles sont variées (style de chaque vue : naturelle, couleurs, gris,
floue, solarisée) et réparties de la même façon entre « même photo » et « photos différentes » :
l'aspect des retouches ne doit pas trahir la réponse.

Sorties :
- site : paires/<id>_{a,b}.jpg (400 x 300) et paires.json ;
- feuillets : Feuillet/images/vNN_*.jpg et Feuillet/versions.json (verdicts des deux modèles sur les
  images imprimées) ; diapositives 13 et 16 : version 1, copiée dans Slides/images/jeu3_*.jpg.

Usage (depuis Site/) : uv run --with torch --with torchvision --with timm --with pillow --with numpy python outils/generer_paires.py <ckpt SimCLR> <ckpt MoCo v3>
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
from moco import charger_moco, plonger_moco  # noqa: E402

SEUIL = json.load(open(os.path.join(SLIDES, "test_simclr", "calibration.json")))["seuil"]
N_VUES = 40
PAR_CASE = 40  # paires par niveau et par type
device = "mps" if torch.backends.mps.is_available() else "cpu"
enc, proj = charger(sys.argv[1], device)
enc_m, tete_m = charger_moco(sys.argv[2], device)
SEUIL_M = json.load(open(os.path.join(SLIDES, "test_simclr", "moco.json")))["seuil"]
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
Zm = plonger_moco(enc_m, tete_m, images, device)
M = (Zm @ Zm.T).numpy()


def style(i):
    v = vues[i]
    if v["solarisation"]: return "solarisée"
    if v["gris"]: return "gris"
    if v["flou"]: return "floue"
    c = v.get("couleur")
    if c and (abs(c[3]) > 0.06 or abs(c[2] - 1) > 0.5 or abs(c[0] - 1) > 0.25 or abs(c[1] - 1) > 0.25): return "couleurs"
    return "naturelle"


def cle_style(a, b):
    return tuple(sorted((style(a), style(b))))


def trompe(a, b, meme):
    """Les deux modèles se trompent sur la paire."""
    if meme:
        return S[a, b] < SEUIL and M[a, b] < SEUIL_M
    return S[a, b] >= SEUIL and M[a, b] >= SEUIL_M
qui_np = np.array(qui)
famille = {p["nom"]: p["famille"] for p in photos}
# sosies : photos d'un même sujet, de prise de vue proche ; pour un humain, la catégorie ne dit rien
SOSIES = [{"chien", "golden_0", "golden_1"}, {"labrador_0", "labrador_1"}, {"chat", "siamois_0", "siamois_1"},
          {"tigre_chat_0", "tigre_chat_1"}, {"renard", "renard2_0", "renard2_1"}, {"ara", "ara2_0", "ara2_1"},
          {"croissant", "croissant2_0", "croissant2_1"}, {"pain_choc_0", "pain_choc_1"}, {"pizza", "pizza2_0", "pizza2_1"},
          {"voiture1", "berline_0", "berline_1"}, {"chevaux", "cheval_0"}, {"zebre_0", "zebre_1"}, {"tigre_0", "tigre_1"},
          {"hibou_0", "hibou_1"}, {"eiffel_0", "eiffel_1"}, {"phare_0", "phare_1"}, {"tournesol_0", "tournesol_1"},
          {"tulipes_0", "tulipes_1"}, {"fraise_0", "fraise_1"}, {"pomme_0", "pomme_1"}, {"velo_0", "velo_1"},
          {"macarons_0", "macarons_1"}]
# second lot : les photos d'un même sujet (champ « groupe ») sont sosies
_groupes = {}
for p_ in photos:
    if "groupe" in p_:
        _groupes.setdefault(p_["groupe"], set()).add(p_["nom"])
SOSIES += [g for g in _groupes.values() if len(g) > 1]
def sosies(x, y):
    return x != y and any(x in g and y in g for g in SOSIES)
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
for g in SOSIES:  # toutes les paires de vues de photos sosies qui trompent les deux modèles
    for x in g:
        for y in g:
            if x < y:
                ia, ib = np.where(qui_np == x)[0], np.where(qui_np == y)[0]
                ok = (S[np.ix_(ia, ib)] >= SEUIL) & (M[np.ix_(ia, ib)] >= SEUIL_M)
                for i, j in zip(*np.where(ok)):
                    neg.append((float(S[ia[i], ib[j]]), 0.0, int(ia[i]), int(ib[j])))


def niveau_pos(s, r, a, b):
    # recouvrement partiel seulement : deux cadrages visiblement différents
    if s >= 0.8 and 0.15 < r < 0.45: return 1
    if r == 0 and trompe(a, b, True): return 3
    if r == 0 and SEUIL <= s < 0.85: return 2
    return 0


def niveau_neg(s, a, b):
    if s < 0.15 and famille[qui[a]] != famille[qui[b]]: return 1
    if sosies(qui[a], qui[b]) and trompe(a, b, False): return 3
    if (famille[qui[a]] == famille[qui[b]] and s >= 0.3) or s >= SEUIL: return 2
    return 0


def choisir(cands, niv_fn, meme):
    """PAR_CASE paires par niveau ; chaque photo au plus 2 fois par niveau et par type."""
    choix = {1: [], 2: [], 3: []}
    usage = {1: {}, 2: {}, 3: {}}
    styles = {}
    rng.shuffle(cands)
    for s, r, a, b in cands:
        niv = niv_fn(s, r, a, b) if meme else niv_fn(s, a, b)
        if not niv or len(choix[niv]) >= PAR_CASE:
            continue
        u = usage[niv]
        if u.get(qui[a], 0) >= 2 or u.get(qui[b], 0) >= 2:
            continue
        if niv == 3:  # au plus 5 paires par combinaison de styles, au plus la moitié en styles identiques
            k = cle_style(a, b)
            if styles.get(k, 0) >= 5 or (k[0] == k[1] and sum(n for kk, n in styles.items() if kk[0] == kk[1]) >= PAR_CASE // 2):
                continue
            styles[k] = styles.get(k, 0) + 1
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
                           "meme_famille": famille[qui[a]] == famille[qui[b]], "simclr": round(s, 3),
                           "moco": round(float(M[a, b]), 3), "styles": list(cle_style(a, b))})
            k += 1
json.dump(banque, open(os.path.join(SITE, "paires.json"), "w"), ensure_ascii=False)
for niv in (1, 2, 3):
    for meme in (True, False):
        l = [p for p in banque if p["niveau"] == niv and p["meme"] == meme]
        print(f"niveau {niv} {'même' if meme else 'diff'} : {len(l)} paires, même famille {sum(p['meme_famille'] for p in l)}")

# --- paires 1 de la version 1 (diapositive 13)
l1_meme = max(cp[1], key=lambda t: t[0])
l1_diff = min(cn[1], key=lambda t: t[0])

# --- 20 versions des feuillets (une version = une page A4 = les quatre combinaisons de symboles).
# Version 1 = paires ci-dessus (celles des diapositives). Chaque version : quatre paires, photos toutes
# différentes ; une photo sert au plus 3 fois sur l'ensemble ; les paires « différentes » de la ligne 2
# sont prises de catégories différentes tant que possible.
N_VERSIONS, PLAFOND = 20, 3
def douce(i):
    """Vue sans gris, solarisation ni flou, couleurs proches de l'original : pour la ligne 1, facile."""
    v = vues[i]
    if v["gris"] or v["solarisation"] or v["flou"]:
        return False
    c = v.get("couleur")
    return c is None or (0.8 <= c[0] <= 1.2 and 0.8 <= c[1] <= 1.2 and 0.7 <= c[2] <= 1.3 and abs(c[3]) <= 0.04)
DOUCES = np.where([douce(i) for i in range(len(vues))])[0]
cand = {
    "l1m": sorted([(s, a, b) for s, r, a, b in pos if s >= 0.8 and 0.15 < r < 0.45 and douce(a) and douce(b)], key=lambda t: -t[0]),
    # paires faciles : toutes les vues douces de familles différentes, pas seulement les candidates du site
    "l1d": sorted([(float(S[a, b]), int(a), int(b)) for a, b in
                   ((a, b) for a in DOUCES for b in DOUCES if a < b)
                   if S[a, b] < 0.15 and famille[qui[a]] != famille[qui[b]]], key=lambda t: t[0]),
    # paires 2 : les deux modèles se trompent ; ordre aléatoire pour varier les retouches
    "l2m": [(s, a, b) for s, r, a, b in pos if r == 0 and trompe(a, b, True)],
    "l2d": [(s, a, b) for s, r, a, b in neg if sosies(qui[a], qui[b]) and trompe(a, b, False)],
}
rng.shuffle(cand["l2m"]); rng.shuffle(cand["l2d"])
versions = [{"l1m": l1_meme, "l1d": l1_diff}]
usage, deja = {}, {k: set() for k in cand}
def noter(cle, t):
    for i in (t[1], t[2]):
        usage[qui[i]] = usage.get(qui[i], 0) + (1 if t[1] != t[2] or i == t[1] else 0)
    deja[cle].add(frozenset((qui[t[1]], qui[t[2]])))
for v in versions:
    for cle, t in v.items():
        noter(cle, t)
styles_f = {"l2m": {}, "l2d": {}}
def style_ok(cle, t, plafond_style):
    """Paires 2 : au plus plafond_style versions par combinaison de styles, au plus la moitié en styles identiques."""
    if cle not in styles_f:
        return True
    k, d = cle_style(t[1], t[2]), styles_f[cle]
    return d.get(k, 0) < plafond_style and not (k[0] == k[1] and sum(n for kk, n in d.items() if kk[0] == kk[1]) >= N_VERSIONS // 2)
# repli quand les sosies sont épuisés : photos de même catégorie qui trompent aussi les deux modèles
cand_bis = {"l2d": [(s, a, b) for s, r, a, b in neg if famille[qui[a]] == famille[qui[b]]
                    and not sosies(qui[a], qui[b]) and trompe(a, b, False)]}
rng.shuffle(cand_bis["l2d"])
# étapes : stricte, puis styles moins plafonnés, puis repli et une utilisation de plus par photo
ETAPES = [(3, PLAFOND, False), (5, PLAFOND, False), (5, PLAFOND + 1, True)]
def rendu_hr(i):
    im = appliquer(Image.open(origine(qui[i])).convert("RGB"), vues[i]); im.thumbnail((700, 700))
    return im
def trompe_hr(cle, t):
    """Paires 2 : vérifie sur les images imprimées (700 px) que les deux modèles se trompent encore."""
    if cle not in ("l2m", "l2d"):
        return True
    ims = [rendu_hr(t[1]), rendu_hr(t[2])]
    za, zb = plonger(enc, proj, ims, device); ma, mb = plonger_moco(enc_m, tete_m, ims, device)
    s2, m2 = float(za @ zb), float(ma @ mb)
    return (s2 < SEUIL and m2 < SEUIL_M) if cle == "l2m" else (s2 >= SEUIL and m2 >= SEUIL_M)
rejetees = set()
n_v = 0
while n_v < N_VERSIONS:
    v = versions[n_v] if n_v < len(versions) else {}
    pris = {qui[i] for t in v.values() for i in (t[1], t[2])}
    for cle in ("l2d", "l2m", "l1d", "l1m"):
        if cle in v:
            continue
        for plafond_style, plafond, repli in ETAPES:
            for t in cand[cle] + (cand_bis.get(cle, []) if repli else []):
                ph = {qui[t[1]], qui[t[2]]}
                if ph & pris or any(usage.get(p, 0) >= plafond for p in ph) or frozenset(ph) in deja[cle] \
                        or not style_ok(cle, t, plafond_style) or (t[1], t[2]) in rejetees:
                    continue
                if not trompe_hr(cle, t):
                    rejetees.add((t[1], t[2])); continue
                v[cle] = t; pris |= ph; noter(cle, t)
                if cle in styles_f:
                    k = cle_style(t[1], t[2]); styles_f[cle][k] = styles_f[cle].get(k, 0) + 1
                break
            if cle in v:
                break
        assert cle in v, f"plus de candidate pour {cle}, version {n_v + 1}"
    if n_v < len(versions):
        versions[n_v] = v
    else:
        versions.append(v)
    n_v += 1
DOS = os.path.join(SITE, "..", "Feuillet", "images")
os.makedirs(DOS, exist_ok=True)
bilan = []
for n, v in enumerate(versions, 1):
    ent = {"version": n}
    for cle, (s, a, b) in v.items():
        ims = []
        for cote, i in (("a", a), ("b", b)):
            im = appliquer(Image.open(origine(qui[i])).convert("RGB"), vues[i]); im.thumbnail((700, 700))
            im.save(os.path.join(DOS, f"v{n:02d}_{cle}_{cote}.jpg"), quality=85); ims.append(im)
        za, zb = plonger(enc, proj, ims, device)
        ma, mb = plonger_moco(enc_m, tete_m, ims, device)
        s2, m2 = float(za @ zb), float(ma @ mb)
        ent[cle] = {"a": qui[a], "b": qui[b], "styles": list(cle_style(a, b)), "similarite": round(s2, 3),
                    "verdict_simclr": "même photo" if s2 >= SEUIL else "photos différentes",
                    "moco": round(m2, 3), "verdict_moco": "même photo" if m2 >= SEUIL_M else "photos différentes"}
        if n == 1:  # version 1 = diapositives 13 et 16
            nom = {"l1m": "ligne1_meme", "l1d": "ligne1_diff", "l2m": "ligne2_meme", "l2d": "ligne2_diff"}[cle]
            for cote, im in zip("ab", ims):
                im.save(os.path.join(SLIDES, "images", f"jeu3_{nom}_{cote}.jpg"), quality=90)
    bilan.append(ent)
json.dump(bilan, open(os.path.join(SITE, "..", "Feuillet", "versions.json"), "w"), ensure_ascii=False, indent=1)
juste = {"l1m": "même photo", "l1d": "photos différentes", "l2m": "même photo", "l2d": "photos différentes"}
for cle in juste:
    ok = sum(e[cle]["verdict_simclr"] == juste[cle] for e in bilan)
    okm = sum(e[cle]["verdict_moco"] == juste[cle] for e in bilan)
    print(cle, f"SimCLR juste {ok}/{len(bilan)}, MoCo v3 juste {okm}/{len(bilan)}, styles :",
          sorted({tuple(e[cle]["styles"]) for e in bilan}))
