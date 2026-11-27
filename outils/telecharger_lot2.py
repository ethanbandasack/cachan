"""Second lot de photos du jeu (27 novembre 2026) : trois photos libres par sujet sur Wikimedia Commons.

Les trois photos d'un même sujet forment un groupe de sosies (paires « photos différentes » difficiles).
Sortie : outils/telechargees/<sujet>_<i>.jpg (hors dépôt) et outils/lot2.json (crédits, famille, groupe).
Les photos écartées après relecture visuelle sont marquées "exclu": true dans lot2.json.

Usage (depuis Site/) : python3 -I outils/telecharger_lot2.py
"""
import html, json, os, re, time, urllib.error, urllib.parse, urllib.request

ICI = os.path.dirname(os.path.abspath(__file__))
OK = ("CC0", "Public domain", "CC BY 2.0", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 2.0", "CC BY-SA 3.0", "CC BY-SA 4.0")
EXCLURE = re.compile(r"painting|drawing|illustration|logo|map|poster|stamp|coin|museum|engraving|sketch|diagram|"
                     r"specimen|skull|skeleton|herbarium|lithograph|statue|sculpture|toy|plush|\bart\b", re.I)
# sujet : (requête, famille)
SUJETS = {
    "beagle": ("beagle dog portrait", "chien"), "dalmatien": ("dalmatian dog", "chien"),
    "border_collie": ("border collie dog", "chien"), "chat_noir": ("black cat", "chat"),
    "chat_roux": ("ginger cat", "chat"), "flamant": ("flamingo bird", "oiseau"), "paon": ("peacock bird", "oiseau"),
    "toucan": ("toucan bird", "oiseau"), "manchot": ("penguin", "oiseau"), "girafe": ("giraffe", "savane"),
    "elephant": ("african elephant", "savane"), "lion": ("lion portrait", "savane"), "panda": ("giant panda", "ours"),
    "koala": ("koala", "ours"), "leopard": ("leopard", "felin"), "vache": ("cow in field", "ferme"),
    "mouton": ("sheep", "ferme"), "lapin": ("rabbit", "rongeur"), "ecureuil": ("red squirrel", "rongeur"),
    "papillon": ("butterfly on flower", "insecte"), "coccinelle": ("ladybird beetle", "insecte"),
    "meduse": ("jellyfish", "mer"), "poisson_rouge": ("goldfish", "mer"), "baguette": ("baguette bread", "pain"),
    "sushi": ("sushi", "plat"), "burger": ("hamburger", "plat"), "donut": ("doughnut", "gateau"),
    "cupcake": ("cupcake", "gateau"), "orange": ("orange fruit", "fruit"), "banane": ("bananas", "fruit"),
    "citron": ("lemons", "fruit"), "cerise": ("cherries", "fruit"), "pasteque": ("watermelon slice", "fruit"),
    "brocoli": ("broccoli", "legume"), "tomate": ("tomatoes", "legume"), "guitare": ("acoustic guitar", "instrument"),
    "violon": ("violin", "instrument"), "theiere": ("teapot", "objet"), "tasse": ("cup of coffee", "objet"),
    "parapluie": ("umbrella", "objet"), "bus_rouge": ("red double-decker bus", "vehicule"),
    "moulin": ("windmill", "monument"), "voilier": ("sailboat", "bateau"), "montagne": ("snowy mountain peak", "paysage"),
    "rose": ("red rose flower", "fleur"), "marguerite": ("daisy flower", "fleur"), "lavande": ("lavender field", "fleur"),
    "cactus": ("cactus", "plante"),
}


def api(**p):
    p.update(format="json", action="query")
    req = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(p),
                                 headers={"User-Agent": "photo-licence-check/1.0 (educational script)"})
    for essai in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=30))
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(30 * (essai + 1))
    raise RuntimeError("429 persistant")


def telecharger(url, f):
    req = urllib.request.Request(url, headers={"User-Agent": "photo-licence-check/1.0 (educational script)"})
    for essai in range(4):
        try:
            open(f, "wb").write(urllib.request.urlopen(req, timeout=60).read()); return
        except Exception:
            time.sleep(20 * (essai + 1))
    raise RuntimeError(f"échec {url}")


sortie_json = os.path.join(ICI, "lot2.json")
lot = json.load(open(sortie_json)) if os.path.exists(sortie_json) else {}
os.makedirs(os.path.join(ICI, "telechargees"), exist_ok=True)
for sujet, (requete, famille) in SUJETS.items():
    if any(v["groupe"] == sujet for v in lot.values()):
        continue
    time.sleep(3)
    r = api(generator="search", gsrsearch=f"{requete} filetype:bitmap", gsrnamespace=6, gsrlimit=30,
            prop="imageinfo", iiprop="url|size|extmetadata", iiurlwidth=1200)
    pages = sorted(r.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    k = 0
    for p in pages:
        ii = p["imageinfo"][0]; m = ii.get("extmetadata", {})
        lic = m.get("LicenseShortName", {}).get("value", "")
        if lic not in OK or ii["width"] < 900 or ii["height"] < 600 or not p["title"].lower().endswith((".jpg", ".jpeg")) \
                or EXCLURE.search(p["title"]) or ii["width"] > 2.2 * ii["height"] or ii["height"] > 1.6 * ii["width"]:
            continue
        nom = f"{sujet}_{k}"
        telecharger(ii.get("thumburl", ii["url"]), os.path.join(ICI, "telechargees", f"{nom}.jpg"))
        lot[nom] = {"groupe": sujet, "famille": famille, "titre": p["title"].removeprefix("File:"), "licence": lic,
                    "auteur": html.unescape(re.sub(r"<[^>]+>", "", m.get("Artist", {}).get("value", ""))).strip(),
                    "page": ii["descriptionurl"], "exclu": False}
        k += 1; time.sleep(2)
        if k == 3:
            break
    json.dump(lot, open(sortie_json, "w"), ensure_ascii=False, indent=1)
    print(sujet, k, flush=True)
print(len(lot), "photos")
