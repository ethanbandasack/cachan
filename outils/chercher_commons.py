"""Cherche des photos sous licence libre sur Wikimedia Commons (une par requête, la plus utilisée).
Usage : python chercher_commons.py sortie.json "requete1" "requete2" ..."""
import json, os, sys, time, urllib.error, urllib.parse, urllib.request
OK = ("CC0", "Public domain", "CC BY 2.0", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 2.0", "CC BY-SA 3.0", "CC BY-SA 4.0")
def api(**p):
    p.update(format="json", action="query")
    req = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(p),
                                 headers={"User-Agent": "photo-licence-check/1.0 (educational script)"})
    for essai in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=30))
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            time.sleep(30 * (essai + 1))
    raise RuntimeError("429 persistant")
out = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else {}
for q in sys.argv[2:]:
    if q in out: continue
    time.sleep(4)
    r = api(generator="search", gsrsearch=f"{q} filetype:bitmap", gsrnamespace=6, gsrlimit=15,
            prop="imageinfo", iiprop="url|size|extmetadata", iiurlwidth=1200)
    cands = []
    for p in r.get("query", {}).get("pages", {}).values():
        ii = p["imageinfo"][0]; m = ii.get("extmetadata", {})
        lic = m.get("LicenseShortName", {}).get("value", "")
        if lic not in OK or ii["width"] < 900 or ii["height"] < 600 or not p["title"].lower().endswith((".jpg", ".jpeg")):
            continue
        cands.append({"titre": p["title"], "licence": lic, "auteur": m.get("Artist", {}).get("value", ""),
                      "page": ii["descriptionurl"], "url": ii.get("thumburl", ii["url"]), "index": p.get("index", 99)})
    cands.sort(key=lambda c: c["index"])
    out[q] = cands[:4]
    json.dump(out, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
    print(q, [c["titre"][5:60] for c in cands[:4]], flush=True)
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
