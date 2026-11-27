// Jeu « même photo ? » : deux vues transformées (recadrage, miroir, couleurs, flou, gris,
// solarisation) de la même photo ou de deux photos de la même famille. Les transformations
// se durcissent avec la série en cours. La meilleure série reste dans le navigateur.
"use strict";

const ca = document.getElementById("a");
const cb = document.getElementById("b");
const bMeme = document.getElementById("meme");
const bDiff = document.getElementById("diff");
const verdict = document.getElementById("verdict");
const score = document.getElementById("score");
const CLE = "meilleure-serie";

let photos = [];
let serie = 0;
let meilleure = 0;
let reponse = null;
const cache = new Map();
const recentes = [];

try { meilleure = Number(localStorage.getItem(CLE)) || 0; } catch (e) { /* stockage indisponible */ }

const hasard = (a, b) => a + Math.random() * (b - a);
const pioche = (t) => t[Math.floor(Math.random() * t.length)];

function charger(nom) {
  if (!cache.has(nom)) {
    cache.set(nom, new Promise((ok, ko) => {
      const im = new Image();
      im.onload = () => ok(im);
      im.onerror = ko;
      im.src = `photos/${nom}.jpg`;
    }));
  }
  return cache.get(nom);
}

function vue(canvas, im, niveau) {
  const W = canvas.width, H = canvas.height, ctx = canvas.getContext("2d");
  // recadrage au format 4:3 couvrant une part aléatoire de la photo
  const part = hasard(0.75 - 0.5 * niveau, 1);
  let cw = Math.sqrt(part * im.width * im.height * 4 / 3), ch = cw * 3 / 4;
  if (cw > im.width) { cw = im.width; ch = cw * 3 / 4; }
  if (ch > im.height) { ch = im.height; cw = ch * 4 / 3; }
  const x = hasard(0, im.width - cw), y = hasard(0, im.height - ch);

  ctx.save();
  ctx.clearRect(0, 0, W, H);
  if (Math.random() < 0.5) { ctx.translate(W, 0); ctx.scale(-1, 1); }
  if (Math.random() < 0.1 + 0.3 * niveau) {
    // flou : passage par une petite image
    const f = 1 / hasard(3, 3 + 5 * niveau), p = document.createElement("canvas");
    p.width = Math.max(1, Math.round(W * f)); p.height = Math.max(1, Math.round(H * f));
    p.getContext("2d").drawImage(im, x, y, cw, ch, 0, 0, p.width, p.height);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(p, 0, 0, W, H);
  } else {
    ctx.drawImage(im, x, y, cw, ch, 0, 0, W, H);
  }
  ctx.restore();

  // couleurs
  const j = 0.15 + 0.45 * niveau;
  const lum = hasard(1 - j, 1 + j), con = hasard(1 - j, 1 + j), sat = hasard(1 - j, 1 + j);
  const t = hasard(-1, 1) * j * Math.PI / 2, c = Math.cos(t), s = Math.sin(t);
  const m = [
    0.213 + c * 0.787 - s * 0.213, 0.715 - c * 0.715 - s * 0.715, 0.072 - c * 0.072 + s * 0.928,
    0.213 - c * 0.213 + s * 0.143, 0.715 + c * 0.285 + s * 0.140, 0.072 - c * 0.072 - s * 0.283,
    0.213 - c * 0.213 - s * 0.787, 0.715 - c * 0.715 + s * 0.715, 0.072 + c * 0.928 + s * 0.072,
  ];
  const gris = Math.random() < 0.1 + 0.2 * niveau;
  const solar = Math.random() < 0.35 * niveau;
  const img = ctx.getImageData(0, 0, W, H), d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    let r = d[i], g = d[i + 1], b = d[i + 2];
    const r2 = m[0] * r + m[1] * g + m[2] * b, g2 = m[3] * r + m[4] * g + m[5] * b, b2 = m[6] * r + m[7] * g + m[8] * b;
    const l = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2;
    const px = gris ? [l, l, l] : [l + (r2 - l) * sat, l + (g2 - l) * sat, l + (b2 - l) * sat];
    for (let k = 0; k < 3; k++) {
      let v = ((px[k] * lum) - 128) * con + 128;
      v = v < 0 ? 0 : v > 255 ? 255 : v;
      if (solar && v > 128) v = 255 - v;
      d[i + k] = v;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function afficherScore() {
  score.textContent = `Série : ${serie} · Meilleure série : ${meilleure}`;
}

async function manche() {
  bMeme.disabled = bDiff.disabled = true;
  verdict.textContent = ""; verdict.className = "";
  const niveau = Math.min(1, serie / 12);
  const libres = photos.filter((p) => !recentes.includes(p.nom));
  const p1 = pioche(libres.length ? libres : photos);
  const meme = Math.random() < 0.5;
  let p2 = p1;
  if (!meme) {
    const voisines = photos.filter((p) => p.famille === p1.famille && p.nom !== p1.nom);
    p2 = pioche(voisines.length ? voisines : photos.filter((p) => p.nom !== p1.nom));
  }
  recentes.push(p1.nom); if (recentes.length > 8) recentes.shift();
  try {
    const [i1, i2] = await Promise.all([charger(p1.nom), charger(p2.nom)]);
    const [ga, gb] = Math.random() < 0.5 ? [i1, i2] : [i2, i1];
    vue(ca, ga, niveau);
    vue(cb, gb, niveau);
  } catch (e) {
    verdict.textContent = "Image introuvable.";
    return;
  }
  reponse = meme;
  bMeme.disabled = bDiff.disabled = false;
}

function repondre(choix) {
  if (reponse === null) return;
  const juste = choix === reponse;
  bMeme.disabled = bDiff.disabled = true;
  if (juste) {
    serie += 1;
    if (serie > meilleure) {
      meilleure = serie;
      try { localStorage.setItem(CLE, String(meilleure)); } catch (e) { /* stockage indisponible */ }
    }
    verdict.textContent = "Juste.";
    verdict.className = "bon";
  } else {
    serie = 0;
    verdict.textContent = reponse ? "Raté : c'était la même photo." : "Raté : deux photos différentes.";
    verdict.className = "faux";
  }
  reponse = null;
  afficherScore();
  setTimeout(manche, juste ? 700 : 1800);
}

bMeme.addEventListener("click", () => repondre(true));
bDiff.addEventListener("click", () => repondre(false));
afficherScore();
fetch("photos.json")
  .then((r) => r.json())
  .then((p) => { photos = p; manche(); })
  .catch(() => { verdict.textContent = "Chargement impossible."; });
