// Jeu « même photo ? » : paires tirées de paires.json (outils/generer_paires.py), classées
// en trois niveaux par SimCLR. Le niveau monte avec la série. La meilleure série reste dans le navigateur.
"use strict";

const ia = document.getElementById("a");
const ib = document.getElementById("b");
const bMeme = document.getElementById("meme");
const bDiff = document.getElementById("diff");
const verdict = document.getElementById("verdict");
const score = document.getElementById("score");
const CLE = "meilleure-serie";

let banque = [];
let serie = 0;
let meilleure = 0;
let courante = null;
const recentes = [];

try { meilleure = Number(localStorage.getItem(CLE)) || 0; } catch (e) { /* stockage indisponible */ }

const pioche = (t) => t[Math.floor(Math.random() * t.length)];
const niveau = () => (serie < 3 ? 1 : serie < 8 ? 2 : 3);

function charger(src) {
  return new Promise((ok, ko) => {
    const im = new Image();
    im.onload = () => ok(src);
    im.onerror = ko;
    im.src = src;
  });
}

function afficherScore() {
  score.textContent = `Série : ${serie} · Meilleure série : ${meilleure}`;
}

async function manche() {
  bMeme.disabled = bDiff.disabled = true;
  verdict.textContent = ""; verdict.className = "";
  const meme = Math.random() < 0.5;
  const candidates = banque.filter((p) => p.niveau === niveau() && p.meme === meme && !recentes.includes(p.id));
  const p = pioche(candidates);
  recentes.push(p.id); if (recentes.length > 30) recentes.shift();
  try {
    const [sa, sb] = await Promise.all([charger(`paires/${p.id}_a.jpg`), charger(`paires/${p.id}_b.jpg`)]);
    ia.src = sa; ib.src = sb;
  } catch (e) {
    verdict.textContent = "Image introuvable.";
    return;
  }
  courante = p;
  bMeme.disabled = bDiff.disabled = false;
}

function repondre(choix) {
  if (courante === null) return;
  const juste = choix === courante.meme;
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
    verdict.textContent = courante.meme ? "Raté : c'était la même photo." : "Raté : deux photos différentes.";
    verdict.className = "faux";
  }
  courante = null;
  afficherScore();
  setTimeout(manche, juste ? 700 : 1800);
}

bMeme.addEventListener("click", () => repondre(true));
bDiff.addEventListener("click", () => repondre(false));
afficherScore();
fetch("paires.json")
  .then((r) => r.json())
  .then((b) => { banque = b; manche(); })
  .catch(() => { verdict.textContent = "Chargement impossible."; });
