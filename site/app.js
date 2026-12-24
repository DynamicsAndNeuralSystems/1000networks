"use strict";
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches;
const S = { index: null, meta: [], byId: new Map(), fam: new Map(), cls: new Map(), embed: null, list: null };
const LETTERS = "ABCDEFGHIJKL";

// ---------- colour: 12 hues in OKLCH, stepped by 5/12 of a turn so that neighbouring classes differ ----------
function oklch(L, C, h) {
  const a = C * Math.cos(h * Math.PI / 180), b = C * Math.sin(h * Math.PI / 180);
  const l = (L + .3963377774 * a + .2158037573 * b) ** 3, m = (L - .1055613458 * a - .0638541728 * b) ** 3, s = (L - .0894841775 * a - 1.291485548 * b) ** 3;
  const f = x => { x = Math.max(0, Math.min(1, x)); return Math.round(255 * (x <= .0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - .055)); };
  return `rgb(${f(4.0767416621 * l - 3.3077115913 * m + .2309699292 * s)},${f(-1.2684380046 * l + 2.6097574011 * m - .3413193965 * s)},${f(-.0041960863 * l - .7034186147 * m + 1.707614701 * s)})`;
}
const hue = c => (25 + LETTERS.indexOf(c) * 150) % 360 + (LETTERS.indexOf(c) >= 12 ? 15 : 0);
const cv = (c, d = dark()) => { const h = hue(c); return d ? { bg: oklch(.25, .03, h), soft: oklch(.37, .07, h), ink: oklch(.84, .1, h), dot: oklch(.74, .13, h) } : { bg: oklch(.965, .028, h), soft: oklch(.89, .07, h), ink: oklch(.47, .12, h), dot: oklch(.68, .14, h) }; };
(() => {
  const rule = d => [...LETTERS].map(c => { const k = cv(c, d); return `.k-${c}{--cbg:${k.bg};--csoft:${k.soft};--cink:${k.ink};--cdot:${k.dot}}`; }).join("");
  document.head.appendChild(Object.assign(document.createElement("style"), { textContent: rule(false) + `@media (prefers-color-scheme:dark){${rule(true)}}` }));
})();

// ---------- the garden: one plant per class, as the time-series site has its animals ----------
const PLANT = {
  A: ["dandelion", "Its seeds land anywhere."],
  B: ["ivy", "New leaves come out where there are leaves already."],
  C: ["water lily", "A frog can reach the next pad, but not cross the pond in one jump."],
  D: ["pineapple", "Every eye has its place, and all have the same neighbours."],
  E: ["grape", "Close within the bunch, apart from the next one."],
  F: ["fern", "Each frond is a small fern."],
  G: ["Venus flytrap", "Easy to get in. There is no way back."],
  H: ["pumpkin", "Some weigh more than the rest of the patch together."],
  I: ["sunflower", "It follows something else all day, and its face records where that went."],
  J: ["clover", "Never found alone."],
  K: ["mushroom", "The part you see is small. The network is underground."],
  L: ["bouquet", "Cut from other plants and tied together."],
};
const GLYPH = {"A": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M22 45C23 38 22 32 21 24\"/><path d=\"M21 20L8.8 24.4\"/><circle cx=\"8.8\" cy=\"24.4\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21 20L8.2 17.5\"/><circle cx=\"8.2\" cy=\"17.5\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21 20L11.3 11.3\"/><circle cx=\"11.3\" cy=\"11.3\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21 20L17.2 7.6\"/><circle cx=\"17.2\" cy=\"7.6\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21 20L24.1 7.4\"/><circle cx=\"24.1\" cy=\"7.4\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21 20L30.2 10.8\"/><circle cx=\"30.2\" cy=\"10.8\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21 20L33.6 16.9\"/><circle cx=\"33.6\" cy=\"16.9\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21 20L33.4 23.8\"/><circle cx=\"33.4\" cy=\"23.8\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"21.0\" cy=\"20.0\" r=\"3\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"42.0\" cy=\"12.0\" r=\"2\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"40.0\" cy=\"27.0\" r=\"2\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M42 12L38 17M40 27L36 30\" stroke-width=\"1.8\"/></svg>", "B": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M8 45C10 33 24 37 24 27C24 17 34 19 37 6\"/><path d=\"M11 37L5 29\"/><circle cx=\"5.0\" cy=\"29.0\" r=\"3.4\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M20 34L27 41\"/><circle cx=\"27.0\" cy=\"41.0\" r=\"3.4\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M24 26L15 21\"/><circle cx=\"15.0\" cy=\"21.0\" r=\"3.2\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M26 21.5L35 27\"/><circle cx=\"35.0\" cy=\"27.0\" r=\"3.2\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M31 17L22 11\"/><circle cx=\"22.0\" cy=\"11.0\" r=\"2.8\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M35 12.5L43 15\"/><circle cx=\"43.0\" cy=\"15.0\" r=\"2.6\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"37.0\" cy=\"5.0\" r=\"2.3\" fill=\"currentColor\" stroke=\"none\"/></svg>", "C": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M14 17L21.7 11.4A9.5 9.5 0 1 1 15.0 7.6Z\"/><path d=\"M35 14L29.6 8.8A7.5 7.5 0 1 1 27.5 14.5Z\"/><path d=\"M29 34L36.6 41.3A10.5 10.5 0 1 1 39.5 33.3Z\"/><path d=\"M9 38L14.5 38.4A5.5 5.5 0 1 1 13.0 34.2Z\"/><path d=\"M24.5 13L26.5 13.2M19 25.5L22 28M16 37L17 36.7\"/></svg>", "D": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M24 17C34 17 37 24 37 31C37 39 32 45 24 45C16 45 11 39 11 31C11 24 14 17 24 17Z\"/><path d=\"M24 16C23 11 20 8 16 6M24 16C24 10 24 7 24 3M24 16C25 11 28 8 32 6\"/><path d=\"M15 21L33 41M12 29L25 45M23 17L37 32M33 21L15 41M36 29L23 45M25 17L11 32\" stroke-width=\"1.7\"/></svg>", "E": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M24 14C24 9 27 5 32 4\"/><path d=\"M24 9C18 3 12 6 11 11C17 13 21 12 24 9Z\"/><circle cx=\"14.0\" cy=\"20.0\" r=\"4.6\"/><circle cx=\"24.0\" cy=\"20.0\" r=\"4.6\"/><circle cx=\"34.0\" cy=\"20.0\" r=\"4.6\"/><circle cx=\"19.0\" cy=\"29.0\" r=\"4.6\"/><circle cx=\"29.0\" cy=\"29.0\" r=\"4.6\"/><circle cx=\"24.0\" cy=\"38.0\" r=\"4.6\"/></svg>", "F": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M24 46V5\"/><path d=\"M24 38L7.0 29.2\"/><circle cx=\"7.0\" cy=\"29.2\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M16.9 34.3L15.3 29.7M16.9 34.3L12.3 35.7\" stroke-width=\"1.6\"/><path d=\"M11.8 31.6L10.2 27.0M11.8 31.6L7.2 33.0\" stroke-width=\"1.6\"/><path d=\"M24 38L41.0 29.2\"/><circle cx=\"41.0\" cy=\"29.2\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M31.1 34.3L32.7 29.7M31.1 34.3L35.7 35.7\" stroke-width=\"1.6\"/><path d=\"M36.2 31.6L37.8 27.0M36.2 31.6L40.8 33.0\" stroke-width=\"1.6\"/><path d=\"M24 29L10.0 21.7\"/><circle cx=\"10.0\" cy=\"21.7\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M18.1 25.9L16.8 22.2M18.1 25.9L14.3 27.1\" stroke-width=\"1.6\"/><path d=\"M13.9 23.8L12.6 20.0M13.9 23.8L10.1 24.9\" stroke-width=\"1.6\"/><path d=\"M24 29L38.0 21.7\"/><circle cx=\"38.0\" cy=\"21.7\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M29.9 25.9L31.2 22.2M29.9 25.9L33.7 27.1\" stroke-width=\"1.6\"/><path d=\"M34.1 23.8L35.4 20.0M34.1 23.8L37.9 24.9\" stroke-width=\"1.6\"/><path d=\"M24 20.5L13.5 15.0\"/><circle cx=\"13.5\" cy=\"15.0\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M19.6 18.2L18.6 15.4M19.6 18.2L16.8 19.1\" stroke-width=\"1.6\"/><path d=\"M16.4 16.6L15.4 13.7M16.4 16.6L13.6 17.4\" stroke-width=\"1.6\"/><path d=\"M24 20.5L34.5 15.0\"/><circle cx=\"34.5\" cy=\"15.0\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M28.4 18.2L29.4 15.4M28.4 18.2L31.2 19.1\" stroke-width=\"1.6\"/><path d=\"M31.6 16.6L32.6 13.7M31.6 16.6L34.4 17.4\" stroke-width=\"1.6\"/><path d=\"M24 13L17.5 9.6\"/><circle cx=\"17.5\" cy=\"9.6\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M21.3 11.6L20.7 9.8M21.3 11.6L19.5 12.1\" stroke-width=\"1.6\"/><path d=\"M19.3 10.6L18.7 8.8M19.3 10.6L17.6 11.1\" stroke-width=\"1.6\"/><path d=\"M24 13L30.5 9.6\"/><circle cx=\"30.5\" cy=\"9.6\" r=\"1.9\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M26.7 11.6L27.3 9.8M26.7 11.6L28.5 12.1\" stroke-width=\"1.6\"/><path d=\"M28.7 10.6L29.3 8.8M28.7 10.6L30.4 11.1\" stroke-width=\"1.6\"/><circle cx=\"24.0\" cy=\"5.0\" r=\"2\" fill=\"currentColor\" stroke=\"none\"/></svg>", "G": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M24 31C12 32 4 25 4 14C14 13 23 20 24 31C25 20 34 13 44 14C44 25 36 32 24 31\"/><path d=\"M9 13.5L8 7.5M14 15.5L14.5 9M18.5 19L20.5 13.5M39 13.5L40 7.5M34 15.5L33.5 9M29.5 19L27.5 13.5\" stroke-width=\"2\"/><path d=\"M24 31C24 37 24 41 24 46M24 41C19 42 15 40 12 36M24 43C29 44 33 42 36 38\"/><path d=\"M24 2V9M21 6.4L24 9.4L27 6.4\" stroke-width=\"2\"/></svg>", "H": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M24 16C36 12 45 20 45 29C45 38 37 44 24 42C11 44 3 38 3 29C3 20 12 12 24 16Z\"/><path d=\"M24 16C17 22 17 36 24 42M24 16C31 22 31 36 24 42M15 15.5C9 22 9 36 15 42.5M33 15.5C39 22 39 36 33 42.5\" stroke-width=\"1.9\"/><path d=\"M24 16C24 11 26 8 31 7\" stroke-width=\"3.4\"/></svg>", "I": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><circle cx=\"27.0\" cy=\"18.0\" r=\"6\"/><path d=\"M36.0 18.0L41.2 18.0\" stroke-width=\"4.2\"/><path d=\"M33.9 23.8L37.9 27.1\" stroke-width=\"4.2\"/><path d=\"M28.6 26.9L29.5 32.0\" stroke-width=\"4.2\"/><path d=\"M22.5 25.8L19.9 30.3\" stroke-width=\"4.2\"/><path d=\"M18.5 21.1L13.7 22.9\" stroke-width=\"4.2\"/><path d=\"M18.5 14.9L13.7 13.1\" stroke-width=\"4.2\"/><path d=\"M22.5 10.2L19.9 5.7\" stroke-width=\"4.2\"/><path d=\"M28.6 9.1L29.5 4.0\" stroke-width=\"4.2\"/><path d=\"M33.9 12.2L37.9 8.9\" stroke-width=\"4.2\"/><path d=\"M25 32C23 37 22 41 22 46M22.5 41C17 41 13 38 11 33C17 32 21 35 22.5 41\"/><circle cx=\"25.0\" cy=\"17.0\" r=\"1.1\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"29.0\" cy=\"17.0\" r=\"1.1\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"27.0\" cy=\"20.0\" r=\"1.1\" fill=\"currentColor\" stroke=\"none\"/></svg>", "J": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><g transform=\"translate(24 22) rotate(0)\"><path d=\"M0 0C-9 -3 -10 -12 -5 -13.5C-2.5 -14 -.6 -12.6 0 -10.5C.6 -12.6 2.5 -14 5 -13.5C10 -12 9 -3 0 0Z\"/></g><g transform=\"translate(24 22) rotate(122)\"><path d=\"M0 0C-9 -3 -10 -12 -5 -13.5C-2.5 -14 -.6 -12.6 0 -10.5C.6 -12.6 2.5 -14 5 -13.5C10 -12 9 -3 0 0Z\"/></g><g transform=\"translate(24 22) rotate(-122)\"><path d=\"M0 0C-9 -3 -10 -12 -5 -13.5C-2.5 -14 -.6 -12.6 0 -10.5C.6 -12.6 2.5 -14 5 -13.5C10 -12 9 -3 0 0Z\"/></g><path d=\"M24 23C24 33 27 39 31 45\"/></svg>", "K": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M8 21C8 10 15 4 24 4C33 4 40 10 40 21C34 24 14 24 8 21Z\"/><path d=\"M20 23C20 27 19.5 29 18.5 32H29.5C28.5 29 28 27 28 23\"/><path d=\"M4 32H44\" stroke-width=\"1.8\"/><path d=\"M24 32V38M24 38L14 42M24 38L33 43M20 32L10 37M28 32L39 37\" stroke-width=\"1.8\"/><circle cx=\"24.0\" cy=\"38.0\" r=\"2.1\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"14.0\" cy=\"42.5\" r=\"2.1\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"33.0\" cy=\"43.5\" r=\"2.1\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"10.0\" cy=\"37.5\" r=\"2.1\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"39.0\" cy=\"37.5\" r=\"2.1\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"18.0\" cy=\"13.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"27.0\" cy=\"10.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"31.0\" cy=\"16.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/></svg>", "L": "<svg viewBox=\"0 0 48 48\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M12 14C14 24 20 30 24 33C28 30 34 24 36 14M24 12V33\"/><path d=\"M18 33H30\"/><path d=\"M24 33L15 46M24 33L24 46M24 33L33 46\"/><circle cx=\"24.0\" cy=\"8.0\" r=\"4.6\"/><circle cx=\"24.0\" cy=\"8.0\" r=\"1.6\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"15.6\" cy=\"11.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"13.3\" cy=\"15.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"8.7\" cy=\"15.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"6.4\" cy=\"11.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"8.7\" cy=\"7.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"13.3\" cy=\"7.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><circle cx=\"11.0\" cy=\"11.0\" r=\"1.7\" fill=\"currentColor\" stroke=\"none\"/><path d=\"M37 14C31 12 31 5 37 3C43 5 43 12 37 14Z\"/></svg>"};
const glyph = (c, size = "") => `<span class="glyph ${size}" aria-hidden="true">${GLYPH[c]}</span>`;
function logo() {      // the zeros are nodes, joined by links
  const pal = ["#ffcac4", "#b8e9c6", "#bdddff"], c = [54, 106, 158];
  return `<svg viewBox="-4 -4 190 108" fill="none" stroke="currentColor" stroke-width="9" stroke-linecap="round" role="img" aria-label="1000"><path d="M4 22L20 4V96" stroke-linejoin="round"/><path d="M54 50H158" stroke-width="7"/>${c.map((q, i) => `<circle cx="${q}" cy="50" r="21" fill="${pal[i]}" stroke-width="7"/>`).join("")}</svg>`;
}

// ---------- data ----------
const getJSON = async p => { const r = await fetch(p, { cache: "no-cache" }); if (!r.ok) throw new Error(p); return r.json(); };
const TYPES = { u2: Uint16Array, i4: Int32Array, f4: Float32Array };
const cache = new Map();
async function getNet(id) {
  if (cache.has(id)) return cache.get(id);
  const buf = await (await fetch(`data/net/${id}.bin`)).arrayBuffer(), n = new DataView(buf).getUint32(0, true);
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), net = { m: h.m, directed: h.directed, node: {} };
  let o = 4 + n;
  for (const b of h.buffers) {
    const A = TYPES[b.type], arr = new A(buf, o, b.len);
    o += Math.ceil(arr.byteLength / 4) * 4;
    if (b.node) net.node[b.name] = { v: arr, kind: b.node }; else net[b.name] = arr;
  }
  net.how = h.how; net.best = h.best; net.adj = Array.from({ length: 1000 }, () => []); net.k = new Int32Array(1000);
  for (let e = 0; e < net.m; e++) { const u = net.edges[2 * e], v = net.edges[2 * e + 1]; net.adj[u].push([v, e]); net.adj[v].push([u, e]); net.k[u]++; net.k[v]++; }
  cache.set(id, net); if (cache.size > 40) cache.delete(cache.keys().next().value);
  return net;
}
const PRETTY = { degree_exponent: "Degree exponent", degree_exponent_in: "In-degree exponent", degree_exponent_out: "Out-degree exponent", expected_clustering: "Clustering expected", n_blocks: "Groups", n_natural: "Size before trimming", n_edges: "Links", max_degree: "Largest degree", n_components: "Components", giant_fraction: "In largest component", transitivity: "Clustering coefficient", reciprocity: "Links returned", n_isolated: "Isolated nodes", hurst: "Hurst exponent", lyapunov: "Lyapunov exponent" };
const pretty = k => PRETTY[k] || (k[0].toUpperCase() + k.slice(1)).replace(/_/g, " ");
const fmt = v => typeof v === "number" ? (Number.isInteger(v) ? String(v) : Math.abs(v) < .001 || Math.abs(v) >= 1e5 ? v.toExponential(1) : String(+v.toPrecision(3))) : v === true ? "yes" : v === false ? "no" : v === null ? "none" : Array.isArray(v) ? v.slice(0, 8).map(fmt).join(", ") + (v.length > 8 ? " …" : "") : typeof v === "object" ? JSON.stringify(v).slice(0, 80) : String(v);
const headText = r => r.head.filter(([k]) => k !== "m" && k !== "k").map(([k, v]) => `${k.replace(/_/g, " ")} ${fmt(v)}`).join(" · ") || "random draw " + (r.i + 1);
const KIND = { U: "undirected", D: "directed", W: "weighted", DW: "directed, weighted" };

// pictures are alpha masks tinted by the class colour; loaded when they come near the screen
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.style.setProperty("--m", `url(${e.target.dataset.m})`); io.unobserve(e.target); } }), { rootMargin: "400px" });
const pic = (id, what, cls = "") => `<i class="pic ${cls}" data-m="${new URL(`data/${what}/${id}.webp`, location.href.split("#")[0])}"></i>`;
const lazy = (root = document) => root.querySelectorAll(".pic[data-m]").forEach(e => io.observe(e));
const setPic = (el, id, what) => el.style.setProperty("--m", `url(${new URL(`data/${what}/${id}.webp`, location.href.split("#")[0])})`);
const math = el => { const go = () => window.renderMathInElement ? renderMathInElement(el, { delimiters: [{ left: "\\[", right: "\\]", display: true }, { left: "\\(", right: "\\)", display: false }], throwOnError: false }) : setTimeout(go, 120); go(); };
const tile = r => { const f = S.fam.get(r.fam); return `<button class="tile k-${f.letter}" data-id="${r.id}" aria-label="${esc(f.title)}, ${esc(headText(r))}"><span class="two">${pic(r.id, "thumb", "net")}${pic(r.id, "mat", "mat")}</span><span class="cap" title="${esc(headText(r))}">${esc(headText(r))}</span></button>`; };

// ---------- drawing a network ----------
const seq = t => { const d = dark(); return d ? oklch(.38 + .5 * t, .06 + .1 * t, 290 - 200 * t) : oklch(.86 - .5 * t, .08 + .08 * t, 90 + 190 * t); };
const cat = i => oklch(dark() ? .75 : .62, .15, (i * 137.5 + 20) % 360);
class View {
  constructor(cv, onpick) {
    this.cv = cv; this.onpick = onpick; this.z = 1; this.x = this.y = 0; this.sel = -1; const P = new Map(); let moved = 0, d0 = 0;
    cv.addEventListener("pointerdown", e => { P.set(e.pointerId, e); moved = 0; d0 = 0; if (this.z > 1 || e.pointerType === "mouse") cv.setPointerCapture(e.pointerId); });
    cv.addEventListener("pointermove", e => {
      const p = P.get(e.pointerId); if (!p) return;
      if (P.size === 2) { P.set(e.pointerId, e); const [a, b] = [...P.values()], d = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY); if (d0) this.zoom(d / d0, (a.offsetX + b.offsetX) / 2, (a.offsetY + b.offsetY) / 2); d0 = d; moved = 9; return; }
      if (this.which === "close") { moved += Math.abs(e.clientX - p.clientX) + Math.abs(e.clientY - p.clientY); return; }
      const dx = e.clientX - p.clientX, dy = e.clientY - p.clientY; moved += Math.abs(dx) + Math.abs(dy); this.x += dx; this.y += dy; P.set(e.pointerId, e); this.draw();
    });
    const up = e => { const had = P.delete(e.pointerId); if (e.type === "pointerup" && had && moved < 6) this.pick(e.offsetX, e.offsetY); };
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
    cv.addEventListener("wheel", e => { if (!e.ctrlKey && !e.metaKey && this.z === 1 && e.deltaY > 0) return; e.preventDefault(); this.zoom(Math.exp(-e.deltaY / 300), e.offsetX, e.offsetY); }, { passive: false });
    cv.addEventListener("dblclick", () => { this.z = 1; this.x = this.y = 0; this.draw(); });
  }
  zoom(f, cx, cy) { if (this.which === "close") return; const z = Math.max(1, Math.min(30, this.z * f)); f = z / this.z; this.x = cx - (cx - this.x) * f; this.y = cy - (cy - this.y) * f; this.z = z; if (z === 1) this.x = this.y = 0; this.cv.style.touchAction = z > 1 ? "none" : "pan-y"; this.draw(); }
  set(net, letter) { this.net = net; this.letter = letter; this.sel = -1; this.z = 1; this.x = this.y = 0; this.cv.style.touchAction = "pan-y"; }
  xy(i) { const p = this.net[this.which], s = this.cv.clientWidth, q = .04 * s, w = s - 2 * q; return [(q + p[2 * i] / 65535 * w) * this.z + this.x, (q + (1 - p[2 * i + 1] / 65535) * w) * this.z + this.y]; }
  walkFrom(u, on = true) { this.walk = new Walk(this.cv, this.net, this.letter, { seed: u, inset: true, fill: this.fill, on, onstep: v => { this.seed = v; this.onpick(v); } }); this.seed = this.walk.at; this.live(); this.onpick(this.seed); }
  live() { cancelAnimationFrame(this.anim); const go = t => { if (this.which !== "close" || !this.walk || !cur) return; this.walk.fill = this.fill; this.walk.frame(t); this.anim = requestAnimationFrame(go); }; this.anim = requestAnimationFrame(go); }
  pick(px, py) {
if (this.which === "close") { let b = 26 ** 2, j = -1; for (const [x, y, u] of this.walk.hits || []) { const d = (x - px) ** 2 + (y - py) ** 2; if (d < b) { b = d; j = u; } } if (j >= 0) { this.walk.next = performance.now() + 1500; this.walk.go(j); } return; } let b = 18 ** 2, j = -1; for (let i = 0; i < 1000; i++) { const [x, y] = this.xy(i), d = (x - px) ** 2 + (y - py) ** 2; if (d < b) { b = d; j = i; } } this.sel = j === this.sel ? -1 : j; this.draw(); this.onpick(this.sel); }
  colours(name) {
    const n = this.net; this.fill = null; if (name === "none") return;
    const a = name === "degree" ? { v: n.k, kind: "deg" } : n.node[name], u = [...new Set(a.v)].sort((p, q) => p - q);
    if (a.kind === "int" && u.length <= 24) { const m = new Map(u.map((x, i) => [x, cat(i)])); this.fill = Array.from(a.v, x => m.get(x)); }
    else { const o = Array.from(a.v).sort((p, q) => p - q), rank = new Map(o.map((x, i) => [x, i / 999])); this.fill = Array.from(a.v, x => seq(rank.get(x))); }
  }
  draw() { if (this.which === "close") return this.live(); if (!this.raf) this.raf = requestAnimationFrame(() => { this.raf = 0; this.paint(); }); }
  paint() {
    const { cv: c, net: n } = this; if (!n || this.which === "close") return; const s = c.clientWidth, r = Math.min(devicePixelRatio || 1, 2.5); if (!s) return;
    if (c.width !== Math.round(s * r)) c.width = c.height = Math.round(s * r);
    const g = c.getContext("2d"), k = cvc(this.letter), P = Array.from({ length: 1000 }, (_, i) => this.xy(i)), E = n.edges, sel = this.sel;
    g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, s, s);
    if (this.which === "pos" && !n.short) { n.short = new Uint8Array(n.m); for (let e = 0; e < n.m; e++) n.short[e] = Math.hypot(P[E[2 * e]][0] - P[E[2 * e + 1]][0], P[E[2 * e]][1] - P[E[2 * e + 1]][1]) < .45 * s * this.z; n.wraps = n.short.reduce((a, b) => a + b, 0) > .85 * n.m; }
    const hide = this.which === "pos" && n.wraps ? n.short : null;      // links that wrap round a periodic box would hide the rest
    let tot = 0; for (let e = 0; e < n.m; e += 7) tot += Math.hypot(P[E[2 * e]][0] - P[E[2 * e + 1]][0], P[E[2 * e]][1] - P[E[2 * e + 1]][1]); tot *= 7;
    const base = Math.max(.1, Math.min(.85, 190 * this.z / (tot / s + 1)));
    g.lineWidth = Math.min(1.6, .6 * Math.sqrt(this.z)); g.strokeStyle = k.ink;
    if (n.w) {      // weighted: strong links darker and thicker, negative ones in red
      const o = rankW(n);
      for (let b = 0; b < 6; b++) for (const neg of [0, 1]) { g.beginPath(); for (let e = 0; e < n.m; e++) if ((!hide || hide[e]) && (n.w[e] < 0) == neg && Math.min(5, Math.floor(o[e] * 6)) === b) { g.moveTo(...P[E[2 * e]]); g.lineTo(...P[E[2 * e + 1]]); } g.globalAlpha = (sel >= 0 ? .15 : 1) * Math.min(.95, base * (.15 + 2.2 * (b / 5) ** 2)); g.lineWidth = Math.min(3, (.35 + 1.1 * (b / 5) ** 2) * Math.sqrt(this.z)); g.strokeStyle = neg ? css("--bad") : k.ink; g.stroke(); }
    } else { g.globalAlpha = base * (sel >= 0 ? .2 : 1); g.beginPath(); for (let e = 0; e < n.m; e++) if (!hide || hide[e]) { g.moveTo(...P[E[2 * e]]); g.lineTo(...P[E[2 * e + 1]]); } g.stroke(); }
    const kmax = Math.max(...n.k), R = i => (.8 + 2.9 * Math.sqrt(n.k[i] / kmax)) * Math.min(3, this.z ** .45) * s / 520, near = sel >= 0 ? new Set(n.adj[sel].map(a => a[0])) : null;
    if (sel >= 0) {
      g.globalAlpha = .9; g.lineWidth = 1.5;
      for (const [v, e] of n.adj[sel]) { const [x1, y1] = P[E[2 * e]], [x2, y2] = P[E[2 * e + 1]]; g.strokeStyle = n.directed ? (E[2 * e] === sel ? css("--accent") : css("--bad")) : css("--ink"); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); }
    }
    for (let i = 0; i < 1000; i++) { g.globalAlpha = near && i !== sel && !near.has(i) ? .18 : 1; g.fillStyle = this.fill ? this.fill[i] : i === sel ? css("--accent") : css("--ink"); g.beginPath(); g.arc(P[i][0], P[i][1], i === sel ? R(i) + 3 : R(i), 0, 7); g.fill(); }
    g.globalAlpha = 1;
  }
}
const cvc = c => cv(c);

// ---------- close-up: a walker wanders through the network, and the neighbourhood re-forms around it ----------
function local(net, seeds, size) {      // the nodes visited most by random walks that keep returning to where the walker is, or has just been
  let p = new Float64Array(1000); const home = new Float64Array(1000); seeds.forEach((u, i) => home[u] += .5 ** (i + 1)); const tot = home.reduce((a, b) => a + b, 0); home.forEach((x, i) => home[i] = p[i] = x / tot); const seed = seeds[0];
  for (let t = 0; t < 14; t++) { const q = home.map(x => .2 * x); for (let u = 0; u < 1000; u++) if (p[u] > 1e-6) { const a = net.adj[u]; if (!a.length) q[seed] += .8 * p[u]; for (const [v] of a) q[v] += .8 * p[u] / a.length; } p = q; }
  return [...p.keys()].filter(u => p[u] > 0).sort((a, b) => p[b] - p[a]).slice(0, size);
}
const still = () => matchMedia("(prefers-reduced-motion:reduce)").matches;
class Walk {
  constructor(cvs, net, letter, { size = 60, dwell = 600, seed, inset = false, fill = null, onstep, on = true } = {}) {
    Object.assign(this, { cvs, net, letter, size, dwell, inset, fill, onstep, on: on && !still(), at: seed ?? typical(net), prev: -1, N: new Map(), ghosts: [], E: [], trail: [], hop: null, next: 0, cam: null });
    this.home = this.at; this.gather(); for (let k = 0; k < 160; k++) this.relax(1 - k / 200); this.camera(1);
  }
  gather() {      // keep the nodes that stay, bring new ones in beside a neighbour, let the others fade
    const L = local(this.net, [this.at, ...this.trail.slice(0, 3)], this.size), old = this.N, N = new Map(), first = !old.size; let i = 0;
    for (const u of L) { let o = old.get(u); if (!o) { const near = this.net.adj[u].map(([v]) => N.get(v) || old.get(v)).find(Boolean), a = i * 2.4; o = { u, x: first ? Math.cos(a) * Math.sqrt(i) * 17 : (near ? near.x : 0) + 26 * Math.cos(a), y: first ? Math.sin(a) * Math.sqrt(i) * 17 : (near ? near.y : 0) + 26 * Math.sin(a), vx: 0, vy: 0, a: first ? 1 : 0 }; } N.set(u, o); i++; }
    for (const [u, o] of old) if (!N.has(u)) this.ghosts.push(o);
    this.N = N; this.E = []; for (const u of L) for (const [v, e] of this.net.adj[u]) if (this.net.edges[2 * e] === u && N.has(v)) this.E.push([N.get(u), N.get(v), e]);
    this.heat = first ? 1 : .7; this.kmax = Math.max(...L.map(u => this.net.k[u]));
  }
  relax(heat = this.heat) {      // springs along links, repulsion between all pairs
    const Q = [...this.N.values()], n = Q.length; for (const q of Q) q.fx = q.fy = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) { const a = Q[i], b = Q[j]; let dx = a.x - b.x, dy = a.y - b.y; const f = 900 / (dx * dx + dy * dy + 4); dx *= f; dy *= f; a.fx += dx; a.fy += dy; b.fx -= dx; b.fy -= dy; }
    for (const [a, b] of this.E) { const dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy) + .1, f = .18 * (d - 26) / d; a.fx -= f * dx; a.fy -= f * dy; b.fx += f * dx; b.fy += f * dy; }
    for (const q of Q) { q.vx = .78 * q.vx + .16 * (q.fx - .05 * q.x); q.vy = .78 * q.vy + .16 * (q.fy - .05 * q.y); q.x += Math.max(-14, Math.min(14, q.vx)) * heat; q.y += Math.max(-14, Math.min(14, q.vy)) * heat; q.a = Math.min(1, q.a + .06); }
    this.heat = Math.max(.06, this.heat * .99); for (const g of this.ghosts) g.a -= .06; this.ghosts = this.ghosts.filter(g => g.a > 0);
  }
  camera(f = .06) {
    const Q = [...this.N.values()], w = this.N.get(this.at), cx = Q.reduce((t, q) => t + q.x, 0) / Q.length * .6 + w.x * .4, cy = Q.reduce((t, q) => t + q.y, 0) / Q.length * .6 + w.y * .4, R = Q.map(q => Math.max(Math.abs(q.x - cx), Math.abs(q.y - cy))).sort((a, b) => a - b)[Math.floor(Q.length * .97)] || 1;
    const c = this.cam || { x: cx, y: cy, R }; this.cam = { x: c.x + f * (cx - c.x), y: c.y + f * (cy - c.y), R: c.R + f * (R - c.R) };
  }
  step() {      // along any link, in either direction, preferring strong links and quiet nodes, and not straight back
    const n = this.net, a = n.adj[this.at], b = a.filter(([v]) => v !== this.prev && !this.trail.slice(0, 3).includes(v)), c = b.length ? b : a; let to = this.home;
    if (c.length) { const w = c.map(([v, e]) => (n.w ? Math.abs(n.w[e]) : 1) / n.k[v]); let r = Math.random() * w.reduce((x, y) => x + y, 0), i = 0; while ((r -= w[i]) > 0 && i < c.length - 1) i++; to = c[i][0]; }
    this.go(to);
  }
  go(to) { if (to === this.at) return; this.trail = [this.at, ...this.trail].slice(0, 5); this.prev = this.at; const from = this.N.get(this.at); this.at = to; this.ghosts = this.ghosts.slice(-60); this.gather(); this.hop = { from, t: 0 }; this.onstep && this.onstep(to); }
  frame(now) { if (this.on) { if (!this.next) this.next = now + this.dwell; if (now > this.next) { this.next = now + this.dwell; this.step(); } } else this.next = 0; 
    const dt = Math.min(120, now - (this.last || now - 16)); this.last = now;      // motion follows the clock, not the frame rate
    this.owed = Math.min(14, (this.owed || 0) + dt / 8.3); while (this.owed >= 1) { this.relax(); this.owed--; }
    this.camera(1 - Math.exp(-dt / 120)); if (this.hop && (this.hop.t += dt / 180) >= 1) this.hop = null; this.paint(); }
  paint() {
    const { cvs, net } = this, s = cvs.clientWidth, r = Math.min(devicePixelRatio || 1, 2.5); if (!s) return; if (cvs.width !== Math.round(s * r)) cvs.width = cvs.height = Math.round(s * r);
    const g = cvs.getContext("2d"), k = cv(this.letter), ink = css("--ink"), bad = css("--bad"), K = Math.min(3.4, s * .44 / this.cam.R), z = s / 520, X = q => s / 2 + (q.x - this.cam.x) * K, Y = q => s / 2 + (q.y - this.cam.y) * K, R = q => (3.2 + 5.5 * Math.sqrt(net.k[q.u] / this.kmax)) * Math.max(.4, z), rk = net.w && rankW(net);
    g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, s, s);
    for (const [a, b, e] of this.E) {
      const w = rk ? rk[e] : .5, x1 = X(a), y1 = Y(a), x2 = X(b), y2 = Y(b); g.globalAlpha = Math.min(a.a, b.a) * (rk ? .15 + .85 * w * w : .6); g.lineWidth = (rk ? .6 + 4 * w * w * w : 1.3) * Math.max(.6, z); g.strokeStyle = g.fillStyle = net.w && net.w[e] < 0 ? bad : k.ink;
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
      if (net.directed) { const t = Math.atan2(y2 - y1, x2 - x1), q = R(b) + 1, h = 7 * Math.max(.5, z), bx = x2 - q * Math.cos(t), by = y2 - q * Math.sin(t); g.beginPath(); g.moveTo(bx, by); g.lineTo(bx - h * Math.cos(t - .42), by - h * Math.sin(t - .42)); g.lineTo(bx - h * Math.cos(t + .42), by - h * Math.sin(t + .42)); g.fill(); }
    }
    const disc = (q, al) => { g.globalAlpha = al; g.beginPath(); g.arc(X(q), Y(q), R(q), 0, 7); g.fillStyle = this.fill ? this.fill[q.u] : k.soft; g.fill(); g.lineWidth = Math.max(.8, 1.4 * z); g.strokeStyle = k.ink; g.stroke(); };
    this.ghosts.forEach(q => disc(q, q.a * .5)); this.N.forEach(q => disc(q, q.a));
    this.trail.forEach((u, i) => { const q = this.N.get(u); if (q) { g.globalAlpha = .5 - .09 * i; g.beginPath(); g.arc(X(q), Y(q), R(q) + 3 * Math.max(.6, z), 0, 7); g.lineWidth = 2 * Math.max(.6, z); g.strokeStyle = ink; g.stroke(); } });
    const w = this.N.get(this.at); let wx = X(w), wy = Y(w); if (this.hop) { const t = this.hop.t * this.hop.t * (3 - 2 * this.hop.t); wx = X(this.hop.from) * (1 - t) + wx * t; wy = Y(this.hop.from) * (1 - t) + wy * t; }
    g.globalAlpha = 1; g.beginPath(); g.arc(wx, wy, 7.5 * Math.max(.6, z), 0, 7); g.fillStyle = ink; g.fill(); g.lineWidth = 2; g.strokeStyle = k.bg; g.stroke();
    this.hits = [...this.N.values()].map(q => [X(q), Y(q), q.u]);
    if (this.inset) {      // where the walker is in the whole network
      const S_ = Math.min(130, s * .27), o = s - S_ - 8, M_ = net[net.pos ? "pos" : net.best], px = u => [o + 6 + M_[2 * u] / 65535 * (S_ - 12), o + 6 + (1 - M_[2 * u + 1] / 65535) * (S_ - 12)];
      g.globalAlpha = .93; g.fillStyle = k.bg; g.strokeStyle = k.soft; g.lineWidth = 1.5; g.beginPath(); g.rect(o, o, S_, S_); g.fill(); g.stroke(); g.fillStyle = k.ink; g.globalAlpha = .28; for (let u = 0; u < 1000; u++) { const [a, b] = px(u); g.fillRect(a - .6, b - .6, 1.3, 1.3); }
      g.globalAlpha = 1; this.N.forEach(q => { const [a, b] = px(q.u); g.fillRect(a - 1.2, b - 1.2, 2.5, 2.5); }); const [a, b] = px(this.at); g.fillStyle = ink; g.beginPath(); g.arc(a, b, 4, 0, 7); g.fill();
    }
  }
}
const rankW = n => n.rank || (n.rank = (() => { const q = Array.from(n.w, (x, i) => [Math.abs(x), i]).sort((a, b) => a[0] - b[0]), t = new Float32Array(n.m); for (let a = 0; a < n.m;) { let b = a; while (b + 1 < n.m && q[b + 1][0] === q[a][0]) b++; for (let c = a; c <= b; c++) t[q[c][1]] = (a + b) / 2 / n.m; a = b + 1; } return t; })());      // equal weights share a rank
const typical = net => { const o = [...net.k.keys()].filter(i => net.k[i] > 2).sort((a, b) => net.k[a] - net.k[b]); return o[Math.floor(o.length * .6)] ?? 0; };
const MAT = { order: "own", x: 0, y: 0, n: 1000 };
function drawMatrix(c, net, letter, M = MAT) {      // the whole matrix, or a window of it in which single links can be seen
  const s = c.clientWidth || 500, r = Math.min(devicePixelRatio || 1, 2.5), W = c.width = c.height = Math.round(s * r), g = c.getContext("2d"), k = cv(letter), at = new Int32Array(1000);
  if (M.order === "own") at.forEach((_, i) => at[i] = i); else if (M.order === "found") net.order.forEach((u, i) => at[u] = i);
  else { const p = [...at.keys()], q = rngOf("mix"); for (let i = 999; i > 0; i--) { const j = Math.floor(q() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; } p.forEach((u, i) => at[u] = i); }
  const cell = W / M.n, d = Math.max(cell * .92, 1.15 * r), rk = net.w && rankW(net), bad = css("--bad");
  g.clearRect(0, 0, W, W);
  if (M.n < 400) { g.strokeStyle = k.soft; g.lineWidth = 1; g.beginPath(); for (let i = 0; i <= M.n; i += 10) { g.moveTo(i * cell, 0); g.lineTo(i * cell, W); g.moveTo(0, i * cell); g.lineTo(W, i * cell); } g.stroke(); }
  const put = (u, v, e) => { const i = at[u] - M.y, j = at[v] - M.x; if (i < 0 || j < 0 || i >= M.n || j >= M.n) return; g.globalAlpha = rk ? .2 + .8 * rk[e] ** 2 : M.n > 400 ? .85 : 1; g.fillStyle = net.w && net.w[e] < 0 ? bad : k.ink; g.fillRect(j * cell, i * cell, d, d); };
  for (let e = 0; e < net.m; e++) { const u = net.edges[2 * e], v = net.edges[2 * e + 1]; put(u, v, e); if (!net.directed) put(v, u, e); }
}
function drawDegrees(c, net, letter) {      // share of nodes with at least k links, on log axes, against a random graph
  const r = Math.min(devicePixelRatio || 1, 2.5), W = c.clientWidth, H = c.clientHeight, g = c.getContext("2d"); c.width = W * r; c.height = H * r; g.setTransform(r, 0, 0, r, 0, 0);
  const L = 40, B = 30, X = k => L + Math.log10(k) / 3 * (W - L - 8), Y = p => 8 + -Math.log10(p) / 3 * (H - B - 8);
  g.font = "11px Atkinson Hyperlegible, sans-serif"; g.fillStyle = css("--ink-3"); g.strokeStyle = css("--line");
  for (const t of [1, 10, 100, 1000]) { g.beginPath(); g.moveTo(X(t), 8); g.lineTo(X(t), H - B); g.stroke(); g.textAlign = "center"; g.fillText(t, Math.min(X(t), W - 13), H - B + 13); }
  for (const t of [1, .1, .01, .001]) { g.beginPath(); g.moveTo(L, Y(t)); g.lineTo(W - 8, Y(t)); g.stroke(); g.textAlign = "right"; g.fillText(t, L - 5, Y(t) + 4); }
  g.textAlign = "center"; g.fillText("links per node, k", (L + W) / 2, H - 3);
  let q = Math.exp(-8), tail = 1; g.strokeStyle = css("--ink-3"); g.setLineDash([4, 4]); g.beginPath(); tail -= q; for (let k = 1; tail > 9e-4; k++) { g[k === 1 ? "moveTo" : "lineTo"](X(k), Y(tail)); q *= 8 / k; tail -= q; } g.stroke(); g.setLineDash([]);
  const s = Array.from(net.k).sort((a, b) => a - b); g.fillStyle = cv(letter).ink;
  for (let i = 0; i < 1000; i++) if (s[i] > 0 && s[i] !== s[i - 1]) { g.beginPath(); g.arc(X(s[i]), Y((1000 - i) / 1000), 2.8, 0, 7); g.fill(); }
}

// ---------- pop-up ----------
let view, cur = null;
function wireModal() {
  view = new View($("#m-net"), nodeInfo);
  $("#m-close").onclick = () => $("#modal").close();
  $("#m-prev").onclick = () => step(-1); $("#m-next").onclick = () => step(1);
  $("#modal").addEventListener("click", e => { if (e.target === $("#modal")) $("#modal").close(); });
  $("#modal").addEventListener("close", () => { cur = null; if (location.hash.includes("?")) history.replaceState(null, "", location.hash.split("?")[0]); });
  document.addEventListener("keydown", e => { if (!cur) return; if (e.target.tagName === "SELECT") return; if (e.key === "ArrowLeft") step(-1); if (e.key === "ArrowRight") step(1); });
  $("#m-layout").onclick = e => { const k = e.target.dataset.k; if (k) { view.which = k; seg("#m-layout", k); view.sel = -1; $("#m-walk").hidden = k !== "close"; if (k === "close") { view.walkFrom(view.seed ?? typical(view.net)); $("#m-walk").textContent = view.walk.on ? "Pause" : "Walk"; } else { view.draw(); nodeInfo(-1); } } };
  $("#m-walk").onclick = e => { view.walk.on = !view.walk.on; e.target.textContent = view.walk.on ? "Pause" : "Walk"; };
  $("#m-colour").onchange = e => { view.colours(e.target.value); view.draw(); nodeInfo(view.sel); };
  $("#m-order").onclick = e => { const k = e.target.dataset.k; if (k) { MAT.order = k; MAT.n = 1000; MAT.x = MAT.y = 0; seg("#m-order", k); drawMatrix($("#m-mat"), view.net, view.letter); matInfo(); } };
  $("#m-mat").onclick = e => { if (MAT.n < 1000) { MAT.n = 1000; MAT.x = MAT.y = 0; } else { const s = $("#m-mat").clientWidth, c = v => Math.max(0, Math.min(900, Math.round(v / s * 1000) - 50)); MAT.n = 100; MAT.x = c(e.offsetX); MAT.y = c(e.offsetY); } drawMatrix($("#m-mat"), view.net, view.letter); matInfo(); };
  document.addEventListener("click", e => { const t = e.target.closest("[data-id]"); if (t) openNet(t.dataset.id); });
  addEventListener("resize", () => cur && view.net && (view.draw(), drawMatrix($("#m-mat"), view.net, view.letter), drawDegrees($("#m-deg"), view.net, view.letter)));
}
const FOUND = { spectral: "along the slowest mode of a random walk", bandwidth: "to keep links near the diagonal", degree: "by number of links", tree: "by a tree of similar neighbourhoods", groups: "by groups found in the wiring", "groups, by position": "by groups found in the wiring" };
function matInfo() {
  const r = S.byId.get(cur), f = S.fam.get(r.fam), n = view.net;
  $("#m-matinfo").textContent = (MAT.n < 1000 ? `Rows ${MAT.y} to ${MAT.y + 99}, columns ${MAT.x} to ${MAT.x + 99}. Tap to see all. ` : "Tap to zoom in. ") + `A dot at row u, column v is a link ${n.directed ? "from u to v" : "between u and v"}. `
    + (MAT.order === "own" ? ORDER[f.order] : MAT.order === "mix" ? "Nodes in random order: this is all a method gets to see." : `Sorted ${FOUND[n.how]}, without knowing the model. Even a random graph shows some pattern when sorted this way.`) + (f.arrow ? ` Arrows: ${f.arrow}.` : "");
}
const seg = (s, k) => $$(s + " button").forEach(b => b.classList.toggle("on", b.dataset.k === k));
const step = d => { const L = S.list && S.list.includes(cur) ? S.list : S.meta.map(r => r.id); openNet(L[(L.indexOf(cur) + d + L.length) % L.length]); };
const ORDER = { none: "Node order carries no meaning.", age: "Nodes in order of arrival, oldest first.", block: "Nodes sorted by group.", position: "Nodes sorted by position.", level: "Nodes sorted by level.", degree: "Nodes sorted by degree or fitness.", state: "Nodes in order of state.", time: "Nodes in order of time.", parent: "Nodes in the order of the network it was made from." };
function nodeInfo(i) {
  const n = view.net, f = S.fam.get(S.byId.get(cur).fam), c = $("#m-colour").value;
  if (view.which === "close") { $("#m-nodeinfo").textContent = `A walker at node ${i} (${n.k[i]} links), with the 60 nodes nearest to it by random walk. Tap a node to send it there.` + " It wanders along links and avoids the hubs." + (n.w ? " Thicker links are stronger." : ""); return; }
  if (i < 0) { $("#m-nodeinfo").textContent = "Tap a node to see its links. Pinch or scroll to zoom, double-tap to reset." + (n.w ? " Stronger links are darker" + (n.w.some(x => x < 0) ? "; negative links are red." : ".") : ""); return; }
  const out = n.directed ? n.adj[i].filter(([, e]) => n.edges[2 * e] === i).length : 0;
  $("#m-nodeinfo").textContent = `Node ${i}: ` + (n.directed ? `${out} links out (blue), ${n.k[i] - out} in (red)` : `${n.k[i]} links`) + Object.entries(n.node).slice(0, 3).map(([k, a]) => `, ${k.replace(/_/g, " ")} ${fmt(a.v[i])}`).join("") + ".";
}
const ref = r => `<li>${esc(r.cite)}${r.doi ? ` <a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">doi</a>` : ""}</li>`;
const kv = o => `<div class="kv">${Object.entries(o).map(([k, v]) => `<span>${esc(pretty(k))}</span><span>${S.byId.has(v) ? `<button class="mini" data-id="${esc(v)}">see it</button>` : esc(fmt(v))}</span>`).join("")}</div>`;
const asTex = x => esc(/^\s*\\?[\\([]/.test(x) && /\\[\])]\s*$/.test(x) ? x : `\\[${x}\\]`);
async function openNet(id) {
  const r = S.byId.get(id); if (!r) return; const f = S.fam.get(r.fam), k = S.cls.get(r.cls), c = f.card, d = $("#modal"); cur = id;
  d.className = `k-${f.letter}`; $("#m-kicker").textContent = `${r.cls} · ${KIND[r.kind]} · network ${r.i + 1} of ${f.n}`; $("#m-title").textContent = f.title;
  $("#m-card").innerHTML = `<p>${esc(c.description || "")}</p>${(c.equations || []).map(e => `<div class="eq">${asTex(e)}</div>`).join("")}
    ${(c.where || []).length ? `<ul>${c.where.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
    ${c.look_for ? `<h3>How to spot it</h3><p>${esc(c.look_for)}</p>` : ""}<h3>How it was made</h3><p>${esc(c.simulation || "")}</p>
    ${c.finite_size ? `<h3>What 1000 nodes hide</h3><p>${esc(c.finite_size)}</p>` : ""}${(c.references || []).length ? `<h3>References</h3><ul>${c.references.map(ref).join("")}</ul>` : ""}`;
  $("#m-facts").innerHTML = `<p style="font-size:13px">Share of nodes with at least k links. Dashed: a random graph.</p>${Object.keys(r.params).length ? `<h3>Settings</h3>${kv(r.params)}` : ""}${Object.keys(r.truth).length ? `<h3>Known from the model</h3>${kv(r.truth)}` : ""}<h3>Measured</h3>${kv(r.facts)}<h3>Seed</h3><code style="overflow-wrap:anywhere">${esc(r.seed)}</code>`;
  const nb = S.embed && S.embed.neighbours[id];
  $("#m-near").innerHTML = nb ? `<h3>Most similar networks</h3><div class="near">${nb.slice(0, 6).map(j => { const q = S.meta[j], g = S.fam.get(q.fam); return `<button class="tile k-${g.letter}" data-id="${q.id}">${pic(q.id, "thumb")}<b>${esc(g.title)}</b></button>`; }).join("")}</div>` : "";
  math($("#m-card")); lazy(d); if (!d.open) d.showModal(); d.scrollTop = 0;
  history.replaceState(null, "", location.hash.split("?")[0] + "?" + id);
  const net = await getNet(id); if (cur !== id) return;
  view.set(net, f.letter); view.seed = undefined; view.which = net.pos ? "pos" : net.best;
  $("#m-layout").innerHTML = (net.pos ? `<button data-k="pos">Positions</button>` : "") + `<button data-k="map">Neighbourhoods</button><button data-k="springs">Springs</button><button data-k="close">Close-up</button>`; seg("#m-layout", view.which); $("#m-walk").hidden = true;
  $("#m-colour").innerHTML = `<option value="none">Plain nodes</option><option value="degree">Colour: degree</option>` + Object.keys(net.node).map(k => `<option value="${esc(k)}">Colour: ${esc(k.replace(/_/g, " "))}</option>`).join("");
  const first = net.node.block ? "block" : "none"; $("#m-colour").value = first; view.colours(first); view.draw(); nodeInfo(-1);
  Object.assign(MAT, { order: "own", x: 0, y: 0, n: 1000 }); seg("#m-order", "own"); drawMatrix($("#m-mat"), net, f.letter); matInfo(); drawDegrees($("#m-deg"), net, f.letter);
}

// ---------- the cube: adjacency matrices as slices of a 1000 × 1000 × 1000 block ----------
let cubeTimer = 0;
function cube(el, { size = 330, ghosts = 24, start = 0, onchange, every = 0 }) {
  const n = S.meta.length; let at = start;
  const z = j => (j / (n - 1) - .5) * size, fresh = j => { const r = S.meta[j]; return `k-${S.fam.get(r.fam).letter}`; };
  const G = Array.from({ length: Math.min(ghosts, n) }, (_, i) => Math.round((i + .5) / Math.min(ghosts, n) * (n - 1)));
  el.innerHTML = `<div class="cubebox" style="--s:${size}px"><div class="edge" style="transform:translateZ(${-size / 2}px)"></div>
    <div class="edge" style="transform:rotateY(90deg) translateZ(${size / 2}px)"></div><div class="edge" style="transform:rotateY(90deg) translateZ(${-size / 2}px)"></div>
    ${G.map(j => `<div class="slice ghost ${fresh(j)}" style="transform:translateZ(${z(j)}px)">${pic(S.meta[j].id, "mat")}</div>`).join("")}
    <div class="slice now"><i class="pic"></i></div><div class="edge" style="transform:translateZ(${size / 2}px)"></div></div>`;
  $$(".cubebox .ghost .pic").forEach(p => p.style.setProperty("--m", `url(${p.dataset.m})`));
  const now = el.querySelector(".now"), ghost = [...el.querySelectorAll(".ghost")];
  const go = j => { at = (j + n) % n; now.className = `slice now ${fresh(at)}`; now.style.transform = `translateZ(${z(at)}px)`; setPic(now.firstChild, S.meta[at].id, "mat"); ghost.forEach((g, i) => g.style.visibility = G[i] > at ? "hidden" : ""); onchange && onchange(S.meta[at], at); };
  clearInterval(cubeTimer); go(start);
  if (every && !matchMedia("(prefers-reduced-motion:reduce)").matches) cubeTimer = setInterval(() => { if (!document.hidden && !cur) go(at + 1 + Math.floor(Math.random() * Math.max(1, n / 14))); }, every);
  return go;
}
const caption = r => { const f = S.fam.get(r.fam); return `<button class="now-cap k-${f.letter}" data-id="${r.id}">${pic(r.id, "thumb")}<span><b>${esc(f.title)}</b><span>${esc(S.cls.get(r.cls).title)}</span><br><span class="mono">${esc(headText(r))}</span></span></button>`; };

// ---------- pages ----------
const nFam = () => S.fam.size;
function home() {
  const n = S.meta.length;
  $("#view").innerHTML = `<section class="land"><div>
    <div class="title"><h1>${logo()}<span>networks</span></h1><p class="tag">1000 × 1000-node network collection</p><span class="stamp" aria-hidden="true">Draft</span></div>
    <div class="stats"><span><b>${n}</b> networks</span><span><b>1000</b> nodes each</span><span><b>4000</b> links each</span><span><b>${nFam()}</b> families</span></div>
    <p class="lead">What kinds of network do scientists have models for? Here are ${n} synthetic networks from ${nFam()} generating models: random graphs, growing webs, lattices, communities, food chains, brains, water running downhill, and shapes you may not have met. Every one has the same number of nodes and the same number of links, so the only thing that differs is <b>how they are wired</b>.</p>
    <div class="cta"><a class="btn primary" href="#/explore">Explore the garden</a><a class="btn" href="#/quiz">Guess the model</a></div>
    <nav class="zoo" aria-label="The garden: classes of network">${S.index.classes.map(c => `<a class="k-${c.letter}" href="#/class/${c.code}">${glyph(c.letter)}<b>${c.code}</b><em>${esc(c.title.split(/[:,]/)[0].replace(/ (networks|and|with).*$/, ""))}</em></a>`).join("")}</nav>
    </div><div class="ticker" aria-label="Networks from the collection, drifting past"><div class="belt"></div></div></section>`;
  ticker($(".belt"));
}
// Networks drift upwards: the whole drawing, a close-up of about 40 nodes, and the matrix sorted by what the wiring shows.
let tickRAF = 0;
async function ticker(belt) {
  cancelAnimationFrame(tickRAF); const calm = matchMedia("(prefers-reduced-motion:reduce)").matches, q = rngOf(String(Math.random())), C_ = S.index.classes; let turn = Math.floor(q() * C_.length), y = 0, last = 0, hold = false, busy = false;
  const add = async () => {
    const c = C_[turn++ % C_.length], f = c.families[Math.floor(q() * c.families.length)], R = S.meta.filter(r => r.fam === f.name), r = R[Math.floor(q() * R.length)], net = await getNet(r.id); if (!belt.isConnected) return;
    const el = document.createElement("button"); el.className = `trow k-${f.letter}`; el.dataset.id = r.id;
    el.innerHTML = `<span class="tt">${glyph(f.letter)}<b>${esc(f.title)}</b><span>${esc(headText(r))}</span></span>${pic(r.id, "thumb")}<canvas></canvas><canvas></canvas>`; belt.append(el); lazy(el);
    const [a, b] = el.querySelectorAll("canvas"); el.walk = new Walk(a, net, f.letter, { size: 34, dwell: 550 + 350 * q() }); el.walk.paint();
    drawMatrix(b, net, f.letter, { order: "found", x: 0, y: 0, n: 1000 });
  };
  for (let i = 0; i < 6; i++) await add();
  const box = belt.parentElement; box.onpointerenter = e => hold = e.pointerType === "mouse"; box.onpointerleave = () => hold = false;
  const go = t => {
    if (!belt.isConnected) return; const dt = Math.min(50, t - last); last = t;
    if (!hold && !cur && !document.hidden) { y += dt * .022; const top = belt.firstElementChild; if (top && y > top.offsetHeight + 12 && !busy) { y -= top.offsetHeight + 12; top.remove(); busy = true; add().finally(() => busy = false); } belt.style.transform = `translateY(${-y}px)`; }
    if (!cur && !document.hidden) { const lo = box.getBoundingClientRect(); for (const el of belt.children) { const b = el.getBoundingClientRect(); if (el.walk && b.bottom > lo.top && b.top < lo.bottom && b.top < innerHeight) el.walk.frame(t); } }
    tickRAF = requestAnimationFrame(go);
  };
  if (!calm) tickRAF = requestAnimationFrame(go);
}
function explore() {
  $("#view").innerHTML = `<h1>Explore</h1><p class="lead">${S.meta.length} networks in ${S.index.classes.length} classes and ${nFam()} families. Pick a class to see every network in it.</p>
    <div class="grid">${S.index.classes.map(c => { const R = S.meta.filter(r => r.cls === c.code), p = [.1, .37, .63, .9].map(q => R[Math.floor(q * (R.length - 1))]);
      return `<a class="ccard k-${c.letter}" href="#/class/${c.code}"><div class="row">${glyph(c.letter, "lg")}<div><span class="code">${c.code} · the ${PLANT[c.letter][0]}</span><h3>${esc(c.title)}</h3></div></div><p>${esc(c.blurb)}</p>
      <div class="minis">${p.map(r => pic(r.id, "thumb")).join("")}</div><div class="minis">${p.map(r => pic(r.id, "mat")).join("")}</div><div class="foot">${c.n} networks · ${c.families.length} families</div></a>`; }).join("")}</div>`;
}
let shown = "net";
function classPage(code) {
  const c = S.cls.get(code); if (!c) return explore(); const R = S.meta.filter(r => r.cls === code); S.list = R.map(r => r.id);
  $("#view").innerHTML = `<div class="k-${c.letter}"><div class="chead">${glyph(c.letter, "lg")}<div><span class="code">${c.code} · the ${PLANT[c.letter][0]}</span><h1>${esc(c.title)}</h1></div></div><p class="saying">${esc(PLANT[c.letter][1])}</p><p class="lead">${esc(c.blurb)} ${c.n} networks in ${c.families.length} families.</p>
    <div class="tools"><span class="seg" id="shown">${[["net", "Drawings"], ["mat", "Matrices"], ["both", "Both"]].map(([k, l]) => `<button data-k="${k}">${l}</button>`).join("")}</span><input id="filter" type="search" placeholder="Filter families…" aria-label="Filter families"></div>
    <div id="fams">${c.families.map(f => `<section class="fam" id="${f.key}" data-t="${esc((f.title + " " + f.key + " " + (f.card.description || "")).toLowerCase())}"><h2>${esc(f.title)}<small>${f.n}</small></h2>
      ${(f.card.equations || []).length ? `<div class="eq">${asTex(f.card.equations[0]).replace("\\[", "\\(").replace("\\]", "\\)")}</div>` : ""}<p>${esc(f.card.description || "")}</p>
      <div class="tiles">${R.filter(r => r.fam === f.name).map(tile).join("")}</div></section>`).join("")}</div></div>`;
  const set = k => { shown = k; seg("#shown", k); $("#fams").className = "v-" + k; }; set(shown);
  $("#shown").onclick = e => e.target.dataset.k && set(e.target.dataset.k);
  $("#filter").oninput = e => { const q = e.target.value.toLowerCase(); $$(".fam").forEach(s => s.hidden = !s.dataset.t.includes(q)); };
  math($("#fams"));
}
function cubePage() {
  const n = S.meta.length;
  $("#view").innerHTML = `<h1>The cube</h1><p class="lead">Lay the adjacency matrices one behind the other and the whole collection is a cube of 1000 × 1000 × 1000 cells: network, row, column. Eight cells in every thousand are filled. Slide through it.</p>
    <div class="cubepage"><div><div class="stage"></div><div class="strip">${S.index.classes.map(c => `<i class="k-${c.letter}" style="flex:${c.n}" title="${esc(c.title)}"></i>`).join("")}</div>
    <div class="scrub"><button class="icon" id="back" aria-label="Previous">‹</button><input type="range" id="z" min="0" max="${n - 1}" value="0" aria-label="Network number"><button class="icon" id="fwd" aria-label="Next">›</button></div></div><div id="big"></div></div>`;
  S.list = null;
  const go = cube($(".stage"), { size: Math.min(340, innerWidth * .56), start: 0, onchange: (r, j) => { const f = S.fam.get(r.fam); $("#z").value = j; $("#big").innerHTML = `<div class="big k-${f.letter}">${pic(r.id, "mat")}</div><div style="margin-top:12px">${caption(r)}</div>`; lazy($("#big")); } });
  $("#z").oninput = e => go(+e.target.value); $("#back").onclick = () => go(+$("#z").value - 1); $("#fwd").onclick = () => go(+$("#z").value + 1);
}
function mapPage() {
  if (!S.embed) { $("#view").innerHTML = `<h1>Map</h1><p class="lead">The map has not been computed for this build yet.</p>`; return; }
  const kinds = Object.keys(S.embed.xy); let kind = kinds[0], only = null, hot = -1, P = [];
  $("#view").innerHTML = `<h1>Map</h1><p class="lead">${esc(S.embed.note)}</p><div class="tools"><span class="seg" id="kind">${kinds.map(k => `<button data-k="${k}">${k}</button>`).join("")}</span></div>
    <div class="legend">${S.index.classes.map(c => `<button class="k-${c.letter}" data-c="${c.code}"><i></i><b>${c.code}</b>${esc(c.title)}</button>`).join("")}</div>
    <div class="mapwrap"><canvas id="map"></canvas><div id="mp"><div class="panel">Tap a point to see the network.</div></div></div>`;
  S.list = null; seg("#kind", kind); const c = $("#map");
  const paint = () => { const r = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight, g = c.getContext("2d"), xy = S.embed.xy[kind]; if (!W) return; c.width = W * r; c.height = H * r; g.setTransform(r, 0, 0, r, 0, 0);
    P = xy.map(([x, y]) => [16 + x * (W - 32), 16 + (1 - y) * (H - 32)]); const D = Object.fromEntries(S.index.classes.map(k => [k.code, cv(k.letter)])), rad = W < 500 ? 3.4 : 4.6;
    S.meta.forEach((m, i) => { const off = only && m.cls !== only; g.globalAlpha = off ? .12 : 1; g.beginPath(); g.arc(P[i][0], P[i][1], rad, 0, 7); g.fillStyle = D[m.cls].dot; g.fill(); g.lineWidth = 1; g.strokeStyle = D[m.cls].ink; g.stroke(); });
    if (hot >= 0) { g.globalAlpha = 1; const f = S.meta[hot].fam; S.meta.forEach((m, i) => { if (m.fam === f) { g.beginPath(); g.arc(P[i][0], P[i][1], rad + 3, 0, 7); g.lineWidth = i === hot ? 3 : 1.5; g.strokeStyle = css("--ink"); g.stroke(); } }); } };
  const hit = e => { let b = 26 ** 2, j = -1; P.forEach(([x, y], i) => { if (only && S.meta[i].cls !== only) return; const d = (x - e.offsetX) ** 2 + (y - e.offsetY) ** 2; if (d < b) { b = d; j = i; } }); if (j >= 0 && j !== hot) { hot = j; const m = S.meta[j], f = S.fam.get(m.fam); $("#mp").innerHTML = `<button class="panel k-${f.letter}" data-id="${m.id}"><span style="display:grid;grid-template-columns:1fr 1fr;gap:8px">${pic(m.id, "thumb")}${pic(m.id, "mat")}</span><b>${esc(f.title)}</b><span class="mono">${esc(headText(m))}</span><br><span style="font-size:13px;color:var(--ink-2)">Circled: the rest of its family. Tap this box to open it.</span></button>`; lazy($("#mp")); paint(); } return j; };
  c.onpointermove = e => e.pointerType === "mouse" && hit(e); c.onclick = e => { const j = hit(e); if (j >= 0 && matchMedia("(hover:hover)").matches) openNet(S.meta[j].id); };
  $("#kind").onclick = e => { if (e.target.dataset.k) { kind = e.target.dataset.k; seg("#kind", kind); paint(); } };
  $(".legend").onclick = e => { const b = e.target.closest("button"); if (!b) return; only = only === b.dataset.c ? null : b.dataset.c; $$(".legend button").forEach(x => x.classList.toggle("off", !!only && x.dataset.c !== only)); paint(); };
  onresize = () => $("#map") && paint(); paint();
}

// ---------- quiz ----------
function rngOf(s) { let h = 1779033703 ^ s.length; for (const ch of s) { h = Math.imul(h ^ ch.charCodeAt(0), 3432918353); h = h << 13 | h >>> 19; } return () => { h |= 0; h = h + 0x6D2B79F5 | 0; let t = Math.imul(h ^ h >>> 15, 1 | h); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const Q = { hard: false, seed: "", i: 0, score: 0, rounds: [] };
function deal() {
  const r = rngOf(Q.seed + Q.hard), pickOne = a => a[Math.floor(r() * a.length)], F = [...S.fam.values()], used = new Set(); Q.rounds = []; Q.i = Q.score = 0;
  while (Q.rounds.length < 10) {
    const f = pickOne(F); if (used.has(f.name)) continue; used.add(f.name);
    const id = pickOne(S.meta.filter(m => m.fam === f.name)).id, o = [f]; let pool;
    if (Q.hard && S.embed) { const seen = new Set(); pool = S.embed.neighbours[id].map(j => S.fam.get(S.meta[j].fam)).filter(g => g !== f && !seen.has(g.name) && seen.add(g.name)); }
    for (const g of pool || []) if (o.length < 4) o.push(g);
    while (o.length < 4) { const g = pickOne(F); if (!o.includes(g) && (Q.hard || !o.some(q => q.letter === g.letter))) o.push(g); if (F.length < 5) break; if (new Set(F.map(q => q.letter)).size < 4 && !o.includes(g)) o.push(g); }
    for (let i = o.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; }
    Q.rounds.push({ id, f, o });
  }
}
function quizPage(fresh = true) {
  if (fresh) { Q.seed = Q.seed || new Date().toLocaleDateString("en-CA"); deal(); }
  S.list = null; const R = Q.rounds[Q.i];
  const head = `<h1>Guess the model</h1><p class="lead">One network, drawn from its wiring and as a matrix. Which model made it? In hard mode the wrong answers are its closest look-alikes.</p>
    <div class="score"><span class="seg" id="mode"><button data-k="easy">Normal</button><button data-k="hard">Hard</button></span><span>Round <b>${Math.min(Q.i + 1, 10)}</b> of 10</span><span>Score <b>${Q.score}</b></span></div>`;
  if (!R) { $("#view").innerHTML = head + `<h2 style="margin-top:28px">${Q.score} out of 10</h2><p class="lead">${Q.score >= 8 ? "You know your networks." : Q.score >= 5 ? "Better than chance, which would give you 2 or 3." : "Chance alone gives 2 or 3. Have a look around and come back."}</p><div class="cta"><button class="btn primary" id="again">New round</button><a class="btn" href="#/explore">Explore</a></div>`; $("#again").onclick = () => { Q.seed = String(Math.random()); quizPage(); }; }
  else {
    $("#view").innerHTML = head + `<div class="qgrid"><div><div class="qnet">${pic(R.id, "thumb")}${pic(R.id, "mat")}</div><p id="fb" class="lead"><button class="btn" id="hint">Hint</button></p></div>
      <div class="opts">${R.o.map((f, i) => `<button class="opt k-${f.letter}" data-o="${i}">${glyph(f.letter)}<span><b>${esc(f.title)}</b><span>${esc(S.cls.get(f.code).title)}</span></span></button>`).join("")}</div></div>`;
    $("#hint").onclick = () => $("#fb").textContent = R.f.card.look_for || "No hint for this one.";
    $(".opts").onclick = e => { const b = e.target.closest(".opt"); if (!b || b.disabled) return; const g = R.o[+b.dataset.o], ok = g === R.f; Q.score += ok;
      $$(".opt").forEach((x, i) => { x.disabled = true; if (R.o[i] === R.f) x.classList.add("right"); else if (x === b) x.classList.add("wrong"); });
      $("#fb").innerHTML = `<b>${ok ? "Right." : "Not this time."}</b> ${esc(R.f.card.look_for || "")}<br><br><button class="btn primary" id="next">${Q.i < 9 ? "Next" : "Finish"}</button> <button class="btn" data-id="${R.id}">See this network</button>`;
      $("#next").onclick = () => { Q.i++; quizPage(false); scrollTo(0, 0); }; };
  }
  lazy(); seg("#mode", Q.hard ? "hard" : "easy"); $("#mode").onclick = e => { if (e.target.dataset.k) { Q.hard = e.target.dataset.k === "hard"; quizPage(); } };
}
function dataPage() {
  const kinds = {}; S.meta.forEach(m => kinds[m.kind] = (kinds[m.kind] || 0) + 1);
  $("#view").innerHTML = `<div class="prose"><h1>Data</h1><p class="lead">This is a draft. Networks, families and names may still change, and there is no data release yet. The <a href="https://github.com/DynamicsAndNeuralSystems/1000networks">code is on GitHub</a>, so you can make every network yourself.</p>
    <h2>What is in it</h2><p>${S.meta.length} simple networks of exactly 1000 nodes. Each has 4000 links, or within 1% of that: ${kinds.U || 0} undirected, ${kinds.D || 0} directed, ${kinds.W || 0} weighted, ${kinds.DW || 0} directed and weighted.</p>
    <table><tr><th>Known from the model</th><td>Settings, planted groups, positions, exponents and other quantities that theory fixes.</td></tr><tr><th>Measured</th><td>Clustering, components and so on, counted on the network itself.</td></tr><tr><th>Checked</th><td>If a model promises something, such as no cycles or equal degrees, every network was tested for it.</td></tr></table>
    <h2>Why the same number of links?</h2><p>Density is the first thing most network statistics respond to. Fixing it leaves the wiring as the only difference. It also rules some things out: trees and flat maps cannot have 4000 links on 1000 nodes, so rivers, roads and leaf veins are kept for a later collection.</p>
    <h2>Remaking a network</h2><p>Every network is a function of its name. The name seeds the random numbers, so the same name always gives the same network.</p><pre>n1000 build
n1000 verify

from n1000 import load
C = load()
C["${esc(S.meta[0].id)}"].to_nx()
C.array()        # 1000 × 1000 × 1000, true or false</pre>
    <p>Networks are stored in an order that means something, such as age or group. That gives the answer away, so use <code>load(shuffle=True)</code> when testing a method.</p></div>`;
}

// ---------- search, routes ----------
function wireSearch() {
  const q = $("#q"), box = $("#sr"); let sel = 0;
  const run = () => { const t = q.value.trim().toLowerCase(); if (!t) return box.hidden = true; const w = t.split(/\s+/);
    const H = [...S.fam.values()].map(f => { const a = f.title.toLowerCase(), b = (f.key + " " + (f.card.description || "") + (f.card.references || []).map(r => r.cite).join(" ")).toLowerCase(); return [f, w.every(x => a.includes(x)) ? 2 : w.every(x => a.includes(x) || b.includes(x)) ? 1 : 0]; }).filter(x => x[1]).sort((a, b) => b[1] - a[1]).slice(0, 14);
    sel = 0; box.innerHTML = H.map(([f], i) => `<a class="k-${f.letter} ${i ? "" : "sel"}" href="#/class/${f.code}/${f.key}"><b>${f.code}</b>${esc(f.title)}</a>`).join("") || "<p>Nothing found.</p>"; box.hidden = false; };
  q.oninput = run; q.onfocus = run;
  q.onkeydown = e => { const A = $$("#sr a"); if (e.key === "Escape") { q.blur(); box.hidden = true; } if (!A.length) return; if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); A[sel].classList.remove("sel"); sel = (sel + (e.key === "ArrowDown" ? 1 : -1) + A.length) % A.length; A[sel].classList.add("sel"); A[sel].scrollIntoView({ block: "nearest" }); } if (e.key === "Enter") { A[sel].click(); q.blur(); box.hidden = true; } };
  document.addEventListener("click", e => { if (!e.target.closest(".search") || e.target.closest("#sr a")) box.hidden = true; });
  document.addEventListener("keydown", e => { if (e.key === "/" && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) && !cur) { e.preventDefault(); q.focus(); } });
}
function route() {
  cancelAnimationFrame(tickRAF);
  const [path, id] = location.hash.replace(/^#\/?/, "").split("?"), [page, a, b] = path.split("/"); clearInterval(cubeTimer); onresize = null;
  $$("[data-nav]").forEach(x => x.classList.toggle("on", x.dataset.nav === (page === "class" ? "explore" : page)));
  const bar = $("#cbar"); bar.hidden = page !== "class"; bar.innerHTML = S.index.classes.map(c => `<a class="k-${c.letter} ${c.code === a ? "on" : ""}" href="#/class/${c.code}" title="${esc(c.title)}">${glyph(c.letter, "sm")}<b>${c.code}</b></a>`).join("");
  ({ explore, class: () => classPage(a), cube: cubePage, map: mapPage, quiz: () => quizPage(), data: dataPage }[page] || home)(); lazy();
  if (b && document.getElementById(b)) document.getElementById(b).scrollIntoView(); else scrollTo(0, 0);
  if (id && S.byId.has(id)) openNet(id); else if ($("#modal").open) $("#modal").close();
}
(async () => {
  $(".brand").innerHTML = logo() + "<span>networks</span>";
  try {
    [S.index, S.meta, S.embed] = await Promise.all([getJSON("data/index.json"), getJSON("data/meta.json"), getJSON("data/embed.json").catch(() => null)]);
    if (S.embed && S.embed.ids.join() !== S.meta.map(m => m.id).join()) S.embed = null;      // map of another build
    S.index.classes.forEach(c => { S.cls.set(c.code, c); c.families.forEach(f => { f.letter = c.letter; f.code = c.code; S.fam.set(f.name, f); }); });
    S.meta.forEach(m => S.byId.set(m.id, m));
  } catch (e) { $("#view").innerHTML = `<p class="lead">The data did not load (${esc(e.message)}). Serve this folder over http, for example with <code>python -m http.server -d site</code>.</p>`; return; }
  wireModal(); wireSearch(); addEventListener("hashchange", route); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", route); route();
})();
