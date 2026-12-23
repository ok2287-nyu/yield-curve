"use strict";
// Static version of the demo. Every animation is stored encrypted (AES-GCM, key from the password with PBKDF2-SHA256) and
// decrypted in this browser. Nothing leaves the page: there is no server code.

const $ = (s, r = document) => r.querySelector(s);
const slug = (t) => t.replace(/[^A-Za-z0-9]/g, "_").replace(/^_+|_+$/g, "");   // same rule as demo/ui_common.py
const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const STEPS = 20;                                                              // imagined steps (4 s)
const DEFAULT_MODELS = ["MAE-ViT v4", "CNN v4", "MAE-ViT anchor", "CNN anchor"];

let cfg = null;
let KEY = null;

// ---------------------------------------------------------------- crypto
async function deriveKey(password) {
  const material = await crypto.subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", salt: b64(cfg.kdf.salt), iterations: cfg.kdf.iterations, hash: "SHA-256" },
    material, { name: "AES-GCM", length: 256 }, false, ["decrypt"]);
}

async function decryptFile(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  if (!cfg.kdf) return r.arrayBuffer();                                        // a plain (not encrypted) build
  const buf = new Uint8Array(await r.arrayBuffer());
  return crypto.subtle.decrypt({ name: "AES-GCM", iv: buf.slice(0, 12) }, KEY, buf.slice(12));
}

// ---------------------------------------------------------------- unlock
async function unlock(password) {
  const key = await deriveKey(password);
  try {
    const r = await fetch("data/check.bin");
    const buf = new Uint8Array(await r.arrayBuffer());
    const plain = await crypto.subtle.decrypt({ name: "AES-GCM", iv: buf.slice(0, 12) }, key, buf.slice(12));
    if (new TextDecoder().decode(plain) !== "yield-curve-ok") return false;
  } catch (e) {
    return false;                                                              // wrong password: the tag does not verify
  }
  KEY = key;
  return true;
}

// ---------------------------------------------------------------- helpers
const fillSelect = (el, scenes) => { el.innerHTML = scenes.map((s) => `<option value="${s.window}">${s.label}</option>`).join(""); };

function checks(container, names, type, group, selected) {
  container.innerHTML = names.map((n) =>
    `<label><input type="${type}" ${type === "radio" ? `name="${group}"` : ""} value="${n}" ${selected.includes(n) ? "checked" : ""}> ${n}</label>`).join("");
}

const fmt = (v) => (v >= 0 ? "+" : "") + v.toFixed(2);                          // like Python's f"{x:+.2f}"

function gainTable(names, w) {
  const g = (n) => cfg.gains[`${w}|${n}`] || {};
  const shown = ["brake", "go"].filter((p) => names.some((n) => g(n)[p + "2"] != null));
  if (!shown.length) {
    return { html: "", note: "The lead-car gain cannot be measured in this scene (no lead car in the lane, or it is out of view or has faded). Compare the pictures instead, or pick scene 2582 or 7056." };
  }
  const head = `<tr><th>Model</th>${shown.map((p) => `<th>Lead-car gain, ${p}, 2 s</th>`).join("")}</tr>`;
  const rows = names.map((n) => `<tr><td>${n}</td>${shown.map((p) => `<td>${g(n)[p + "2"] != null ? fmt(g(n)[p + "2"]) : "n/a"}</td>`).join("")}</tr>`).join("");
  const missing = ["brake", "go"].filter((p) => !shown.includes(p));
  const note = missing.length
    ? `Not shown for ${missing.join(" and ")}: not measurable in this scene. The gain compares the plan with the human's own plan, so it is undefined when the ego moves almost the same under both (for example the human is already stopped), or when the lead car is out of view or has faded.`
    : "";
  return { html: `<table>${head}${rows}</table>`, note };
}

function describe(m) {
  const hits = ["front", "side", "rear"].filter((c) => m["col_" + c]);
  let crash = "no collision";
  if (hits.length) {
    const ts = hits.map((c) => m["t_" + c]).filter((t) => t != null);
    crash = `collision: ${hits.join("/")}` + (ts.length ? ` at ${Math.min(...ts).toFixed(1)} s` : "");
  }
  const prog = m.progress != null ? m.progress.toFixed(2) : "n/a";
  const gap = m.min_gap != null ? m.min_gap.toFixed(1) + " m" : "n/a";
  return `<b>${crash}</b> | episode ended: ${m.reason} after ${m.steps} steps | progress vs the human: ${prog} | minimum gap: ${gap}`;
}

const loadImage = (url) => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = url; });

// ---------------------------------------------------------------- the leash tab
let timer = null;

async function showLeash() {
  const w = $("#scene1").value;
  const names = [...document.querySelectorAll("#models1 input:checked")].map((i) => i.value);
  const status = $("#status1");
  if (!names.length) { status.textContent = "Select at least one model."; return; }
  clearTimeout(timer);
  status.textContent = cfg.kdf ? "Decrypting..." : "Loading...";
  try {
    const scale = names.length <= 3 ? 3 : 2;
    const dim = cfg.leash[String(scale)];
    const sheets = await Promise.all(names.map(async (n) => {
      const png = await decryptFile(`data/leash/${slug(n)}_w${w}_s${scale}.bin`);
      return createImageBitmap(new Blob([png], { type: "image/png" }));
    }));
    const footer = await loadImage(`data/footer_s${scale}.png`);
    const canvas = $("#canvas");
    canvas.width = dim.w;
    canvas.height = names.length * dim.h + footer.height;
    const ctx = canvas.getContext("2d");
    const T = dim.T, nWarm = T - STEPS;
    const dur = Array(T).fill(200); dur[0] = 600; dur[nWarm - 1] = 500; dur[T - 1] = 1500;
    let t = 0;
    const draw = () => {
      sheets.forEach((s, i) => ctx.drawImage(s, 0, t * dim.h, dim.w, dim.h, 0, i * dim.h, dim.w, dim.h));
      ctx.drawImage(footer, 0, names.length * dim.h);
      const wait = dur[t];
      t = (t + 1) % T;
      timer = setTimeout(draw, wait);
    };
    draw();
    status.textContent = "";
  } catch (e) {
    status.textContent = "That scene is not available in this pre-rendered version.";
    return;
  }
  const tab = gainTable(names, w);
  $("#table1").innerHTML = tab.html;
  $("#foot1").textContent = tab.note;
}

// ---------------------------------------------------------------- the drive tab
let driveUrl = null;

async function showDrive() {
  const w = $("#scene2").value;
  const model = (document.querySelector("#models2 input:checked") || {}).value;
  const ref = document.querySelector("input[name=ref]:checked").value;
  const status = $("#status2"), info = $("#info2"), img = $("#driveimg");
  const m = ((cfg.drives[model] || {})[w] || {})[ref];
  if (!m) {
    const avail = cfg.models.filter((n) => Object.values(cfg.drives[n] || {}).some((d) => d.reactive));
    img.removeAttribute("src");
    info.innerHTML = `<i>Not pre-rendered: reactive traffic is available for ${avail.join(", ")}; log replay for every model.</i>`;
    return;
  }
  status.textContent = cfg.kdf ? "Decrypting..." : "Loading...";
  const gif = await decryptFile(`data/drive/${slug(model)}_w${w}_${ref}.bin`);
  if (driveUrl) URL.revokeObjectURL(driveUrl);
  driveUrl = URL.createObjectURL(new Blob([gif], { type: "image/gif" }));
  img.src = driveUrl;
  info.innerHTML = describe(m);
  status.textContent = "";
}

// ---------------------------------------------------------------- start
async function start() {
  cfg = await (await fetch("data/config.json")).json();
  $("#attribution").innerHTML = cfg.html.attribution;
  $("#legend1").innerHTML = cfg.html.legend_models + cfg.html.legend_picture;
  $("#legend2").innerHTML = cfg.html.legend_models;
  fillSelect($("#scene1"), cfg.scenes);
  fillSelect($("#scene2"), cfg.scenes);
  checks($("#models1"), cfg.models, "checkbox", "m1", DEFAULT_MODELS);
  checks($("#models2"), cfg.models, "radio", "m2", ["MAE-ViT v4"]);
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    for (const id of ["leash", "drive", "about"]) $("#tab-" + id).hidden = id !== b.dataset.tab;
  }));
  $("#go1").addEventListener("click", showLeash);
  $("#go2").addEventListener("click", showDrive);
  if (!cfg.kdf) {                                                              // plain build: no password page
    $("#gate").hidden = true;
    $("#app").hidden = false;
    return;
  }
  $("#gateform").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const msg = $("#gatemsg");
    if (!window.crypto || !crypto.subtle) { msg.textContent = "This page needs a secure (https) connection."; return; }
    msg.textContent = "Checking...";
    if (await unlock($("#pw").value)) {
      $("#gate").hidden = true;
      $("#app").hidden = false;
      $("#pw").value = "";
    } else {
      msg.textContent = "Wrong password.";
    }
  });
}

start();
