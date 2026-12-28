"use strict";
// make3d portal front end. All URLs are relative so it works behind a path prefix (e.g. /make3d/).

const $ = (s, el = document) => el.querySelector(s);
const main = $("#main");
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const outUrl = p => "out/" + p.split("/").map(encodeURIComponent).join("/");
let timers = [], pageSubs = [];
const clearTimers = () => { timers.forEach(clearInterval); timers = []; pageSubs.forEach(f => bus.delete(f)); pageSubs = []; };

// Server-sent events: the portal pushes job and storyboard changes, so pages don't poll.
// listen() subscribes for the current page only (cleared on navigation).
const bus = new Set();
let events = null;
function connectEvents() {
  if (events) return;
  let opened = false;
  events = new EventSource("api/events");
  events.onopen = () => { if (opened) bus.forEach(f => f({ type: "reconnect" })); opened = true; };
  events.onmessage = e => { const ev = JSON.parse(e.data); bus.forEach(f => f(ev)); };
  events.onerror = () => {   // the browser retries by itself unless the server refused (e.g. logged out)
    if (events.readyState === EventSource.CLOSED) { events = null; setTimeout(() => { if (!$("#app").hidden) connectEvents(); }, 5000); }
  };
}
const listen = f => { bus.add(f); pageSubs.push(f); };

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  if (r.status === 401) { showLogin(); throw new Error("log in"); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

// In-page dialogs instead of the browser's confirm/alert/prompt: those can be switched off per
// site ("don't allow this site to prompt you again"), which made every delete silently do nothing.
function uiDialog({ text, input = null, ok = "OK", cancel = "Cancel", danger = false }) {
  return new Promise(resolve => {
    const d = document.createElement("dialog");
    d.className = "ui-dlg";
    d.innerHTML = `<form method="dialog" class="stack"><p>${esc(text).replace(/\n/g, "<br>")}</p>
      ${input != null ? `<input type="text" name="v" value="${esc(input)}" autocomplete="off">` : ""}
      <div class="row" style="justify-content:flex-end">${cancel ? `<button type="button" value="no">${esc(cancel)}</button>` : ""}
        <button type="submit" value="ok" class="${danger ? "primary danger-fill" : "primary"}">${esc(ok)}</button></div></form>`;
    document.body.appendChild(d);
    let done = false;
    const finish = v => { if (done) return; done = true; d.close(); d.remove(); resolve(v); };
    d.querySelector("form").onsubmit = e => { e.preventDefault(); finish(input != null ? d.querySelector("[name=v]").value : true); };
    d.querySelector("[value=no]")?.addEventListener("click", () => finish(input != null ? null : false));
    d.addEventListener("cancel", e => { e.preventDefault(); finish(input != null ? null : false); });   // Esc
    d.addEventListener("click", e => { if (e.target === d) finish(input != null ? null : false); });  // backdrop
    d.showModal();
    const field = d.querySelector("[name=v]");
    if (field) { field.focus(); field.select(); } else d.querySelector("[type=submit]").focus();
  });
}
const ask = (text, o = {}) => uiDialog({ text, ...o });                       // -> true / false
const askText = (text, value = "", o = {}) => uiDialog({ text, input: value, ...o });   // -> string / null
const tell = text => uiDialog({ text, cancel: null });

const fmtTime = t => t ? new Date(t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
function fmtDur(s) {
  if (s == null) return "";
  s = Math.round(s);
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${Math.floor(s / 3600)}h ${Math.floor(s % 3600 / 60)}m`;
}
// Time left, e.g. "about 12 min"; and the clock time it lands on
function fmtLeft(s) {
  if (s == null) return "";
  if (s < 45) return "under a minute";
  if (s < 3600) return `about ${Math.max(1, Math.round(s / 60))} min`;
  return `about ${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min`;
}
const fmtClock = s => new Date(Date.now() + s * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
// A running job's progress: bar, %, time left and what it's doing
function etaHtml(e, compact) {
  if (!e) return "";
  const pct = e.f != null ? Math.round(e.f * 100) : null;
  const left = e.left == null ? "time left unknown"
    : e.left < 5 && e.f != null && e.f < 0.99 ? "finishing (taking longer than usual)"
    : `${fmtLeft(e.left)} left`;
  const guess = e.basis === "history" ? " (estimate)" : "";
  return `<div class="eta${compact ? " compact" : ""}">${pct != null ? `<div class="bar" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><span style="width:${pct}%"></span></div>` : ""}
    <div class="small"><b>${pct != null ? pct + "%" : ""}</b> ${esc(left)}${guess}${e.left != null && e.left >= 60 ? ` · done around ${fmtClock(e.left)}` : ""}${e.msg ? ` <span class="muted">· ${esc(e.msg)}</span>` : ""}</div></div>`;
}

const fmtSize = n => n < 1024 ? `${n} B` : n < 1 << 20 ? `${(n / 1024).toFixed(0)} KB` : n < 1 << 30 ? `${(n / 1048576).toFixed(1)} MB` : `${(n / 1073741824).toFixed(1)} GB`;

// ------------------------------------------------------------------ forms

const F = {
  text: (k, label, o = {}) => ({ k, label, type: "text", ...o }),
  area: (k, label, o = {}) => ({ k, label, type: "area", ...o }),
  num: (k, label, o = {}) => ({ k, label, type: "num", ...o }),
  check: (k, label, o = {}) => ({ k, label, type: "check", ...o }),
  sel: (k, label, options, o = {}) => ({ k, label, type: "sel", options, ...o }),
  file: (k, label, o = {}) => ({ k, label, type: "file", ...o }),
  files: (k, label, o = {}) => ({ k, label, type: "files", ...o }),
  // One style menu: presets, style LoRAs ("lora:NAME"), and "Custom…" which shows a text box.
  // custom: where typed text goes (3D tools: "style_text"; picture tools: "style" itself).
  // loraStyle: the style sent with a LoRA ("none" in 3D, so no preset look fights the LoRA).
  style: (label, options, o = {}) => ({ k: "style", label, type: "style", options, custom: "style", ...o }),
};
// <option>s; an entry {group, items} becomes an <optgroup>
const optionsHtml = (options, value) => options.map(o => {
  if (o && o.group) return o.items.length ? `<optgroup label="${esc(o.group)}">${optionsHtml(o.items, value)}</optgroup>` : "";
  const [v, t] = Array.isArray(o) ? o : [o, o];
  return `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(t)}</option>`;
}).join("");

function fieldHtml(f) {
  const help = f.help ? `<span class="help">${esc(f.help)}</span>` : "";
  const cls = f.full ? "full" : "";
  const ph = f.ph ? ` placeholder="${esc(f.ph)}"` : "";
  const val = f.value != null ? ` value="${esc(f.value)}"` : "";
  switch (f.type) {
    case "text": return `<label class="${cls}">${esc(f.label)}${help}<input type="text" name="${f.k}"${ph}${val}${f.req ? " required" : ""}></label>`;
    case "area": return `<label class="full">${esc(f.label)}${help}<textarea name="${f.k}"${ph}${f.req ? " required" : ""}>${esc(f.value ?? "")}</textarea></label>`;
    case "num": return `<label class="${cls}">${esc(f.label)}${help}<input type="number" name="${f.k}"${ph}${val} step="${f.step ?? "any"}"${f.min != null ? ` min="${f.min}"` : ""}${f.max != null ? ` max="${f.max}"` : ""}></label>`;
    case "check": return `<label class="check ${cls}"><input type="checkbox" name="${f.k}"${f.value ? " checked" : ""}><span>${esc(f.label)}${help}</span></label>`;
    case "sel": return `<label class="${cls}">${esc(f.label)}${help}<select name="${f.k}">${optionsHtml(f.options, f.value)}</select></label>${f.note ? `<p class="notice small full" id="preset-note"></p>` : ""}`;
    case "style": return `<label class="${cls}">${esc(f.label)}${help}<select name="style" data-style>${optionsHtml(f.options, f.value)}<option value="custom">Custom…</option></select>
      <input type="text" name="${f.custom === "style" ? "style_custom" : f.custom}" maxlength="300" placeholder="${esc(f.customPh || "describe a look, e.g. gritty dark fantasy, oil painting")}" hidden></label>`;
    case "file": return `<label class="${cls}"><span data-lbl>${esc(f.label)}</span>${help}<input type="file" name="${f.k}" accept="image/png,image/jpeg,image/webp"></label>`;
    case "files": return `<label class="full">${esc(f.label)}${help}<input type="file" name="${f.k}" multiple accept="image/png,image/jpeg,image/webp"></label>`;
  }
}

const readFile = file => new Promise((res, rej) => {
  const r = new FileReader();
  r.onload = () => res({ filename: file.name, data: r.result });
  r.onerror = () => rej(r.error);
  r.readAsDataURL(file);
});

async function formValues(form, fields) {
  const v = {};
  for (const f of fields) {
    const el = form.elements[f.k];
    if (!el) continue;
    if (f.type === "style") {
      const text = form.elements[f.custom === "style" ? "style_custom" : f.custom].value.trim();
      if (el.value === "custom") { if (text) v[f.custom] = text; }
      else if (el.value.startsWith("lora:")) { v.lora = el.value.slice(5); if (f.loraStyle) v.style = f.loraStyle; }
      else if (el.value) v.style = el.value;
    }
    else if (f.type === "check") v[f.k] = el.checked;
    else if (f.type === "file") { if (el.files[0]) v[f.k] = await readFile(el.files[0]); }
    else if (f.type === "files") { v[f.k] = await Promise.all([...el.files].map(readFile)); }
    else if (el.value.trim() !== "") v[f.k] = el.value.trim();
  }
  return v;
}

// A form's fields: the ones that change what you get up front; fields with adv: "Group" in a
// closed "Advanced" section, under group headings. bindFields() wires it up after rendering.
function fieldsHtml(fields, key) {
  const basic = fields.filter(f => !f.adv), adv = fields.filter(f => f.adv);
  const groups = [...new Set(adv.map(f => f.adv))];
  return `<div class="grid basic">${basic.map(fieldHtml).join("")}</div>` + (adv.length ? `<details class="adv" data-key="${esc(key)}">
    <summary>Advanced <span class="adv-sum"></span></summary>
    ${groups.map(g => `<div class="adv-group"><h4>${esc(g)}</h4><div class="grid">${adv.filter(f => f.adv === g).map(fieldHtml).join("")}</div></div>`).join("")}</details>` : "");
}

function bindFields(form, fields) {
  // Style menus: "Custom…" shows the text box
  for (const sel of form.querySelectorAll("select[data-style]")) {
    const box = sel.parentElement.querySelector("input[type=text]");
    const sync = () => { box.hidden = sel.value !== "custom"; if (!box.hidden && document.activeElement === sel) box.focus(); };
    sel.addEventListener("change", sync); sync();
  }
  const det = form.querySelector("details.adv");
  if (!det) return () => {};
  const storeKey = "adv-open:" + det.dataset.key;
  try { det.open = localStorage.getItem(storeKey) === "1"; } catch { }
  det.addEventListener("toggle", () => { try { localStorage.setItem(storeKey, det.open ? "1" : "0"); } catch { } });
  // Closed, it still says what was changed, so nothing set in there goes unnoticed
  const adv = fields.filter(f => f.adv && form.elements[f.k]);
  const read = f => { const el = form.elements[f.k];
    return f.type === "check" ? el.checked : f.type === "file" || f.type === "files" ? el.files.length > 0 : el.value; };
  const show = f => { const el = form.elements[f.k];
    if (f.type === "check") return f.label;
    if (f.type === "file" || f.type === "files") return `${f.label}: ${[...el.files].map(x => x.name).join(", ")}`;
    const v = el.tagName === "SELECT" ? el.selectedOptions[0]?.textContent.split(":")[0] : el.value;
    return `${f.label}: ${v.length > 24 ? v.slice(0, 22) + "…" : v}`; };
  const start = new Map(adv.map(f => [f.k, read(f)]));
  const update = () => {
    const visible = f => !form.elements[f.k].closest("label").hidden;
    for (const g of det.querySelectorAll(".adv-group")) g.hidden = [...g.querySelectorAll(".grid > label")].every(l => l.hidden);
    const changed = adv.filter(f => visible(f) && read(f) !== start.get(f.k));
    det.querySelector(".adv-sum").textContent = changed.length ? `· ${changed.length} changed (${changed.map(show).join(", ")})` : "";
  };
  form.addEventListener("input", update); form.addEventListener("change", update); update();
  return update;
}

function toolPage({ title, intro, tool, fields, extra = {}, note, top = "", check }) {
  main.innerHTML = `<div class="stack">
    <div><h2>${esc(title)}</h2><p class="muted">${intro}</p></div>${top}
    ${note ? `<div class="notice small">${note}</div>` : ""}
    <form class="card stack" id="tool-form">${fieldsHtml(fields, tool)}
      <div class="row"><button class="primary" type="submit">Start</button><span class="error" id="form-err"></span></div>
    </form></div>`;
  const form = $("#tool-form");
  form.refreshAdv = bindFields(form, fields);
  form.onsubmit = async e => {
    e.preventDefault();
    const btn = form.querySelector("button[type=submit]");
    btn.disabled = true; $("#form-err").textContent = "";
    try {
      const values = await formValues(form, fields);
      check?.(values);   // throws with a message to show
      const job = await api(`api/run/${tool}`, { ...extra, ...values });
      location.hash = `#jobs/${job.id}`;
    } catch (err) { $("#form-err").textContent = err.message; btn.disabled = false; }
  };
}

let presetData = null;
// Text to 3D / Art to 3D: the style menu (presets, then style LoRAs) and the hands choice
async function styleFields(withArt) {
  presetData = presetData || await api("api/presets");
  const styleLoras = (await api("api/loras").catch(() => [])).filter(l => l.kind === "style" && l.base === "flux");
  const opts = Object.entries(presetData.styles || {}).map(([k, v]) => [k, `${v.label}: ${v.note}`]);
  if (withArt) opts.unshift(["art", "Keep my art's style"]);
  return [
    F.style("Style", [...opts, { group: "Your style LoRAs", items: styleLoras.map(l => ["lora:" + l.name, l.name]) }],
      { value: "game", custom: "style_text", loraStyle: "none",
        help: styleLoras.length ? "How the concept is drawn, and so how the model looks. Style LoRAs draw on this machine (slower)"
          : "How the concept is drawn, and so how the model looks. Train your own in Library › LoRAs" }),
    F.sel("hands", "Hands", [["separate", "Fingers apart: every finger gets a bone (games, animation)"],
                             ["natural", "Natural and relaxed: for stills, renders and prints"]],
      { adv: "Look", help: "Natural hands look better but fingers may touch, so a hand may get no finger bones" }),
  ];
}
// Asset types, grouped. "" = a character and "_prop" = an object, both with default settings.
async function presetOptions() {
  presetData = presetData || await api("api/presets");
  const of = kind => Object.entries(presetData.presets).filter(([, p]) => p.kind === kind).map(([k, p]) => [k, p.label]);
  return [{ group: "Characters (rigged)", items: [["", "Character (default settings)"], ...of("character")] },
          { group: "Objects (no rig)", items: [["_prop", "Object (default settings)"], ...of("prop")] }];
}

// Show the chosen preset's numbers as placeholders: empty fields use them, typed values override.
function presetHints(form) {
  const sel = form.elements.preset, note = $("#preset-note");
  const update = () => {
    const p = presetData.presets[sel.value], d = presetData.defaults;
    const set = (k, v) => { const el = form.elements[k]; if (!el) return;
      if (el.tagName === "SELECT") el.options[0].textContent = v ? `preset (${v})` : el.dataset.first;
      else el.placeholder = v ?? el.dataset.ph; };
    for (const k of ["tris", "tex", "resolution", "height"]) {
      const el = form.elements[k]; if (!el) continue;
      if (el.dataset.ph === undefined) el.dataset.ph = el.placeholder ?? "";
      if (el.tagName === "SELECT" && el.dataset.first === undefined) el.dataset.first = el.options[0].textContent;
      set(k, p ? p[k] : undefined);
    }
    const tpl = form.elements.template;
    if (tpl && form.dataset.tool === "make3d") {   // 3D form only; art3d picks its template from the art
      // Character-only settings make no sense for an object
      const prop = sel.value === "_prop" || p?.kind === "prop";
      for (const k of ["template", "hands", "no_rig", "body"]) if (form.elements[k]) form.elements[k].closest("label").hidden = prop;
      if (prop && form.elements.body) form.elements.body.value = "";
      if (p?.template && !tpl.value) { tpl.value = p.template; tpl.dataset.byPreset = "1"; }
      else if (!p?.template && tpl.dataset.byPreset) { tpl.value = ""; delete tpl.dataset.byPreset; }
    }
    if (note) note.textContent = p ? `${p.note}. ${p.tris.toLocaleString()} triangles, ${p.tex}px textures` +
      (p.kind === "prop" ? ", no rig." : ", rigged.") + " Change it under Advanced." : `Defaults: ${d.tris.toLocaleString()} triangles, ${d.tex}px textures.`;
    form.refreshAdv?.();
  };
  sel.onchange = update; update();
}

// The Clothes menu only means something for a template human
function syncOutfit(form) {
  const b = form.elements.body, o = form.elements.outfit;
  if (!b || !o) return;
  const f = () => { o.closest("label").hidden = b.value !== "human" || b.closest("label").hidden; };
  b.addEventListener("change", f); f();
  form.addEventListener("change", f);
}

let templateList = null;
// Style menu for pictures (2D, storyboard): picture looks, plus style LoRAs where they work
async function pictureStyle(styleLoras = [], o = {}) {
  presetData = presetData || await api("api/presets");
  const looks = Object.values(presetData.picture_styles || {}).map(v => [v.text, v.label]);
  return F.style("Style", [["", "None: just what the prompt says"], ...looks,
    { group: "Your style LoRAs", items: styleLoras.map(l => ["lora:" + l.name, l.name]) }],
    { value: "", customPh: "e.g. watercolour, pixel art, 35mm photo", ...o });
}

async function templateOptions() {
  templateList = templateList || await api("api/templates");
  return [["", "automatic"], ...templateList];
}

// ------------------------------------------------------------------ sections
// The menu has one item per thing you make; a section's ways of making it are a switch on its
// pages. SECTION maps each page to its menu item.
const SECTION = { art: "3d", annotate: "image", story: "video", lora: "library" };
const SWITCHES = {
  "3d": [["#3d", "From a description"], ["#art", "From an image"]],
  image: [["#image", "Draw a picture"], ["#annotate", "Describe a picture"]],
  video: [["#video", "One clip"], ["#story", "Plan a storyboard"], ["#video/story", "Render a storyboard"]],
  library: [["#library", "Files"], ["#lora", "LoRAs"]],
};
const sectionSwitch = (section, current) => `<div class="switch" role="tablist">${SWITCHES[section].map(([h, t]) =>
  `<a href="${h}" role="tab" class="${h === current ? "active" : ""}">${esc(t)}</a>`).join("")}</div>`;

// ------------------------------------------------------------------ pages

const pages = {
  async "3d"() {
    toolPage({
      title: "3D model", tool: "make3d", top: sectionSwitch("3d", "#3d"),
      intro: `Describe a character or object and pick what kind of asset it is. Flux draws a concept (characters in an A-pose), TRELLIS builds the mesh, Blender cleans, textures and rigs it. Expect 10–20 minutes for a character.`,
      check: v => {
        if (v.preset === "_prop") { delete v.preset; v.prop = true; }
        // Pick first: draw 2 concepts and stop (unless Variations asks for more), then build the chosen one
        if (v.concepts > 1) v.options = Number(v.concepts);   // draw them and stop, so you pick one
        delete v.concepts;
      },
      fields: [
        F.area("description", "Description", { req: true, ph: "a dwarf blacksmith with a leather apron and a braided red beard" }),
        F.sel("preset", "Asset type", await presetOptions(), { help: "Sets triangles, textures, detail and size", note: true }),
        F.sel("body", "Body", [["", "Generated: TRELLIS builds the whole shape (any character; 10–20 min)"],
                                ["human", "Template human: a real body shaped and painted to match (people; realistic; about 2 min)"]],
          { help: "Template humans have real eyes, teeth and face shapes and talk best as voice avatars; clothes and hair come from a small library for now" }),
        F.sel("outfit", "Clothes", [["library", "From the library: the nearest match (fast)"],
                                     ["generated", "The picture's own clothes: built by TRELLIS and fitted over the body (about 15 min more)"]],
          { help: "Template humans only. The library has about a dozen outfits; the picture's own clothes look like the concept" }),
        ...await styleFields(false),
        F.sel("concepts", "Concept", [["2", "Draw 2, I pick one, then build (recommended)"], ["4", "Draw 4, I pick one, then build"],
                                      ["1", "Draw 1 and build it straight away"]],
          { value: "2", help: "Drawing takes about a minute; picking one saves a 10–20 minute build of a concept you don't like" }),
        F.sel("template", "Pose template", await templateOptions(), { adv: "Body", help: "Body shape and pose" }),
        F.num("height", "Height (m)", { adv: "Body", min: 0.05, max: 50, ph: "1.8 / 1.0" }),
        F.sel("resolution", "TRELLIS resolution", [["", "default"], "512", "1024", "1536"], { adv: "Quality", help: "Default: 1024 characters, 512 objects" }),
        F.num("tris", "Triangle budget", { adv: "Quality", min: 500, max: 500000, step: 100, ph: "30000" }),
        F.sel("tex", "Texture size", [["", "default (2048)"], "512", "1024", "2048", "4096"], { adv: "Quality" }),
        F.text("name", "Name", { adv: "Run", help: "Output folder (default: from the description)" }),
        F.num("seed", "Seed", { adv: "Run", min: 0, step: 1, ph: "42" }),
        F.check("no_rig", "Skip rigging", { adv: "Run" }),
      ],
    });
    $("#tool-form").dataset.tool = "make3d";
    presetHints($("#tool-form"));
    syncOutfit($("#tool-form"));
  },

  async art(from) {
    const MODES = [["pose", "Character in any pose: redraw it in an A-pose"],
                   ["posed", "Character already in an A- or T-pose: use as-is"],
                   ["object", "Object or structure: use as-is"]];
    // From a concept/pose option in the library: it's already posed (or an object)
    let mode = "pose", made = null;
    if (from) {
      mode = "posed";
      const jobs = await api("api/jobs").catch(() => []);
      made = jobs.find(j => j.outdir === from.split("/")[0] && j.tool === "make3d");
      if (made && (made.form.prop || presetData?.presets[made.form.preset]?.kind === "prop")) mode = "object";
    }
    await presetOptions();
    toolPage({
      title: "3D model", tool: "art3d", extra: from ? { from } : {}, top: sectionSwitch("3d", "#art"),
      check: v => {   // one menu for how many redraws and who picks
        if (v.concepts === "pick3") Object.assign(v, { options: 3, stop: true });
        if (v.concepts === "pick6") Object.assign(v, { options: 6, stop: true });
        delete v.concepts;
      },
      intro: "Start from your own image. Character art in any pose is described by the vision model and redrawn in an A- or T-pose in your style, and the best candidate goes on to 3D. Art that's already posed, and objects, go straight to 3D.",
      note: from ? `Using <b>${esc(from)}</b> from the library. <a href="#art">Upload a different image instead</a><br><img src="${outUrl(from)}" alt="" style="max-height:220px;margin-top:8px;border-radius:6px">` : "",
      fields: [
        ...(from ? [] : [F.file("art", "Image")]),
        F.sel("mode", "What is it?", MODES, { value: mode, full: true }),
        F.sel("preset", "Asset type", [], { help: "Sets triangles, textures and detail", note: true }),
        F.sel("body", "Body", [["", "Generated: TRELLIS builds the whole shape (any character; 10–20 min)"],
                                ["human", "Template human: a real body shaped and painted to the picture (people; realistic; about 2 min)"]],
          { help: "Template humans have real eyes, teeth and face shapes and talk best as voice avatars; clothes and hair come from a small library for now" }),
        F.sel("outfit", "Clothes", [["library", "From the library: the nearest match (fast)"],
                                     ["generated", "The picture's own clothes: built by TRELLIS and fitted over the body (about 15 min more)"]],
          { help: "Template humans only. The library has about a dozen outfits; the picture's own clothes look like the concept" }),
        F.file("front", "Front photo of the face (optional)", { help: "Template humans only. A real photo looking at the camera, brows and eyes clear, mouth closed: the face is fitted to it and painted from it" }),
        F.file("side", "Side photo of the head (optional)", { help: "Template humans only. Shapes the profile and where the hair falls. Hair off the face works best; a tilted head is fine" }),
        ...await styleFields(true),
        F.sel("concepts", "Pose redraw", [["auto", "Draw 3, use the best one automatically"], ["pick3", "Draw 3, I pick one, then build"],
                                          ["pick6", "Draw 6, I pick one, then build"]],
          { value: "auto", help: "Your art redrawn in an A-pose. Picking yourself means coming back after about a minute" }),
        F.text("hint", "Hint", { adv: "Look", full: true, help: "Correct anything the vision model gets wrong, e.g. 'she carries a bow on her back'" }),
        F.check("face", "Match the face closely", { adv: "Look", help: "Gives the redraw a close-up of the face and checks each candidate's likeness. About a minute slower. Only use for real people who have agreed to it." }),
        F.sel("pose", "Pose", [["a", "A-pose (recommended)"], ["t", "T-pose"]], { adv: "Body" }),
        F.sel("template", "Pose template", await templateOptions(), { adv: "Body", help: "Default: picked from the art (build)" }),
        F.num("height", "Height (m)", { adv: "Body", min: 0.05, max: 50, ph: "1.8 / 1.0" }),
        F.num("tris", "Triangle budget", { adv: "Quality", min: 500, max: 500000, step: 100, ph: "30000" }),
        F.sel("tex", "Texture size", [["", "default (2048)"], "512", "1024", "2048", "4096"], { adv: "Quality" }),
        F.text("name", "Name", { adv: "Run", help: from ? `Default: ${from.startsWith("images/") ? from.split("/")[1] : from.split("/")[0]}` : "Default: from the file name" }),
        F.num("seed", "Seed", { adv: "Run", min: 0, step: 1, ph: "42" }),
      ],
    });
    const form = $("#tool-form");
    const sync = () => {
      const m = form.elements.mode.value;
      // Redraw-only fields
      const human = form.elements.body.value === "human";
      for (const k of ["pose", "template", "hint", "options", "stop", "face", "style", "hands", "concepts"]) { const el = form.elements[k]; if (el) el.closest("label").hidden = m !== "pose" || human; }
      form.elements.body.closest("label").hidden = m === "object";
      form.elements.side.closest("label").hidden = m === "object" || !human;
      form.elements.front.closest("label").hidden = m === "object" || !human;
      if (m === "object") form.elements.body.value = "";
      // Asset types that fit: characters or objects
      const kind = m === "object" ? "prop" : "character", sel = form.elements.preset, keep = sel.value;
      sel.innerHTML = [["", "custom / default"], ...Object.entries(presetData.presets).filter(([, p]) => p.kind === kind).map(([k, p]) => [k, p.label])]
        .map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
      sel.value = [...sel.options].some(o => o.value === keep) ? keep : "";
      sel.onchange?.();
      form.refreshAdv();
    };
    form.elements.mode.addEventListener("change", sync);
    form.elements.body.addEventListener("change", sync);
    syncOutfit(form);
    // A concept picked from Text to 3D: build it with the settings that job was given
    if (made) for (const k of ["preset", "height", "tris", "tex", "body"]) {
      const v = made.form[k], el = form.elements[k];
      if (v && el && (el.tagName !== "SELECT" || [...el.options].some(o => o.value === String(v)))) el.value = v;
    }
    sync();
    presetHints(form);
    form.refreshAdv();
  },

  async image(from) {
    const loras = await api("api/loras").catch(() => []);   // [{name, kind, base, trigger, ...}]
    const styleLoras = loras.filter(l => l.kind === "style"), charLoras = loras.filter(l => l.kind !== "style");
    toolPage({
      title: "Images", tool: "makeimage", extra: from ? { from } : {}, top: sectionSwitch("image", "#image"),
      intro: `Describe a picture and Flux draws it: scenes, props, backgrounds, posters, anything. About 30 seconds an image. Add reference images (under Advanced) to copy a character, object or style from them, or to change one. For game characters with sprites and portraits, use <a href="#2d">2D characters</a>.`,
      note: from ? `Editing <b>${esc(from)}</b> from the library: it's image 1. Say what to change, e.g. "make it night, keep everything else". <a href="#image">Start a new picture instead</a><br><img src="${outUrl(from)}" alt="" style="max-height:220px;margin-top:8px;border-radius:6px">` : "",
      check: v => { if (v.lora && v.char_lora) throw new Error("pick either a style LoRA or a character/object LoRA, not both");
                    if (v.char_lora) { v.lora = v.char_lora; } delete v.char_lora; },
      fields: [
        F.area("prompt", "Prompt", { req: true, full: true,
          ph: from ? "the same scene at night, lanterns lit, keep everything else" : "a lighthouse on a cliff in a storm, waves crashing, dramatic sky",
          help: `What to draw. Type < to put a 3D model from your library in the picture. With reference images, call them image 1, image 2…${charLoras.length ? " With a character or object LoRA picked, write its name (e.g. " + esc(charLoras[0].name) + ") where it goes." : ""}` }),
        await pictureStyle(styleLoras),
        F.sel("shape", "Shape", [["square", "Square 1024×1024"], ["portrait", "Portrait 832×1216"], ["landscape", "Landscape 1216×832"],
                                 ["wide", "Wide 1344×768"], ["tall", "Tall 768×1344"]]),
        F.files("images", from ? "More reference images" : "Reference images", { adv: "References", help: `Optional: copy a character, object or style from them. Numbered image ${from ? 2 : 1}, ${from ? 3 : 2}… in file-name order` }),
        ...(charLoras.length ? [F.sel("char_lora", "Character or object LoRA", [["", "none"], ...charLoras.map(l => [l.name, `${l.name} (${l.kind})`])], { adv: "References", help: "A character or object you trained (Library › LoRAs). Slower: renders on this machine" })] : []),
        ...(from ? [] : [F.sel("model", "Model", [["flux", "Flux.2 Klein (default)"], ["zimage", "Z-Image Turbo NSFW"], ["chroma", "Chroma1-HD Flash"]],
          { adv: "Model", help: "Flux: all-round, the only one for edits, references and character LoRAs. Z-Image: photoreal, uncensored, about 1 min an image. Chroma: art styles, uncensored, slowest (about 2 min an image)" })]),
        F.num("count", "Variations", { adv: "Run", min: 1, max: 8, step: 1, ph: "4", value: 4 }),
        F.text("name", "Name", { adv: "Run", help: "Output folder (default: from the prompt). Re-using a name adds to that set" }),
        F.num("seed", "Seed", { adv: "Run", min: 0, step: 1, ph: "random", help: "Set one to repeat a result" }),
      ],
    });
    const tf = $("#tool-form");
    attachRefPicker(tf.elements.prompt);
    // Z-Image and Chroma draw from text only: hide reference images. LoRAs: only those trained for
    // the chosen model (Z-Image/Chroma have style and object LoRAs only; the server checks this too)
    // Z-Image and Chroma draw from text only: hide reference images. LoRAs: only those trained for
    // the chosen model (Z-Image/Chroma take style and object LoRAs only; the server checks this too)
    const msel = tf.elements.model, ssel = tf.elements.style, csel = tf.elements.char_lora;
    const sync = () => {
      const model = msel ? msel.value : "flux", flux = model === "flux";
      if (tf.elements.images) { tf.elements.images.closest("label").hidden = !flux; if (!flux) tf.elements.images.value = ""; }
      const fits = l => l && l.base === model && (flux || ["style", "object"].includes(l.kind));
      const filter = (sel, val) => {
        [...sel.options].forEach(o => { const name = val(o); if (!name) return; o.hidden = o.disabled = !fits(loras.find(l => l.name === name)); });
        if (sel.selectedOptions[0]?.disabled) sel.value = "";
      };
      filter(ssel, o => o.value.startsWith("lora:") && o.value.slice(5));
      const grp = ssel.querySelector("optgroup"); if (grp) grp.hidden = ![...grp.children].some(o => !o.hidden);
      if (csel) { filter(csel, o => o.value); csel.closest("label").hidden = !charLoras.some(fits); if (csel.closest("label").hidden) csel.value = ""; }
      ssel.dispatchEvent(new Event("change"));
    };
    if (msel) msel.addEventListener("change", sync);
    sync();
  },

  async video(arg) {
    const switcher = which => sectionSwitch("video", which === "story" ? "#video/story" : "#video");
    const gpuNote = "Video always renders on this machine's GPU, even when Lemonade is elsewhere.";
    if (arg === "story" || arg?.startsWith("story/")) return videoFromStoryboard(arg.slice(6), switcher("story"), gpuNote);
    toolPage({
      title: "Video", tool: "makevideo", top: switcher("prompt"),
      intro: "LTX-2.3 makes one clip with matching audio from a prompt, optionally starting from an image (and ending on another). For a longer scene with several shots, make it from a storyboard.",
      note: gpuNote + " About 6 minutes per 5 seconds at full size; drafts take 1–2 minutes.",
      fields: [
        F.area("prompt", "Prompt", { req: true, ph: "The <knight> warms his hands at a campfire at night, sparks rising. Sound: crackling fire, wind in the trees." , help: "Describe the motion and the sounds you want. Type < to put a 3D model from your library in the shot: Flux draws the start frame with it, so say how the shot starts (\"sword lowered, he slowly raises it\")." }),
        F.num("seconds", "Seconds", { min: 1, max: 20, ph: "5" }),
        F.file("image", "Start image", { help: "Optional" }),
        F.check("draft", "Draft", { help: "512x320, 2 seconds, 1–2 minutes" }),
        F.file("end_image", "End image", { adv: "Frames", help: "Needs a start image" }),
        F.text("size", "Size", { adv: "Frames", ph: "768x512", help: "WxH, multiples of 32" }),
        F.check("no_audio", "No audio", { adv: "Run" }),
        F.text("name", "Name", { adv: "Run" }),
        F.num("seed", "Seed", { adv: "Run", min: 0, step: 1, ph: "42" }),
      ],
    });
    const vf = $("#tool-form");
    attachRefPicker(vf.elements.prompt);
    const startHelp = () => { vf.elements.image.closest("label").querySelector("[data-lbl]").textContent =
      /<[\w-]+>/.test(vf.elements.prompt.value) ? "Start image (replaces the one drawn from <references>)" : "Start image"; };
    vf.elements.prompt.addEventListener("input", startHelp);
  },

  async sound() {
    toolPage({
      title: "Sound effects and music", tool: "makesound",
      intro: "Sound effects with MOSS-SoundEffect (about 3 minutes each), music and songs with ACE-Step (seconds).",
      fields: [
        F.area("prompt", "Sound, or music style", { req: true, ph: "a heavy wooden door creaking open in a stone hall", help: "For music: genre, mood, tempo, instruments, voice." }),
        F.check("music", "Music"),
        F.num("seconds", "Seconds", { min: 1, max: 240, ph: "5 / 30" }),
        F.area("lyrics", "Lyrics", { adv: "Music", help: "Music only. Use [verse], [chorus] lines to structure it." }),
        F.text("language", "Lyrics language", { adv: "Music", ph: "en" }),
        F.num("takes", "Variations", { adv: "Run", min: 1, max: 5, step: 1, ph: "1" }),
        F.text("name", "Name", { adv: "Run" }),
        F.num("seed", "Seed", { adv: "Run", min: 0, step: 1, ph: "42" }),
      ],
    });
  },

  async story(name) {
    if (name) return storyPage(name);
    const lib = await api("api/library");
    const stories = lib.filter(x => x.kind === "story");
    const fields = [
      F.text("name", "Name", { req: true, ph: "knight-vs-dragon" }),
      F.area("idea", "What happens", { req: true, ph: "a <knight> fights a <goblin> in a ruined castle courtyard at dusk", help: "Type < to cast a 3D model from your library: its A-pose sheet keeps the character looking the same in every shot." }),
      F.num("seconds", "Length (s)", { min: 5, max: 120, ph: "30", help: "A target: each beat gets the time it needs, so the plan may come out shorter" }),
      await pictureStyle([], { customPh: "e.g. hand-painted fantasy art, soft light" }),
      F.files("refs", "Other reference images", { adv: "Cast", help: "For characters that aren't in the library. Name each file after its placeholder: dragon.png for <dragon>." }),
      F.check("continuous", "One continuous take", { adv: "Shots", help: "Old mode: no cuts, a keyframe every few seconds. Leave off for a shot list with cuts (much better results)" }),
      F.num("every", "Keyframe every (s)", { adv: "Shots", min: 2, max: 10, ph: "5", help: "One continuous take only" }),
      F.num("tries", "Variations per keyframe", { adv: "Run", help: "Redraws of each shot's first frame; the best is kept", min: 1, max: 5, step: 1, ph: "3" }),
      F.num("seed", "Seed", { adv: "Run", min: 0, step: 1, ph: "42" }),
      F.check("force", "Replace if it exists", { adv: "Run" }),
    ];
    main.innerHTML = `<div class="stack">
      <div><h2>Video</h2><p class="muted">Plan a film as a shot list (wides, close-ups, inserts and reactions, 2–6 s each), check each shot's first frame and the timed animatic, then render every shot and cut them together with sound.</p></div>
      ${sectionSwitch("video", "#story")}
      ${stories.length ? `<div class="tiles">${stories.map(tile).join("")}</div>` : ""}
      <form class="card stack" id="tool-form"><h3>New storyboard</h3>${fieldsHtml(fields, "storyboard")}
        <div class="row"><button class="primary" type="submit">Plan and draw shots</button><span class="error" id="form-err"></span></div>
      </form></div>`;
    if (stories.length) bindItemButtons(main.querySelector(".tiles"), () => pages.story());
    const form = $("#tool-form");
    bindFields(form, fields);
    const uploads = () => [...form.elements.refs.files].map(f => f.name.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, ""));
    const refresh = await attachRefPicker(form.elements.idea, { uploads });
    form.elements.refs.addEventListener("change", refresh);
    form.onsubmit = async e => {
      e.preventDefault();
      $("#form-err").textContent = "";
      try {
        const job = await api("api/run/storyboard", { step: "new", ...await formValues(form, fields) });
        location.hash = `#jobs/${job.id}`;
      } catch (err) { $("#form-err").textContent = err.message; }
    };
  },

  async jobs(id) {
    if (id) return jobPage(id);
    const draw = async () => {
      const jobs = await api("api/jobs");
      const body = jobs.length ? jobs.map(j => `<tr class="link" data-id="${esc(j.id)}">
          <td><span class="status ${j.status}">${j.status}</span></td>
          <td class="title">${esc(j.title)}${j.status === "running" ? etaHtml(j.eta, true)
            : j.status === "queued" && j.eta?.left != null ? `<div class="small muted">takes ${fmtLeft(j.eta.left)} (estimate)</div>` : ""}</td>
          <td class="muted small">${fmtTime(j.created)}</td>
          <td class="muted small">${fmtDur((j.ended || (j.started && Date.now() / 1000)) - j.started)}</td></tr>`).join("")
        : `<tr><td colspan="4" class="muted">Nothing yet.</td></tr>`;
      const finished = jobs.filter(j => !["running", "queued"].includes(j.status)).length;
      const active = jobs.filter(j => j.status === "running" || j.status === "queued");
      const waiting = active.filter(j => j.status === "queued").length;
      const known = active.every(j => j.eta?.left != null);
      const left = active.reduce((t, j) => t + (j.eta?.left || 0), 0);
      const summary = active.length ? `<div class="notice queue-sum"><b>${active.length - waiting} running${waiting ? `, ${waiting} waiting` : ""}</b>
        · ${known ? `${fmtLeft(left)} left in total${left >= 60 ? ` · all done around <b>${fmtClock(left)}</b>` : ""}` : `${left ? `at least ${fmtLeft(left)} left` : "time left unknown"}`}</div>` : "";
      main.innerHTML = `<div class="row spread"><h2 style="margin:0">Jobs</h2>
          ${finished ? `<span class="row" style="gap:6px"><select id="clear-which" style="width:auto;margin:0" aria-label="which jobs to clear">
            <option value="finished">All finished jobs</option><option value="failed">Failed and cancelled</option><option value="older">Finished over a week ago</option></select>
            <button class="small" id="clear-go">Clear</button></span>` : ""}</div>
        <p class="muted" style="margin-top:10px">One job runs at a time, the rest wait their turn. Jobs carry on if you close the page. Clearing removes jobs from this list with their logs; what they made stays in the <a href="#library">library</a>.</p>
        ${summary}<div class="card"${summary ? ' style="margin-top:12px"' : ""}><table class="jobs"><thead><tr><th>Status</th><th>Job</th><th>Started</th><th>Took</th></tr></thead><tbody>${body}</tbody></table></div>`;
      main.querySelectorAll("tr.link").forEach(tr => tr.onclick = () => location.hash = `#jobs/${tr.dataset.id}`);
      const go = $("#clear-go");
      if (go) go.onclick = async () => {
        const sel = $("#clear-which"), which = sel.value, label = sel.selectedOptions[0].textContent.toLowerCase();
        const { count } = await api("api/jobs/clear", { which, dry_run: true });
        if (!count) { tell(`No ${label} to clear.`); return; }
        if (!await ask(`Remove ${count} job${count > 1 ? "s" : ""} (${label}) and their logs from the list?\n\nWhat they made stays in the library.`, { ok: "Remove", danger: true })) return;
        await api("api/jobs/clear", { which });
        draw(); updateBadge();
      };
      return jobs.some(j => j.status === "running" || j.status === "queued");
    };
    await draw();
    listen(ev => { if (ev.type === "job" || ev.type === "jobs-removed" || ev.type === "reconnect") draw(); });
    // progress moves between job events: refresh while something is active (not while a dialog
    // or the clear menu is in use)
    timers.push(setInterval(async () => {
      if (document.activeElement?.id === "clear-which") return;
      const jobs = await api("api/jobs").catch(() => []);
      if (jobs.some(j => j.status === "running" || j.status === "queued")) draw();
    }, 5000));
  },

  async library(path) {
    if (path) return folderPage(path);
    const lib = await api("api/library");
    const kinds = [["", "All"], ["model", "3D"], ["video", "Video"], ["sound", "Sound"], ["story", "Storyboards"], ["image", "Images"], ["2d", "2D characters"]];
    main.innerHTML = `<div class="stack"><h2>Library</h2>
      <div class="row spread">${sectionSwitch("library", "#library")}<select id="kind" style="width:auto;margin:0" aria-label="show">${kinds.map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select></div>
      <div class="tiles" id="tiles"></div></div>`;
    const draw = () => {
      const k = $("#kind").value;
      const items = lib.filter(x => !k || x.kind === k);
      $("#tiles").innerHTML = items.length ? items.map(tile).join("") : `<p class="muted">Nothing here yet.</p>`;
    };
    $("#kind").onchange = draw; draw();
    bindItemButtons($("#tiles"), () => pages.library());
    listen(ev => { if (ev.type === "library" || (ev.type === "job" && ev.status !== "queued" && ev.status !== "running")) api("api/library").then(l => { lib.splice(0, lib.length, ...l); draw(); }); });
  },

  async settings() { settingsPage(); },
};

const ICON = { model: "◆", video: "▶", sound: "♪", story: "▦", "2d": "✦", image: "▣" };
const KIND = { model: "3D", video: "Video", sound: "Sound", story: "Storyboard", "2d": "2D character", image: "Images" };
function tile(x) {
  const href = x.kind === "story" ? `#story/${encodeURIComponent(x.name)}` : x.kind === "2d" ? `#2d/${encodeURIComponent(x.name)}` : `#library/${x.path}`;
  const bg = x.thumb ? ` style="background-image:url('${outUrl(x.thumb)}')"` : "";
  return `<div class="tile"><a href="${href}"><div class="thumb"${bg}>${x.thumb ? "" : ICON[x.kind]}</div></a>
    <div class="cap"><a href="${href}"><b>${esc(x.name)}</b><span class="kind">${KIND[x.kind]} · ${fmtTime(x.mtime)}</span></a>
    ${itemButtons(x.path, x.name)}</div></div>`;
}

// Rename / delete for a library item (a top-level output folder)
function itemButtons(path, name) {
  return `<span class="item-actions"><button class="ghost small" data-act="rename" data-path="${esc(path)}" data-name="${esc(name)}" title="Rename">Rename</button>` +
    `<button class="ghost small danger" data-act="delete" data-path="${esc(path)}" data-name="${esc(name)}" title="Move to the trash">Delete</button></span>`;
}

// One handler for every rename/delete button on the page. onDone(newPath|null) after a change.
function bindItemButtons(root, onDone) {
  root.addEventListener("click", async e => {
    const b = e.target.closest("button[data-act]");
    if (!b) return;
    e.preventDefault();
    const { act, path, name } = b.dataset;
    try {
      if (act === "rename") {
        const n = await askText(`New name for "${name}" (letters, numbers, dashes):`, name, { ok: "Rename" });
        if (!n || n.trim() === name) return;
        const r = await api("api/library/rename", { path, name: n });
        onDone(r.path, r.name);
      } else {
        if (!await ask(`Move "${name}" and all its files to the trash?\nYou can restore it from your file manager's Trash on the portal machine.`, { ok: "Move to trash", danger: true })) return;
        await api("api/library/delete", { path });
        onDone(null);
      }
    } catch (err) { tell(err.message); }
  });
}

// ------------------------------------------------------------------ <name> reference picker

// Typing "<" in a prompt opens a list of 3D models in the library; picking one inserts <name>.
// Under the box, each <name> in the text shows the image that will be used for it.
let refList = null;
async function attachRefPicker(ta, { uploads } = {}) {
  refList = refList || await api("api/refs").catch(() => []);
  const label = ta.closest("label");
  label.style.position = "relative";
  const menu = document.createElement("div");
  menu.className = "refpick"; menu.hidden = true; menu.setAttribute("role", "listbox");
  const chips = document.createElement("div");
  chips.className = "refchips";
  label.after(chips);
  label.appendChild(menu);
  let items = [], sel = 0, start = -1;

  const query = () => {
    const before = ta.value.slice(0, ta.selectionStart);
    const m = before.match(/<([\w-]*)$/);
    return m ? { q: m[1].toLowerCase(), at: before.length - m[0].length } : null;
  };
  const draw = () => {
    menu.innerHTML = items.length ? items.map((r, i) =>
      `<div class="opt${i === sel ? " sel" : ""}" role="option" data-i="${i}"><img src="${outUrl(r.image)}" alt=""><span>${esc(r.name)}</span></div>`).join("")
      : `<div class="empty">No 3D model matches. Make one first, or rename one in the Library.</div>`;
  };
  const open = () => {
    const q = query();
    if (!q) { menu.hidden = true; return; }
    start = q.at;
    items = refList.filter(r => r.name.includes(q.q)).sort((a, b) => a.name.startsWith(q.q) ? -1 : b.name.startsWith(q.q) ? 1 : 0);
    sel = 0; draw(); menu.hidden = false;
  };
  const pick = r => {
    const end = ta.selectionStart, after = ta.value.slice(end);
    const ins = `<${r.name}>` + (/^[\s.,!?;:]/.test(after) ? "" : " ");
    ta.value = ta.value.slice(0, start) + ins + after;
    ta.selectionStart = ta.selectionEnd = start + ins.length;
    menu.hidden = true; ta.focus(); update();
  };
  const update = () => {
    const names = [...new Set([...ta.value.matchAll(/<([\w-]+)>/g)].map(m => m[1]))];
    const up = uploads ? uploads() : [];
    chips.innerHTML = names.map(n => {
      const r = refList.find(x => x.name === n.toLowerCase());
      if (up.includes(n.toLowerCase())) return `<span class="chip"><b>&lt;${esc(n)}&gt;</b> your uploaded image</span>`;
      return r ? `<span class="chip"><img src="${outUrl(r.image)}" alt=""><b>&lt;${esc(n)}&gt;</b> from the library</span>`
               : `<span class="chip bad"><b>&lt;${esc(n)}&gt;</b> no 3D model with this name${uploads ? ` (or upload ${esc(n)}.png below)` : ""}</span>`;
    }).join("");
  };
  ta.addEventListener("input", () => { open(); update(); });
  ta.addEventListener("click", open);
  ta.addEventListener("keydown", e => {
    if (menu.hidden) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault(); sel = (sel + (e.key === "ArrowDown" ? 1 : -1) + items.length) % Math.max(items.length, 1); draw();
    } else if ((e.key === "Enter" || e.key === "Tab") && items[sel]) { e.preventDefault(); pick(items[sel]); }
    else if (e.key === "Escape") { menu.hidden = true; }
  });
  ta.addEventListener("blur", () => setTimeout(() => { menu.hidden = true; }, 150));
  menu.addEventListener("mousedown", e => {
    const o = e.target.closest(".opt");
    if (o) { e.preventDefault(); pick(items[+o.dataset.i]); }
  });
  update();
  return update;
}

// ------------------------------------------------------------------ outputs

let mvLoaded = false;
function loadModelViewer() {
  if (mvLoaded) return; mvLoaded = true;
  const s = document.createElement("script");
  s.type = "module";
  s.src = "https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js";
  document.head.appendChild(s);
}

function mediaHtml(rel, name, size, mtime) {
  // ?v=<mtime> on what the page plays: a re-rendered file keeps its name, and browsers cache
  // video in byte ranges, so without it they can splice the old file's pieces into the new one
  const url = outUrl(rel), dl = `<a href="${url}?dl=1" download>download</a>`
    + (/\.(png|jpe?g|webp)$/i.test(name) ? ` · <a href="#annotate/${esc(rel)}">annotate</a>` : "");
  const src = mtime ? `${url}?v=${Math.round(mtime)}` : url;
  const ext = name.toLowerCase().split(".").pop();
  const pick = /^(concept|pose)-option-\d+\.(png|jpe?g|webp)$/i.test(name) ? `<a class="pick" href="#art/${esc(rel)}">Make 3D from this</a>`
    : /^images\/[^/]+\/[^/]+\.(png|jpe?g|webp)$/i.test(rel) ? `<div class="picks"><a class="pick" href="#image/${esc(rel)}">Edit this</a><a class="pick" href="#art/${esc(rel)}">Make 3D</a></div>` : "";
  const cap = `<div class="cap"><span>${esc(name)}</span><span class="muted">${size != null ? fmtSize(size) + " · " : ""}${dl}</span></div>${pick}`;
  if (["png", "jpg", "jpeg", "webp"].includes(ext)) return `<div class="media"><a href="${src}" target="_blank"><img loading="lazy" src="${src}" alt="${esc(name)}"></a>${cap}</div>`;
  if (["webm", "mp4", "ogv"].includes(ext)) return `<div class="media wide"><video controls preload="metadata" src="${src}"></video>${cap}</div>`;
  if (["wav", "ogg", "mp3"].includes(ext)) return `<div class="media"><audio controls preload="none" src="${src}"></audio>${cap}</div>`;
  if (ext === "glb") { loadModelViewer(); return `<div class="media wide"><model-viewer src="${url}" camera-controls auto-rotate shadow-intensity="1" alt="${esc(name)}"></model-viewer>${cap}</div>`; }
  return null;
}

function rankFiles(files) {
  // Final results first: rigged GLB, finished videos/sounds, then images
  const score = f => {
    const n = f.name.toLowerCase();
    if (n.endsWith(".glb") && n !== "raw.glb") return 0;
    if (n.endsWith(".webm") || n.endsWith(".mp4")) return n.includes("-animatic.") ? 1.5 : 1;   // the animatic is stills
    if (n.endsWith(".ogg") || n.endsWith(".wav")) return 2;
    if (n === "preview.png" || n === "storyboard.png" || n === "pose-options.png") return 3;
    return 5;
  };
  return [...files].sort((a, b) => score(a) - score(b) || a.name.localeCompare(b.name));
}

async function outputsHtml(rel) {
  let files;
  try { files = await api(outUrl(rel) + "/"); } catch { return `<p class="muted">No output yet.</p>`; }
  files = rankFiles(files);
  // .ogv duplicates the .webm in browsers; .mkv/.avi are intermediates
  const shown = files.filter(f => !f.dir && !/\.(ogv|mkv|avi|key)$/i.test(f.name));
  const previews = [], others = [];
  let glbShown = false;
  for (const f of shown) {
    const isRawGlb = f.name.toLowerCase() === "raw.glb";
    const h = (isRawGlb && glbShown) ? null : mediaHtml(`${rel}/${f.name}`, f.name, f.size, f.mtime);
    if (h) { previews.push(h); if (f.name.endsWith(".glb")) glbShown = true; } else others.push(f);
  }
  const rest = [...others, ...files.filter(f => f.dir || /\.(ogv|mkv|avi)$/i.test(f.name))];
  return `${previews.length ? `<div class="media-grid">${previews.join("")}</div>` : ""}
    ${rest.length ? `<h3 style="margin-top:18px">Other files</h3><div class="files">${rest.map(f => f.dir
      ? `<a href="#library/${rel}/${encodeURIComponent(f.name)}">${esc(f.name)}/</a>`
      : `<a href="${outUrl(rel + "/" + f.name)}?dl=1" download>${esc(f.name)} <span class="muted small">${fmtSize(f.size)}</span></a>`).join("")}</div>` : ""}`;
}

async function folderPage(path) {
  const parts = path.split("/");
  const crumbs = parts.map((p, i) => i < parts.length - 1 ? `<a href="#library/${parts.slice(0, i + 1).join("/")}">${esc(p)}</a>` : `<b>${esc(p)}</b>`).join(" / ");
  const lib = parts.length <= 2 ? await api("api/library") : [];
  const item = lib.find(x => x.path === path);
  // Rigged characters (the rigger leaves <name>-joints.json; template humans <name>-human.json)
  // can become an Open WebUI voice avatar
  const rigged = item?.kind === "model" && (item.files.includes(`${item.name}-joints.json`) || item.files.includes(`${item.name}-human.json`)) && item.files.includes(`${item.name}.blend`);
  const hasVrm = rigged && item.files.includes(`${item.name}.vrm`);
  const built = item?.kind === "model" && item.files.includes(`${item.name}.glb`);
  const dl = f => item.files.includes(f) ? `<a href="${outUrl(`${path}/${f}`)}?dl=1" download>${esc(f.split(".").pop().toUpperCase())}</a>` : "";
  // A model's page is where you go next: put it in a picture, a video or a storyboard (as a
  // <reference>), make it into a voice avatar, or make another version of it
  const steps = built ? `<div class="card stack next-steps"><div class="row spread"><h3 style="margin:0">Next steps</h3>
      <span class="small muted">Download: ${[`${item.name}.glb`, `${item.name}.fbx`, `${item.name}.blend`, `${item.name}.vrm`].map(dl).filter(Boolean).join(" · ")}</span></div>
      <div class="row">
        <button class="small" data-next="image" title="Images, with this model as a reference in the prompt">Put in a picture</button>
        <button class="small" data-next="video" title="One video clip that starts with this model in the shot">Put in a video</button>
        <button class="small" data-next="story" title="A storyboard with this model in the cast: it looks the same in every shot">Cast in a storyboard</button>
        ${rigged ? `<button class="small" id="make-vrm" title="Make a VRM avatar for Open WebUI voice calls: T-pose, a jaw that moves with the voice, VRM bone names, plus idle, listening, speaking and gesture animations. Takes a few seconds.">${hasVrm ? "Remake voice avatar" : "Make voice avatar"}</button>` : ""}
        <button class="small" data-next="again" title="3D model, filled in with the description and style this one was made with">Make another version</button>
      </div>
      ${hasVrm ? `<p class="small muted" style="margin:0">Voice avatar: <a href="${outUrl(`${path}/${item.name}.vrm`)}?dl=1" download>${esc(item.name)}.vrm</a>. In Open WebUI: Workspace › Models › edit a model › Voice avatar › upload it.</p><div id="vrm-anims"></div>` : ""}</div>`
    : item?.kind === "model" && item.files.some(f => /^(concept|pose)-option-\d+\./.test(f))
      ? `<div class="notice small">Not built yet: pick a concept below with <b>Make 3D from this</b>.</div>` : "";
  main.innerHTML = `<div class="stack"><div class="row spread"><p class="small" style="margin:0"><a href="#library">Library</a> / ${crumbs}</p>
    <span class="row">${item ? itemButtons(item.path, item.name) : ""}</span></div>
    ${steps}
    <div id="out">Loading…</div></div>`;
  if (item) bindItemButtons(main.querySelector(".row.spread"), p => { location.hash = p ? `#library/${p}` : "#library"; });
  main.querySelectorAll("[data-next]").forEach(b => b.onclick = async () => {
    const ref = `<${item.name}>`;
    switch (b.dataset.next) {
      case "image": return sendTo("image", { prompt: `${ref} ` });
      case "video": return sendTo("video", { prompt: `The ${ref} ` });
      case "story": return sendTo("story", { idea: `${ref} ` });
      case "again": {   // the job that made it, newest first; a new name so the original stays
        const taken = new Set((await api("api/library").catch(() => [])).map(x => x.name));
        const base = item.name.replace(/-\d+$/, "");
        let n = 2; while (taken.has(`${base}-${n}`)) n++;
        const name = `${base}-${n}`;
        const jobs = await api("api/jobs").catch(() => []);
        const mine = jobs.filter(j => j.outdir === item.name && ["make3d", "art3d"].includes(j.tool));
        const j = mine.find(j => !j.form.from) || mine[0];   // the run that started it, not the build of a picked concept
        if (j?.tool === "art3d") {   // from the art it was made from (kept in the folder), with the same settings
          const art = item.files.find(f => /^art\.(png|jpe?g|webp)$/i.test(f));
          const g = j.form;
          pendingPrefill = { page: "art", fields: Object.fromEntries(Object.entries({ name, mode: g.mode, preset: g.preset, hint: g.hint,
            style: g.lora ? undefined : g.style_text || g.style, lora: g.lora, hands: g.hands, pose: g.pose }).filter(([, v]) => v)) };
          if (g.face) pendingPrefill.fields.face = true;
          location.hash = art ? `#art/${encodeURIComponent(item.name)}/${encodeURIComponent(art)}` : "#art";
          return;
        }
        const f = j?.form || {};
        if (!f.description && item.files.includes("description.txt"))   // made on the command line
          f.description = (await fetch(outUrl(`${path}/description.txt`)).then(r => r.ok ? r.text() : "")).trim();
        return sendTo("3d", Object.fromEntries(Object.entries({ name, description: f.description, preset: f.prop && !f.preset ? "_prop" : f.preset,
          style: f.lora ? undefined : f.style_text || f.style, lora: f.lora, hands: f.hands }).filter(([, v]) => v)));
      }
    }
  });
  const mv = $("#make-vrm");
  if (mv) mv.onclick = async () => {
    mv.disabled = true;
    try { const j = await api("api/run/makevrm", { name: item.name }); location.hash = `#jobs/${j.id}`; }
    catch (e) { tell(e.message); mv.disabled = false; }
  };
  if (hasVrm) voiceAnimations(path);
  $("#out").innerHTML = await outputsHtml(path);
}

// The avatar's body clips in voice-animations/ (makevrm's hand-keyed set, plus a character
// pack's text-to-motion clips): what goes where in Open WebUI, from openwebui.json there
async function voiceAnimations(path) {
  const box = $("#vrm-anims");
  const m = await fetch(outUrl(`${path}/voice-animations/openwebui.json`)).then(r => r.ok ? r.json() : null).catch(() => null);
  if (!box) return;
  if (!m) { box.innerHTML = `<p class="small muted" style="margin:0">No body animations yet: <b>Remake voice avatar</b> adds idle, listening and speaking clips and gestures.</p>`; return; }
  const link = f => `<a href="${outUrl(`${path}/voice-animations/${f}`)}?dl=1" download>${esc(f)}</a>`;
  const gs = m.gestures || [];
  box.innerHTML = `<details class="vrm-anims"><summary class="small">Body animations: ${Object.keys(m.states || {}).join(", ")} and ${gs.length} gestures</summary>
    <p class="small muted">Without these, Open WebUI plays the same idle in every state. Under Voice avatar, upload each state's clip, then add each gesture with its name and description: the chat model reads the description to decide when to play it.${m.pack ? ` Includes this character pack's clips (<a href="#pack/${encodeURIComponent(path)}">Characters</a>).` : ""}</p>
    <p class="small"><b>States:</b> ${Object.entries(m.states || {}).map(([s, f]) => `${esc(s)}: ${link(f)}`).join(" · ")}</p>
    <table class="models"><thead><tr><th>Gesture name</th><th>File</th><th>Description</th><th></th></tr></thead><tbody>${gs.map(g =>
      `<tr><td><code>${esc(g.name)}</code></td><td class="small">${link(g.file)}</td><td class="small muted">${esc(g.description)}</td><td><button class="ghost small" type="button" data-copy="${esc(g.description)}">Copy</button></td></tr>`).join("")}</tbody></table></details>`;
  box.querySelectorAll("[data-copy]").forEach(b => b.onclick = async () => {
    try { await navigator.clipboard.writeText(b.dataset.copy); b.textContent = "Copied"; } catch { b.textContent = "Copy failed"; }
    setTimeout(() => { b.textContent = "Copy"; }, 1500);
  });
}

// ------------------------------------------------------------------ jobs

async function jobPage(id) {
  let since = 0, logText = "", last = null;
  main.innerHTML = `<p class="small"><a href="#jobs">Jobs</a></p><div id="job-head"></div><div id="pick-note" style="margin-top:12px"></div>
    <div class="card stack"><div class="row spread"><h3 style="margin:0">Log</h3><label class="check" style="padding:0"><input type="checkbox" id="follow" checked><span class="small">Follow</span></label></div><pre class="log" id="log"></pre></div>
    <div class="card stack"><h3>Output</h3><div id="out" class="muted">Appears here as the job produces files.</div></div>`;
  const refreshOut = async j => {
    const html = await outputsHtml(j.outdir);
    $("#out").innerHTML = html;
    // Concepts drawn and the job stopped: the next step is picking one, below the log
    const picks = j.status === "done" && ["make3d", "art3d"].includes(j.tool) && html.includes('class="pick"') && !html.includes("<model-viewer");
    $("#pick-note").innerHTML = picks ? `<div class="notice">The concepts are ready. <a href="#out" onclick="document.getElementById('out').scrollIntoView({behavior:'smooth'});return false">Pick one</a> with <b>Make 3D from this</b> to build it.</div>` : "";
  };
  const tick = async () => {
    const j = await api(`api/jobs/${id}?since=${since}`);
    if (j.log_start < since) logText = "";
    logText += j.log; since = j.log_size;
    const pre = $("#log");
    if (!pre) return;
    pre.textContent = logText.replace(/\r(?!\n)/g, "\n");
    if ($("#follow").checked) pre.scrollTop = pre.scrollHeight;
    const active = j.status === "running" || j.status === "queued";
    const took = j.started ? fmtDur((j.ended || Date.now() / 1000) - j.started) : "";
    $("#job-head").innerHTML = `<div class="row spread"><h2 style="margin:0">${esc(j.title)}</h2>
        <div class="row"><span class="status ${j.status}">${j.status}${j.status === "failed" ? ` (exit ${j.code})` : ""}</span>
        <span class="muted small">${took}</span>
        ${active ? `<button class="danger small" id="cancel">Cancel</button>` : `<button class="small" id="again">Run again</button><button class="small ghost" id="remove" title="Remove this job and its log from the list; its output stays in the library">Remove from list</button>`}</div></div>
      ${j.status === "running" ? `<div style="margin-top:10px">${etaHtml(j.eta)}</div>`
        : j.status === "queued" ? `<p class="small" style="margin-top:8px">Waiting for ${j.starts_in ? `about ${fmtLeft(j.starts_in).replace("about ", "")} (the jobs ahead of it)` : "the job ahead of it"}${j.eta?.left != null ? `, then takes ${fmtLeft(j.eta.left)}${j.starts_in != null ? ` · done around ${fmtClock((j.starts_in || 0) + j.eta.left)}` : ""}` : ""}.</p>` : ""}
      <p class="muted small" style="margin-top:8px">${esc(j.script)} ${esc(j.args.map(a => /\s/.test(a) ? `"${a}"` : a).join(" "))}</p>
      ${j.outdir.startsWith("story/") ? `<p><a href="#story/${esc(j.outdir.slice(6))}">Open the storyboard →</a></p>` : ""}`;
    const c = $("#cancel");
    if (c) c.onclick = async () => { if (await ask("Stop this job?", { ok: "Stop it", cancel: "Keep running", danger: true })) { await api(`api/jobs/${id}/cancel`, {}); tick(); } };
    const again = $("#again");
    if (again) again.onclick = () => rerun(j);
    const rm = $("#remove");
    if (rm) rm.onclick = async () => {
      if (!await ask("Remove this job and its log from the list? What it made stays in the library.", { ok: "Remove", danger: true })) return;
      await api(`api/jobs/${id}/remove`, {});
      location.hash = "#jobs";
    };
    if (last !== j.status || (active && Date.now() % 20000 < 2600)) refreshOut(j);
    last = j.status;
    if (!active) clearTimers();
  };
  await tick();
  timers.push(setInterval(tick, 2500));
}

function rerun(j) {
  const hasUpload = /--(image|end-image|refs)\b/.test(j.args.join(" ")) || j.tool === "art3d";
  if (hasUpload) { tell("This job used uploaded images. Start it again from its page and pick the files."); return; }
  api(`api/run/${j.tool}`, j.form).then(nj => location.hash = `#jobs/${nj.id}`).catch(e => tell(e.message));
}

async function updateBadge() {
  try {
    const jobs = await api("api/jobs");
    const n = jobs.filter(j => j.status === "running" || j.status === "queued").length;
    for (const id of ["#jobs-badge", "#menu-badge"]) { const b = $(id); b.hidden = !n; b.textContent = n; }
  } catch { }
}

// ------------------------------------------------------------------ storyboard detail

async function videoFromStoryboard(name, switcher, gpuNote) {
  const stories = (await api("api/library")).filter(x => x.kind === "story");
  const head = `<div class="stack"><div><h2>Video</h2><p class="muted">Render a storyboard into one video: each shot is rendered from its first frame and the shots are cut together with sound.</p></div>${switcher}`;
  if (!stories.length) {
    main.innerHTML = head + `<div class="card"><p>No storyboards yet.</p><p><a href="#story">Make a storyboard</a> from an idea first: it plans the shots and draws a keyframe for each, which you can check and edit before rendering.</p></div></div>`;
    return;
  }
  name = name || stories[0].name;
  if (!stories.some(x => x.name === name)) name = stories[0].name;
  const info = await api(`api/story/${encodeURIComponent(name)}`);
  const sb = info.storyboard, checks = sb.checks || {};
  const n = sb.keyframes.length, drawn = info.keyframes.length;
  const weak = Object.values(checks).filter(c => c && !c.ok).length;
  const shotsMode = sb.kind === "shots";
  const len = shotsMode ? sb.keyframes.reduce((a, k) => a + (+k.seconds || 0), 0) : (sb.keyframes[n - 1]?.t ?? 0);
  const strip = sb.keyframes.map((k, i) => {
    const f = `key-${String(i).padStart(2, "0")}.png`;
    return info.keyframes.includes(f) ? `<img src="${outUrl(`story/${name}/${f}`)}?v=${Math.round(info.mtimes[f] || 0)}" alt="keyframe ${i}" title="${esc(k.t + "s: " + k.image)}">` : `<div class="missing">${i}</div>`;
  }).join("");
  const vids = info.videos.filter(f => !f.endsWith(".ogv"));
  main.innerHTML = head + `<div class="notice small">${gpuNote} A full render takes roughly 1.5 minutes per second of video; a draft about 40% of that.</div>
    <div class="card stack">
      <label>Storyboard<select id="sb-pick">${stories.map(x => `<option value="${esc(x.name)}"${x.name === name ? " selected" : ""}>${esc(x.name)}</option>`).join("")}</select></label>
      <div><b>${esc(sb.title || name)}</b> <span class="muted small">· ${len}s · ${shotsMode ? `${n} shots` : `${n} keyframes · ${n - 1} segments, one take`}</span>
        <p class="muted small" style="margin:4px 0 0">${esc(sb.idea || "")}</p></div>
      <div class="kf-strip">${strip}</div>
      ${drawn < n ? `<p class="error">${n - drawn} keyframe(s) aren't drawn yet. Draw them on the storyboard page first.</p>` : ""}
      ${weak ? `<p class="small" style="color:var(--warn)">${weak} keyframe(s) flagged WEAK by the check. Look at them before a full render.</p>` : ""}
      <p class="small"><a href="#story/${encodeURIComponent(name)}">Edit this storyboard</a> (keyframes, shot text, sounds) · <a href="#story">New storyboard</a>${vids.length ? ` · already rendered: ${vids.map(v => `<a href="${outUrl(`story/${name}/${v}`)}" target="_blank">${esc(v)}</a>`).join(", ")}` : ""}</p>
    </div>
    ${renderFormHtml(sb)}</div>`;
  $("#sb-pick").onchange = e => { location.hash = `#video/story/${encodeURIComponent(e.target.value)}`; };
  const rf = $("#render-form");
  if (drawn < n) rf.querySelector("button[type=submit]").disabled = true;
  rf.onsubmit = async e => {
    e.preventDefault(); $("#render-err").textContent = "";
    try {
      const job = await api("api/run/storyboard", { name, step: "render", ...await formValues(rf, renderFields(sb)) });
      location.hash = `#jobs/${job.id}`;
    } catch (err) { $("#render-err").textContent = err.message; }
  };
}

// The storyboard render form, used on the storyboard page and on the Video page
const RENDER_FIELDS = [
  F.check("draft", "Draft", { value: true, help: "Low resolution, about 2.5× faster" }),
  F.num("end_strength", "Keyframe strength", { min: 0, max: 1, step: 0.05, ph: "0.4", help: "How hard each segment is pulled to its next keyframe (higher rushes then holds still)" }),
  F.text("only", "Re-render segments", { ph: "e.g. 2", help: "New seed for these; later ones follow" }),
  F.text("music", "Music bed", { ph: "epic orchestral battle music", help: "Optional, ACE-Step" }),
  F.check("classic", "Classic segments", { help: "Pin both ends of each segment instead of continuing" }),
];
const SHOT_RENDER_FIELDS = [
  F.check("draft", "Draft", { value: true, help: "Low resolution, about 2.5× faster, one take per shot" }),
  F.num("takes", "Takes per shot", { min: 1, max: 4, step: 1, ph: "draft 1, full 2", help: "The vision model keeps the best; you can switch takes below" }),
  F.text("only", "Re-render shots", { ph: "e.g. 2,5", help: "New takes with a new seed" }),
  F.text("music", "Music bed", { ph: "tense synth pulse", help: "Optional, ACE-Step" }),
  F.check("no_ambience", "No ambience track", { help: "Leave out the background sound under the whole scene" }),
  F.check("no_camera_lora", "No camera LoRA", { help: "Pans, tilts and zooms as plain text (the LoRA makes them happen, but a pan doesn't follow a moving person)" }),
];
const renderFields = sb => sb?.kind === "shots" ? SHOT_RENDER_FIELDS : RENDER_FIELDS;
function renderFormHtml(sb) {
  return `<form class="card stack" id="render-form"><h3>Render</h3>
      <div class="grid">${renderFields(sb).map(fieldHtml).join("")}</div>
      <div class="row"><button class="primary" type="submit">Render</button><span class="error" id="render-err"></span></div></form>`;
}

const SHOT_SIZES = ["wide", "medium", "close-up", "insert", "over-the-shoulder", "reaction"];
// A storyboard field by name: "image", "who" (a list), "line.text", "seconds", ...
// "punchsel" is one select for punch + push: "1", "1.2", "push:1.15", ...
const getField = (k, f) => f === "who" ? (k.who || []).join(", ") : f.startsWith("line.") ? (k.line?.[f.slice(5)] ?? "")
  : f === "punchsel" ? ((k.push && k.punch > 1) ? `push:${k.punch}` : String(k.punch > 1 ? k.punch : 1)) : String(k[f] ?? "");
const PUNCH_OPTIONS = [["1", "none"], ["1.1", "1.1×"], ["1.2", "1.2×"], ["1.3", "1.3×"], ["1.4", "1.4×"], ["push:1.15", "slow push to 1.15×"], ["push:1.3", "slow push to 1.3×"]];
function setField(k, f, v) {
  if (f === "punchsel") { k.push = v.startsWith("push:"); k.punch = +v.replace("push:", "") || 1; }
  else if (f === "who") k.who = v.split(",").map(x => x.trim()).filter(Boolean);
  else if (f === "seconds") k.seconds = +v || k.seconds;
  else if (f.startsWith("line.")) { k.line = { ...(k.line || {}), [f.slice(5)]: v }; if (!k.line.text) k.line = null; }
  else k[f] = v;
}

async function storyPage(name) {
  let info = await api(`api/story/${encodeURIComponent(name)}`);
  let sb = info.storyboard;
  const shotsMode = sb.kind === "shots";
  const castNames = (sb.cast || []).map(c => c.name);
  const kfile = i => `key-${String(i).padStart(2, "0")}.png`;
  // Rendered takes of shot i, full quality first; the one in use is marked, the others can be picked
  const takesHtml = i => ["full", "draft"].filter(tag => info.takes?.[tag]?.[i]).map(tag => {
    const list = info.takes[tag][i], pick = info.storyboard.takes?.[tag]?.[i];
    return `<div class="small muted">${tag === "full" ? "Full" : "Draft"} take${list.length > 1 ? "s" : ""}${pick?.weak ? ` <span class="flag weak">WEAK: every take scored low; re-render this shot or make its action more visible</span>` : ""}</div><div class="take-row">${list.map(({ take, mtime }) => {
      const using = pick?.take === take, sc = pick?.scores?.[take];
      return `<div class="take${using ? " chosen" : ""}"><video src="${outUrl(`story/${name}/shots-${tag}/shot-${String(i).padStart(2, "0")}-t${take}.webm`)}?v=${mtime}" controls preload="metadata" playsinline></video>
        <div class="row small spread"><span>Take ${take + 1}${using ? (pick.by === "you" ? " · your pick" : list.length > 1 ? " · best" : "") : ""}</span>${list.length > 1 && !using ? `<button class="small ghost use" data-i="${i}" data-t="${take}" data-tag="${tag}">Use this</button>` : ""}</div>
        ${sc?.note ? `<div class="muted small">${esc(sc.note)}</div>` : ""}</div>`;
    }).join("")}</div>`;
  }).join("");
  const shotFieldsHtml = (k, i) => `
      <div class="grid shot-meta">
        <label class="small">Shot size<select data-kf="${i}" data-f="size">${SHOT_SIZES.map(z => `<option${z === k.size ? " selected" : ""}>${z}</option>`).join("")}</select></label>
        <label class="small">Camera<input type="text" data-kf="${i}" data-f="camera" value="${esc(k.camera || "")}"></label>
        <label class="small">Seconds<input type="number" min="1" max="8" data-kf="${i}" data-f="seconds" value="${esc(k.seconds)}" step="any"></label>
        <label class="small">In shot<input type="text" data-kf="${i}" data-f="who" value="${esc((k.who || []).join(", "))}" title="Names from the cast: ${esc(castNames.join(", "))}"></label>
        ${(sb.views || []).length > 1 ? `<label class="small">Camera faces<select data-kf="${i}" data-f="view">${sb.views.map(v => `<option value="${esc(v.id)}"${v.id === k.view ? " selected" : ""} title="${esc(v.looking)}">${esc(v.id)}</option>`).join("")}</select></label>` : ""}
        <label class="small" title="Zoom into the rendered shot to crop out problems at the edge (applied when the shots are joined, no re-render)">Punch in<select data-kf="${i}" data-f="punchsel">${PUNCH_OPTIONS.map(([v, t]) => `<option value="${v}"${v === getField(k, "punchsel") ? " selected" : ""}>${t}</option>`).join("")}</select></label>
        <label class="small" title="Which part of the picture the punch-in keeps">Keep<select data-kf="${i}" data-f="anchor">${["center", "left", "right", "top", "bottom"].map(a => `<option${a === (k.anchor || "center") ? " selected" : ""}>${a}</option>`).join("")}</select></label>
      </div>
      <label class="small">First frame<textarea data-kf="${i}" data-f="image" aria-label="shot ${i} first frame">${esc(k.image)}</textarea></label>
      <label class="small">Action<textarea data-kf="${i}" data-f="action" rows="2">${esc(k.action || "")}</textarea></label>
      <div class="grid shot-line">
        <label class="small">Speaker<select data-kf="${i}" data-f="line.speaker"><option value="">nobody</option>${castNames.map(c => `<option${c === k.line?.speaker ? " selected" : ""}>${esc(c)}</option>`).join("")}</select></label>
        <label class="small">Spoken line<input type="text" data-kf="${i}" data-f="line.text" value="${esc(k.line?.text || "")}" placeholder="no dialogue"></label>
      </div>
      <label class="small">Sound<textarea data-kf="${i}" data-f="sound" rows="1">${esc(k.sound || "")}</textarea></label>
      <div class="takes stack" data-takes="${i}">${takesHtml(i)}</div>`;
  const flagHtml = i => {
    const c = (info.storyboard.checks || {})[String(i)];
    return c ? `<span class="flag ${c.ok ? "ok" : "weak"}">${c.ok ? "✓" : "WEAK"} ${esc(c.note || "")}</span>` : "";
  };
  const imgHtml = i => {
    const f = kfile(i);
    return info.keyframes.includes(f)
      ? `<a href="${outUrl(`story/${name}/${f}`)}" target="_blank"><img src="${outUrl(`story/${name}/${f}`)}?v=${Math.round(info.mtimes[f] || 0)}" alt="keyframe ${i}"></a>`
      : `<div class="thumb" style="aspect-ratio:3/2;background:var(--panel-2)"></div>`;
  };
  const kfs = sb.keyframes.map((k, i) => `<div class="kf" data-card="${i}"><div class="kf-img">${imgHtml(i)}<div class="busy" hidden><div class="spinner" aria-hidden="true"></div><span class="busy-text">Redrawing…</span></div></div><div class="body stack">
      <div class="row spread"><b>${shotsMode ? `Shot ${i} · ${k.t}s` : `Keyframe ${i} · ${k.t}s`}</b><button class="small ghost undo" data-i="${i}" ${info.previous.includes(i) ? "" : "hidden"} title="Swap back to the version before the last redraw (click again to swap forward)">Undo redraw</button></div>
      <div class="flagbox">${flagHtml(i)}</div>
      ${shotsMode ? shotFieldsHtml(k, i) : `<label class="small">What it shows<textarea data-kf="${i}" data-f="image" aria-label="keyframe ${i} description">${esc(k.image)}</textarea></label>`}
      <details class="redraw-box"><summary>Redraw this ${shotsMode ? "first frame" : "keyframe"}</summary><div class="stack">
        <label class="small">Direction for this redraw<span class="help">One-off instructions, e.g. "the dragon on the right, more fire". For a big camera change, edit the text above instead: it outweighs a direction.</span>
          <textarea data-note="${i}" rows="2" placeholder="optional for a new drawing; required to adjust"></textarea></label>
        <div class="row small">
          <label class="radio"><input type="radio" name="mode-${i}" value="new" checked> New drawing</label>
          <label class="radio"><input type="radio" name="mode-${i}" value="adjust" ${info.keyframes.includes(kfile(i)) ? "" : "disabled"}> Adjust this image</label>
        </div>
        <div class="row"><button class="small primary go" data-i="${i}">Redraw</button><span class="error small" data-err="${i}"></span></div>
      </div></details></div></div>`).join("");
  const segs = sb.segments.map((s, i) => `<div class="seg stack"><b>Segment ${i} · ${s.from}–${s.to}s</b>
      <label>Action<textarea data-seg="${i}" data-f="action">${esc(s.action)}</textarea></label>
      <label>Sound<textarea data-seg="${i}" data-f="sound">${esc(s.sound || "")}</textarea></label></div>`).join("");
  // Rendered films first (full, then draft); the animatic (stills, for timing) last and labelled
  const vidRank = f => /-full\./.test(f) ? 0 : /-draft\./.test(f) ? 1 : /-animatic\./.test(f) ? 3 : 2;
  const vidsHtml = () => info.videos.filter(f => !f.endsWith(".ogv")).sort((a, b) => vidRank(a) - vidRank(b) || a.localeCompare(b))
    .map(f => mediaHtml(`story/${name}/${f}`, f, null, info.mtimes[f]).replace(`<span>${esc(f)}</span>`, `<span>${esc(f)}${
      /-animatic\./.test(f) ? " · <b>animatic</b>: each shot's first frame held for its length (stills, to check timing)"
      : /-draft\./.test(f) ? " · <b>draft render</b> (low resolution)" : /-full\./.test(f) ? " · <b>full render</b>" : ""}</span>`)).join("");
  main.innerHTML = `<div class="stack">
    <div class="row spread"><p class="small" style="margin:0"><a href="#story">Storyboards</a> / <b>${esc(name)}</b> · <a href="#library/story/${encodeURIComponent(name)}">all files</a></p>
      ${itemButtons(`story/${name}`, name)}</div>
    <div><h2>${esc(sb.title || name)}</h2><p class="muted">${esc(sb.idea || "")}</p>
      ${shotsMode ? `<p class="small muted">${(sb.cast || []).map(c => `<b>${esc(c.name)}</b> (${esc(c.tag)}${c.voice ? `; ${esc(c.voice)}` : ""})`).join("<br>")}<br>Setting: ${esc(sb.setting)}<br>Style: ${esc(sb.style)}</p>
        <label class="small">Location facts (kept true in every shot)<textarea data-top="location_facts" rows="2">${esc(sb.location_facts || "")}</textarea></label>
        ${info.plates?.length ? `<div class="plates">${info.plates.map(f => `<figure><a href="${outUrl(`story/${name}/${f}`)}?v=${Math.round(info.mtimes[f] || 0)}" target="_blank"><img src="${outUrl(`story/${name}/${f}`)}?v=${Math.round(info.mtimes[f] || 0)}" alt="${esc(f)}"></a><figcaption class="small muted">${esc(f.replace(/^location-|\.png$/g, ""))}: ${esc((sb.views || []).find(v => `location-${v.id}.png` === f)?.looking || "empty set")}</figcaption></figure>`).join("")}</div>` : ""}
        <label class="small">Ambience (under the whole scene)<textarea data-top="ambience" rows="1">${esc(sb.ambience || "")}</textarea></label>`
      : `<p class="small muted">Characters: ${esc(sb.characters)}<br>Setting: ${esc(sb.setting)}<br>Style: ${esc(sb.style)}</p>`}</div>
    <div id="sb-active"></div>
    <div class="media-grid" id="sb-vids">${vidsHtml()}</div>
    ${renderFormHtml(sb)}
    ${shotsMode ? `<div class="card stack" id="tl-card"></div>` : ""}
    <div class="row spread"><h3 style="margin:0">${shotsMode ? "Shots" : "Keyframes"}</h3><span class="row"><span class="muted small" id="sb-polled"></span><button class="small" id="redraw-all">Redraw all</button></span></div>
    <div class="kf-grid">${kfs}</div>
    ${shotsMode ? "" : `<div class="card stack"><h3>Segments</h3>${segs}</div>`}
    <div class="row"><button class="primary" id="save">Save text changes</button><span class="muted small">${shotsMode ? "Redrawing saves your text first. A shot re-renders when its first frame or text changes; a changed first-frame description needs a redraw." : "Redrawing a keyframe saves your text first. Segments re-render automatically when their text changes."}</span><span class="error" id="save-err"></span></div>
  </div>`;
  bindItemButtons(main.querySelector(".item-actions"), (p, n) => { location.hash = p ? `#story/${encodeURIComponent(n)}` : "#story"; });
  const FIELDS = "[data-kf], [data-seg], [data-top]";
  main.querySelectorAll(FIELDS).forEach(t => { t.dataset.orig = t.value; });
  // timeline edits not saved yet: {shot: {head, dissolve, overlap}}, and the colour matching switch
  const tl = { edits: {}, sel: null, tag: info.edit?.full ? "full" : "draft", px: 56, drag: null };

  const saveText = async () => {
    const next = JSON.parse(JSON.stringify(info.storyboard));
    let changed = false;
    const edited = t => { if (t.value.trim() !== t.dataset.orig.trim()) { changed = true; return true; } };
    main.querySelectorAll("[data-kf]").forEach(t => { if (edited(t)) setField(next.keyframes[+t.dataset.kf], t.dataset.f || "image", t.value.trim()); });
    main.querySelectorAll("[data-seg]").forEach(t => { if (edited(t)) next.segments[+t.dataset.seg][t.dataset.f] = t.value.trim(); });
    main.querySelectorAll("[data-top]").forEach(t => { if (edited(t)) next[t.dataset.top] = t.value.trim(); });
    for (const [k, e] of Object.entries(tl.edits)) { Object.assign(next.keyframes[+k], e); changed = true; }
    if (tl.grade !== undefined) { next.grade = tl.grade; changed = true; }
    if (!changed) return false;
    await api(`api/story/${encodeURIComponent(name)}`, { storyboard: next });
    main.querySelectorAll(FIELDS).forEach(t => { t.dataset.orig = t.value; });
    info.storyboard = next;
    tl.edits = {}; delete tl.grade;
    return true;
  };
  const run = async body => {
    await saveText();
    await api("api/run/storyboard", { name, ...body });
    refresh();
  };
  main.querySelectorAll(".go").forEach(b => b.onclick = async () => {
    const i = +b.dataset.i, err = main.querySelector(`[data-err="${i}"]`);
    const note = main.querySelector(`[data-note="${i}"]`).value.trim();
    const adjust = main.querySelector(`input[name="mode-${i}"]:checked`).value === "adjust";
    err.textContent = "";
    if (adjust && !note) { err.textContent = "Say what to change."; return; }
    try {
      await run({ step: "frames", only: String(i), note, adjust });
      b.closest("details").open = false;
    } catch (e) { err.textContent = e.message; }
  });
  main.querySelectorAll(".undo").forEach(b => b.onclick = async () => {
    try { await api(`api/story/${encodeURIComponent(name)}/undo/${b.dataset.i}`, {}); refresh(); } catch (e) { tell(e.message); }
  });
  $("#redraw-all").onclick = async () => (await ask("Redraw every keyframe?", { ok: "Redraw all" })) && run({ step: "frames" }).catch(e => tell(e.message));
  const rf = $("#render-form");
  rf.onsubmit = async e => {
    e.preventDefault(); $("#render-err").textContent = "";
    try { await run({ step: "render", ...await formValues(rf, renderFields(sb)) }); } catch (err) { $("#render-err").textContent = err.message; }
  };
  // Use another take of a shot: record the pick, then re-join (the shots are cached, so it's quick)
  main.addEventListener("click", async e => {
    const b = e.target.closest("button.use");
    if (!b) return;
    b.disabled = true;
    try {
      const draft = b.dataset.tag === "draft";
      await api(`api/story/${encodeURIComponent(name)}/pick`, { shot: +b.dataset.i, take: +b.dataset.t, draft });
      await run({ step: "join", draft });
    } catch (err) { b.disabled = false; tell(err.message); }
  });
  $("#save").onclick = async () => {
    $("#save-err").textContent = "";
    try { await saveText(); $("#save").textContent = "Saved"; setTimeout(() => $("#save") && ($("#save").textContent = "Save text changes"), 1500); }
    catch (err) { $("#save-err").textContent = err.message; }
  };

  // Every 30 s: new keyframe images, checks, videos and job status, without touching text being edited
  const showActive = () => {
    $("#sb-active").innerHTML = info.active.length ? `<div class="notice small">${info.active.map(j =>
      `<span class="status ${j.status}">${j.status}</span> ${esc(j.title)} · <a href="#jobs/${j.id}">log</a>`).join("<br>")}
      <span class="muted"> This page updates by itself when it finishes.</span></div>` : "";
  };
  // Spinner + timer on every keyframe an active job is drawing (from the server, so it's
  // right after a reload or on another device too). The timer ticks locally every second.
  const fmtClock = sec => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
  const drawBusy = () => {
    const now = Date.now() / 1000;
    sb.keyframes.forEach((_, i) => {
      const card = main.querySelector(`[data-card="${i}"]`);
      if (!card) return;
      const j = info.active.find(j => j.frames === "all" || (Array.isArray(j.frames) && j.frames.includes(i)));
      const busy = card.querySelector(".busy");
      busy.hidden = !j;
      if (!j) return;
      busy.classList.toggle("queued", j.status === "queued");
      busy.querySelector(".busy-text").textContent = j.status === "queued" ? "Queued…"
        : `${/adjust/.test(j.title) ? "Adjusting" : "Redrawing"}… ${j.started ? fmtClock(now - j.started) : ""}`;
    });
  };
  // ---- timeline (shots mode): every shot as a block sized by its length, drawn over its
  // take's motion (line) and sound (shading); drag the edges to trim, click a cut to set how
  // the two shots join. Edits are applied by re-joining the rendered takes: seconds, no render.
  const FPS = () => info.edit?.[tl.tag]?.fps || 24;
  const shotVal = (k, f) => tl.edits[k]?.[f] !== undefined ? tl.edits[k][f] : info.storyboard.keyframes[k][f];
  const secondsOf = k => +(main.querySelector(`[data-kf="${k}"][data-f="seconds"]`)?.value) || info.storyboard.keyframes[k].seconds;
  const setEdit = (k, f, v) => { (tl.edits[k] = tl.edits[k] || {})[f] = v; };
  const spark = (vals, a, b, h, cls) => {   // a polyline over frames a..b, scaled to the take's peak
    const seg = vals.slice(Math.max(0, a), Math.max(a + 2, b)), top = Math.max(...vals, 1e-6);
    if (seg.length < 2) return "";
    return `<polyline class="${cls}" vector-effect="non-scaling-stroke" points="${seg.map((v, i) => `${(i / (seg.length - 1) * 100).toFixed(2)},${(h - Math.min(1, v / top) * h).toFixed(2)}`).join(" ")}"/>`;
  };
  const cutLabel = k => {
    const d = +shotVal(k, "dissolve") || 0, o = +shotVal(k, "overlap") || 0;
    return (d ? "◇" : "│") + (o > 0 ? "J" : o < 0 ? "L" : "");
  };
  function drawTimeline() {
    const card = $("#tl-card");
    if (!card) return;
    const ed = info.edit?.[tl.tag], fps = FPS(), sbk = info.storyboard.keyframes;
    const have = ["draft", "full"].filter(t => info.edit?.[t]);
    const blocks = sbk.map((k, i) => {
      const e = ed?.shots?.[i], secs = secondsOf(i);
      const takeLen = e ? e.frames / fps : null;
      const headSet = shotVal(i, "head");
      const head = headSet ?? (e ? e.head : 0);
      const used = e && e.auto && headSet == null ? Math.min(secs, e.len) : secs;   // automatic early out
      const over = takeLen != null && head + secs > takeLen + 1e-3;
      const check = (info.storyboard.checks || {})[String(i)], pick = info.storyboard.takes?.[tl.tag]?.[i];
      const weak = (check && !check.ok) || pick?.weak;
      const a = Math.round(head * fps), b = Math.round((head + secs) * fps);
      const cutPct = secs > used ? (used / secs * 100) : 100;
      const tip = [`Shot ${i} · ${k.size} · ${secs.toFixed(2)} s`, e ? `take ${e.take + 1}, cut in at ${head.toFixed(2)} s${headSet == null ? " (auto)" : ""}` : "not rendered yet",
        e?.note && headSet == null ? e.note : "", over ? "longer than the take: needs a re-render" : "", weak ? "flagged weak" : ""].filter(Boolean).join("\n");
      return `${i ? `<button class="tl-cut${tl.sel === `c${i}` ? " sel" : ""}" data-cut="${i}" title="Cut into shot ${i}: click to set a dissolve or sound overlap">${cutLabel(i)}</button>` : ""}
        <div class="tl-block${weak ? " weak" : ""}${over ? " over" : ""}${tl.sel === `s${i}` ? " sel" : ""}" data-blk="${i}" style="width:${Math.max(24, secs * tl.px)}px" title="${esc(tip)}">
          <img src="${outUrl(`story/${name}/${kfile(i)}`)}?v=${Math.round(info.mtimes[kfile(i)] || 0)}" alt="" draggable="false">
          <svg viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true">${e ? spark(e.sound, a, b, 30, "snd") + spark(e.motion, a, b, 30, "mot") : ""}</svg>
          ${cutPct < 100 ? `<div class="tl-trim" style="left:${cutPct}%" title="${esc(e.note || "trimmed automatically")}"></div>` : ""}
          <span class="tl-num">${i}${headSet != null || tl.edits[i] ? "*" : ""}</span><span class="tl-len">${used.toFixed(1)}s</span>
          <div class="tl-h left" data-h="left" title="Drag: where the shot starts in its take"></div><div class="tl-h right" data-h="right" title="Drag: the shot's length"></div>
        </div>`;
    }).join("");
    const grade = tl.grade ?? (info.storyboard.grade ?? true);
    const dirty = Object.keys(tl.edits).length || tl.grade !== undefined
      || [...main.querySelectorAll('[data-f="seconds"]')].some(t => t.value !== t.dataset.orig);
    card.innerHTML = `<div class="row spread"><h3 style="margin:0">Timeline</h3>
        <span class="row small">${have.length > 1 ? have.map(t => `<button class="small ${t === tl.tag ? "primary" : "ghost"}" data-tltag="${t}">${t}</button>`).join("") : have.length ? `<span class="muted">${tl.tag} takes</span>` : ""}
          <button class="small ghost" data-zoom="-1" title="Zoom out">−</button><button class="small ghost" data-zoom="1" title="Zoom in">+</button></span></div>
      <p class="muted small" style="margin:0">${ed ? `Each block is a shot over its take's <span class="key-mot">motion</span> and <span class="key-snd">sound</span>. Drag a block's edges to trim it; click a block or the cut between two blocks to change it. A hatched end was trimmed automatically because the picture stops moving or jumps. Changes re-cut the film in seconds, without rendering.` : "Render a draft first: the timeline then shows each shot's motion and lets you trim and set the cuts."}</p>
      <div class="tl" id="tl">${blocks}</div>
      <div id="tl-panel">${panelHtml()}</div>
      <div class="row"><button class="primary" id="tl-apply" ${ed ? "" : "disabled"}>Save and re-cut the ${tl.tag}</button>
        <label class="check small"><input type="checkbox" id="tl-grade" ${grade ? "checked" : ""}> Match colour between shots</label>
        <span class="small ${dirty ? "" : "muted"}" id="tl-msg">${dirty ? "Unsaved timeline changes" : ""}</span></div>`;
    bindTimeline();
  }
  function panelHtml() {
    const ed = info.edit?.[tl.tag], fps = FPS();
    if (!tl.sel) return `<p class="muted small" style="margin:0">Nothing selected.</p>`;
    const i = +tl.sel.slice(1);
    if (tl.sel[0] === "c") {
      const d = +shotVal(i, "dissolve") || 0, o = +shotVal(i, "overlap") || 0;
      const oText = o > 0 ? `shot ${i}'s sound starts ${o.toFixed(2)} s early, under shot ${i - 1} (J-cut: draws you into the next shot)`
        : o < 0 ? `shot ${i - 1}'s sound runs on ${(-o).toFixed(2)} s over shot ${i} (L-cut: a line or reaction carries across)` : "the sound cuts with the picture";
      return `<div class="tl-panel stack"><b>Cut from shot ${i - 1} into shot ${i}</b>
        <div class="grid">
          <label class="small">Picture<select data-pe="dissolve">${[[0, "Hard cut"], [0.25, "Dissolve, ¼ s"], [0.5, "Dissolve, ½ s"], [1, "Dissolve, 1 s"]].map(([v, t]) => `<option value="${v}"${v === d ? " selected" : ""}>${t}</option>`).join("")}${[0, 0.25, 0.5, 1].includes(d) ? "" : `<option value="${d}" selected>Dissolve, ${d} s</option>`}</select><span class="help">Hard cuts are normal; a dissolve suggests time passing or softens a jump.</span></label>
          <label class="small">Sound overlap: <b id="tl-o">${o > 0 ? "+" : ""}${o.toFixed(2)} s</b><input type="range" min="-1" max="1" step="0.05" value="${o}" data-pe="overlap"><span class="help" id="tl-ot">${esc(oText)}</span></label>
        </div>
        <div class="row"><button class="small" data-prev="${i}" ${ed ? "" : "disabled"}>Preview this cut</button><span class="muted small">Saves your changes, then joins 1.5 s either side (takes a few seconds).</span><span class="error small" id="tl-perr"></span></div>
        <div id="tl-pv"></div></div>`;
    }
    const k = info.storyboard.keyframes[i], e = ed?.shots?.[i], headSet = shotVal(i, "head");
    const head = headSet ?? (e ? e.head : 0), secs = secondsOf(i);
    return `<div class="tl-panel stack"><div class="row spread"><b>Shot ${i} · ${esc(k.size)} · ${secs.toFixed(2)} s</b><a href="#" class="small" data-goto="${i}">Edit this shot's text ↓</a></div>
      <p class="small muted" style="margin:0">${esc(k.action || "")}</p>
      ${e ? `<div class="grid">
        <label class="small">Starts in the take at (s)<input type="number" min="0" step="${(1 / fps).toFixed(4)}" value="${head.toFixed(2)}" data-pe="head" ${headSet == null ? `placeholder="auto"` : ""}><span class="help">${headSet == null ? `Automatic: skips the take's still opening${e.onset != null ? `, stopping before its first sound at ${e.onset.toFixed(2)} s` : ""}.` : `Set by you. <a href="#" data-auto="${i}">Back to automatic</a>`}</span></label>
        <label class="small">Length (s)<input type="number" min="1" max="8" step="${(1 / fps).toFixed(4)}" value="${secs.toFixed(2)}" data-pe="seconds"><span class="help">This take is ${(e.frames / fps).toFixed(2)} s long; longer needs a re-render.</span></label>
      </div>
      ${e.note && headSet == null ? `<p class="small" style="margin:0">Automatic trim: ${esc(e.note)}.</p>` : ""}` : `<p class="small muted">Not rendered yet.</p>`}
      <div class="row">${i ? `<button class="small ghost" data-prev="${i}" ${e ? "" : "disabled"}>Preview cut in</button>` : ""}${i < info.storyboard.keyframes.length - 1 ? `<button class="small ghost" data-prev="${i + 1}" ${e ? "" : "disabled"}>Preview cut out</button>` : ""}
        <button class="small ghost" data-rerender="${i}">Re-render this shot (new take)</button><span class="error small" id="tl-perr"></span></div>
      <div id="tl-pv"></div></div>`;
  }
  function bindTimeline() {
    const card = $("#tl-card"), fps = FPS();
    card.querySelectorAll("[data-tltag]").forEach(b => b.onclick = () => { tl.tag = b.dataset.tltag; drawTimeline(); });
    card.querySelectorAll("[data-zoom]").forEach(b => b.onclick = () => { tl.px = Math.max(16, Math.min(200, tl.px * (+b.dataset.zoom > 0 ? 1.4 : 1 / 1.4))); drawTimeline(); });
    card.querySelectorAll("[data-cut]").forEach(b => b.onclick = () => { tl.sel = `c${b.dataset.cut}`; drawTimeline(); });
    card.querySelectorAll("[data-blk]").forEach(b => b.addEventListener("click", ev => {
      if (tl.justDragged) { tl.justDragged = false; return; }
      tl.sel = `s${b.dataset.blk}`; drawTimeline();
    }));
    $("#tl-grade").onchange = e => { tl.grade = e.target.checked; drawTimeline(); };
    card.querySelectorAll("[data-pe]").forEach(inp => inp.oninput = () => {
      const i = +tl.sel.slice(1), f = inp.dataset.pe, v = +inp.value;
      if (f === "seconds") { setSeconds(i, v); return; }
      setEdit(i, f, f === "head" ? Math.max(0, v) : v);
      if (f === "overlap") {   // live label without redrawing (keeps the slider under the pointer)
        $("#tl-o").textContent = `${v > 0 ? "+" : ""}${v.toFixed(2)} s`;
        $("#tl-ot").textContent = v > 0 ? `shot ${i}'s sound starts ${v.toFixed(2)} s early, under shot ${i - 1} (J-cut: draws you into the next shot)`
          : v < 0 ? `shot ${i - 1}'s sound runs on ${(-v).toFixed(2)} s over shot ${i} (L-cut: a line or reaction carries across)` : "the sound cuts with the picture";
        const c = card.querySelector(`[data-cut="${i}"]`); if (c) c.textContent = cutLabel(i);
        $("#tl-msg").textContent = "Unsaved timeline changes";
        return;
      }
    });
    card.querySelectorAll("[data-pe]").forEach(inp => inp.onchange = () => drawTimeline());
    card.querySelectorAll("[data-auto]").forEach(a => a.onclick = ev => { ev.preventDefault(); setEdit(+a.dataset.auto, "head", null); drawTimeline(); });
    card.querySelectorAll("[data-goto]").forEach(a => a.onclick = ev => {
      ev.preventDefault(); main.querySelector(`[data-card="${a.dataset.goto}"]`)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    card.querySelectorAll("[data-rerender]").forEach(b => b.onclick = async () => {
      try { await run({ step: "render", draft: tl.tag === "draft", only: b.dataset.rerender }); } catch (e) { $("#tl-perr").textContent = e.message; }
    });
    card.querySelectorAll("[data-prev]").forEach(b => b.onclick = async () => {
      b.disabled = true; $("#tl-perr").textContent = ""; $("#tl-pv").innerHTML = `<span class="muted small">Joining…</span>`;
      try {
        await saveText();
        const r = await api(`api/story/${encodeURIComponent(name)}/preview`, { shot: +b.dataset.prev, draft: tl.tag === "draft" });
        $("#tl-pv").innerHTML = `<video src="${outUrl(r.file)}?v=${r.mtime}" controls autoplay playsinline class="tl-video"></video>`;
        $("#tl-msg").textContent = "";
      } catch (e) { $("#tl-pv").innerHTML = ""; $("#tl-perr").textContent = e.message; }
      b.disabled = false;
    });
    $("#tl-apply").onclick = async () => {
      $("#tl-msg").textContent = "";
      try { await run({ step: "join", draft: tl.tag === "draft" }); $("#tl-msg").textContent = "Re-cutting… the film above updates when it's done."; }
      catch (e) { $("#tl-msg").textContent = e.message; }
    };
    // trimming: drag a block's left edge (where it starts in its take) or right edge (its length)
    card.querySelectorAll(".tl-h").forEach(h => h.onpointerdown = ev => {
      ev.preventDefault(); ev.stopPropagation();
      const blk = h.closest("[data-blk]"), i = +blk.dataset.blk, e = info.edit?.[tl.tag]?.shots?.[i];
      const head0 = shotVal(i, "head") ?? (e ? e.head : 0), secs0 = secondsOf(i), x0 = ev.clientX;
      const takeLen = e ? e.frames / fps : 8;
      tl.drag = { i };
      try { h.setPointerCapture(ev.pointerId); } catch { }
      const snap = v => Math.round(v * fps) / fps;
      h.onpointermove = mv => {
        const ds = (mv.clientX - x0) / tl.px;
        if (h.dataset.h === "left") {
          if (!e) return;
          const head = snap(Math.max(0, Math.min(head0 + secs0 - 1, head0 + ds)));
          setEdit(i, "head", head);
          setSeconds(i, snap(secs0 - (head - head0)), true);
        } else {
          setSeconds(i, snap(Math.max(1, Math.min(8, secs0 + ds))), true);
        }
        blk.style.width = `${Math.max(24, secondsOf(i) * tl.px)}px`;
        blk.classList.toggle("over", (shotVal(i, "head") ?? (e ? e.head : 0)) + secondsOf(i) > takeLen + 1e-3);
        blk.querySelector(".tl-len").textContent = `${secondsOf(i).toFixed(1)}s`;
      };
      h.onpointerup = () => { h.onpointermove = h.onpointerup = null; tl.drag = null; tl.justDragged = true; tl.sel = `s${i}`; drawTimeline(); };
    });
  }
  function setSeconds(i, v, quiet) {
    const inp = main.querySelector(`[data-kf="${i}"][data-f="seconds"]`);
    if (inp) inp.value = String(Math.round(Math.max(1, Math.min(8, v)) * 1000) / 1000);
    if (!quiet) drawTimeline();
  }

  async function refresh() {
    let next;
    try { next = await api(`api/story/${encodeURIComponent(name)}`); } catch { return; }
    if (!$("#sb-vids")) return;   // left the page
    const old = info;
    info = next;
    next.storyboard.keyframes.forEach((k, i) => {
      const card = main.querySelector(`[data-card="${i}"]`);
      if (!card) return;
      const f = kfile(i);
      if (old.mtimes[f] !== next.mtimes[f] || old.keyframes.includes(f) !== next.keyframes.includes(f)) {
        card.querySelector(".kf-img > a, .kf-img > .thumb").outerHTML = imgHtml(i);
      }
      card.querySelector(".flagbox").innerHTML = flagHtml(i);
      card.querySelector(".undo").hidden = !next.previous.includes(i);
      card.querySelector(`input[name="mode-${i}"][value="adjust"]`).disabled = !next.keyframes.includes(f);
      card.querySelectorAll("[data-kf]").forEach(t => {   // server text changed and not being edited here
        const v = getField(k, t.dataset.f || "image");
        if (t.value === t.dataset.orig && document.activeElement !== t && v !== t.dataset.orig) { t.value = t.dataset.orig = v; }
      });
      const tk = card.querySelector(".takes");
      if (tk && JSON.stringify([old.takes?.full?.[i], old.takes?.draft?.[i], old.storyboard.takes]) !== JSON.stringify([next.takes?.full?.[i], next.takes?.draft?.[i], next.storyboard.takes])) tk.innerHTML = takesHtml(i);
    });
    const vids = next.videos.map(v => v + next.mtimes[v]).join();
    if (vids !== old.videos.map(v => v + old.mtimes[v]).join()) $("#sb-vids").innerHTML = vidsHtml();
    if (shotsMode && !tl.drag) drawTimeline();
    showActive();
    drawBusy();
    $("#sb-polled").textContent = `updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`;
  }
  if (shotsMode) {
    drawTimeline();
    main.querySelectorAll('[data-f="seconds"]').forEach(t => t.addEventListener("input", () => drawTimeline()));
  }
  showActive();
  drawBusy();
  listen(ev => {
    if ((ev.type === "job" && ev.outdir === `story/${name}`) || (ev.type === "story" && ev.name === name) || ev.type === "reconnect") refresh();
  });
  timers.push(setInterval(() => { if (info.active.length) drawBusy(); }, 1000));
}

// ------------------------------------------------------------------ settings

async function settingsPage() {
  const s = await api("api/settings");
  const src = { portal: "a key saved here", env: "the portal's LEMONADE_API_KEY environment variable", file: `the key file on this machine (${s.key_file})`, none: "no key" }[s.key_source];
  main.innerHTML = `<div class="stack"><h2>Settings</h2>
    <form class="card stack" id="lemon-form"><h3>Lemonade server</h3>
      <p class="muted small">Images, 3D, vision, music and sound effects come from Lemonade. Point this at another machine to use its models. Video rendering stays on this machine.</p>
      <label>Address<span class="help">Leave empty for this machine (${esc(s.default_url)})</span>
        <input type="url" name="lemonade_url" value="${esc(s.lemonade_url)}" placeholder="http://other-machine:13305/api/v1"></label>
      <label>API key<span class="help">Currently using ${esc(src)}. Type a new one to replace it; it's stored on this machine only and never shown again.</span>
        <input type="password" name="lemonade_key" autocomplete="off" placeholder="unchanged"></label>
      ${s.key_source === "portal" ? `<label class="check" style="padding:0"><input type="checkbox" name="clear_key"><span>Forget the saved key</span></label>` : ""}
      <div class="row"><button type="button" id="test">Test connection</button><button class="primary" type="submit">Save</button><span id="lemon-msg" class="small"></span></div>
      <div id="test-out"></div>
    </form>
    <div class="card stack"><h3>Chat &amp; vision model</h3>
      <p class="muted small">Writes storyboards and shot plans, describes your art and checks keyframes. The uncensored model is the same Qwen with its refusals removed (Heretic ablation): use it if the standard one refuses or tones down your ideas. Images, video and 3D are not affected.</p>
      <label class="check" style="padding:0"><input type="checkbox" id="uncensored" ${s.uncensored ? "checked" : ""}><span>Use the uncensored model <span class="muted small">(${esc(s.uncensored_model)})</span></span></label>
      <p class="small"><span class="muted">New jobs use:</span> <b id="chat-model">${esc(s.uncensored ? s.uncensored_model : s.standard_model)}</b> <span id="chat-msg"></span></p></div>
    <div class="card stack"><h3>This machine</h3>
      <p class="muted small">Video, storyboards and the Blender steps of 3D always run here, whichever Lemonade you use, so their parts are checked here rather than in the Lemonade test.</p>
      <div id="local-out" class="muted">Checking…</div></div></div>`;
  api("api/local").then(r => {
    const gpu = r.gpu_free_gb == null ? "" : `<p class="small">GPU memory free now: <b>${r.gpu_free_gb} GB</b> <span class="muted">(video needs about ${r.gpu_needed_gb} GB; when Lemonade runs here, video unloads its models to make room)</span></p>`;
    $("#local-out").className = "";
    $("#local-out").innerHTML = `<table class="models"><thead><tr><th>Part</th><th>Used for</th><th></th></tr></thead><tbody>${r.items.map(m =>
      `<tr><td>${esc(m.name)}${m.detail ? `<div class="muted small" style="font-family:inherit">${esc(m.detail)}</div>` : ""}</td><td class="muted">${esc(m.use)}</td><td>${m.ok ? `<span class="ok-text">installed</span>` : `<span class="bad-text">missing</span> <span class="muted small">${esc(m.fix)}</span>`}</td></tr>`).join("")}</tbody></table>${gpu}`;
  }).catch(e => { $("#local-out").innerHTML = `<p class="error">${esc(e.message)}</p>`; });
  $("#uncensored").onchange = async e => {
    try {
      const r = await api("api/settings/chat", { uncensored: e.target.checked });
      $("#chat-model").textContent = r.chat_model;
      $("#chat-msg").innerHTML = `<span class="ok-text">Saved.</span>`;
    } catch (err) {
      e.target.checked = !e.target.checked;
      $("#chat-msg").innerHTML = `<span class="bad-text">${esc(err.message)}</span>`;
    }
  };
  const form = $("#lemon-form");
  const vals =() => ({ lemonade_url: form.lemonade_url.value.trim(), lemonade_key: form.lemonade_key.value.trim(), clear_key: !!(form.clear_key && form.clear_key.checked) });
  $("#test").onclick = async () => {
    $("#test-out").innerHTML = `<p class="muted">Connecting…</p>`;
    try { showTest(await api("api/settings/test", vals())); } catch (e) { $("#test-out").innerHTML = `<p class="error">${esc(e.message)}</p>`; }
  };
  form.onsubmit = async e => {
    e.preventDefault();
    try {
      await api("api/settings", vals());
      $("#lemon-msg").innerHTML = `<span class="ok-text">Saved. New jobs use it.</span>`;
      form.lemonade_key.value = "";
      checkLemon();
    } catch (err) { $("#lemon-msg").innerHTML = `<span class="bad-text">${esc(err.message)}</span>`; }
  };
}

function showTest(r) {
  if (!r.ok) { $("#test-out").innerHTML = `<p class="error">${esc(r.error)}</p>`; return; }
  $("#test-out").innerHTML = `<p class="ok-text">Connected.</p><table class="models"><thead><tr><th>Model</th><th>Used for</th><th></th></tr></thead><tbody>${r.models.map(m =>
    `<tr><td>${esc(m.id)}</td><td class="muted">${esc(m.use)}</td><td>${m.present ? `<span class="ok-text">installed</span>` : `<span class="bad-text">missing</span> <span class="muted small">lemonade pull ${esc(m.id)}</span>`}</td></tr>`).join("")}</tbody></table>`;
}

async function checkLemon() {
  const d = $("#lemon-dot");
  try {
    const r = await api("api/settings/test", {});
    d.className = "dot " + (r.ok ? "ok" : "bad");
    d.title = r.ok ? "Lemonade connected" : `Lemonade: ${r.error}`;
    $("#menu-btn").classList.toggle("lemon-bad", !r.ok);
  } catch { d.className = "dot bad"; $("#menu-btn").classList.add("lemon-bad"); }
}

// ------------------------------------------------------------------ shell

function showLogin() {
  clearTimers();
  if (events) { events.close(); events = null; }
  $("#app").hidden = true; $("#login").hidden = false;
  $("#login-pw").focus();
}

$("#login-form").onsubmit = async e => {
  e.preventDefault();
  $("#login-err").textContent = "";
  try {
    await api("api/login", { password: $("#login-pw").value });
    $("#login-pw").value = "";
    start();
  } catch (err) { $("#login-err").textContent = err.message; }
};
// phone layout: the nav collapses behind a menu button (CSS shows it below 720px)
function setMenu(open) {
  document.querySelector("header").classList.toggle("menu-open", open);
  $("#menu-btn").setAttribute("aria-expanded", String(open));
}
$("#menu-btn").onclick = () => setMenu(!document.querySelector("header").classList.contains("menu-open"));
$("#nav").addEventListener("click", e => { if (e.target.closest("a")) setMenu(false); });
document.addEventListener("keydown", e => { if (e.key === "Escape") setMenu(false); });

$("#logout").onclick = async () => { await api("api/logout", {}); showLogin(); };

async function route() {
  clearTimers();
  const [page, ...rest] = (location.hash.slice(1) || "3d").split("/");
  const arg = rest.length ? decodeURIComponent(rest.join("/")) : undefined;
  const section = SECTION[page] || (pages[page] ? page : "3d");
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + section));
  const cur = $(`#nav a[href="#${section}"]`);
  $("#menu-label").textContent = cur ? cur.firstChild.textContent.trim() : "Menu";
  setMenu(false);
  try {
    await (pages[page] || pages["3d"])(arg);
    applyPrefill(pages[page] ? page : "3d");
  } catch (e) {
    if (e.message !== "log in") main.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
  updateBadge();
}

let started = false;
function start() {
  $("#login").hidden = true; $("#app").hidden = false;
  route();
  checkLemon();
  connectEvents();
  if (!started) {
    started = true;
    window.addEventListener("hashchange", route);
    bus.add(ev => { if (ev.type === "job" || ev.type === "reconnect") updateBadge(); });
    connectEvents();
  }
}

(async () => {
  const me = await fetch("api/me").then(r => r.json()).catch(() => ({ ok: false }));
  me.ok ? start() : showLogin();
})();
