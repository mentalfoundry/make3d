"use strict";
// Character packs: a VRM companion plus its animations, outfits, voice and persona, built by
// makepack from out/<name>/charpack.yaml. Uses app.js's helpers ($, esc, api, outUrl, listen,
// ask, tell, fmtSize, fmtTime, pages, main).

const PACK_PARTS_INFO = {
  model: "3D model (10–20 min)", vrm: "Avatar .vrm with expressions", looks: "Outfits (a 3D model each)",
  animations: "Animations", backgrounds: "Backgrounds", voice: "Voice sample", persona: "Persona and app settings",
  previews: "Preview pictures",
};
const ANIM_GROUPS = [
  ["idles", "Idles", "Utsuwa cycles these; Open WebUI plays the first while idle. They loop.", true],
  ["thinking", "Thinking", "Utsuwa only: loops until the reply starts.", true],
  ["listening", "Listening", "Open WebUI only: plays while you talk.", true],
  ["speaking", "Speaking", "Open WebUI only (Utsuwa's talking motion is built in).", true],
  ["emotes", "Emotes and gestures", "One-off clips the chat model picks by name and description (Utsuwa emotes, Open WebUI gestures, up to 16).", false],
];
const EXPRESSIONS = ["happy", "angry", "sad", "relaxed", "surprised", "blink", "aa", "ih", "ou", "ee", "oh"];
// Files are pack/ paths, except the clips: voice-animations/ sits beside pack/ (shared with makevrm)
const packPath = (name, rel) => rel.startsWith("voice-animations/") ? `${name}/${rel}` : `${name}/pack/${rel}`;
const packFile = (name, rel, files) => outUrl(packPath(name, rel)) + (files?.[rel] ? `?v=${files[rel].mtime}` : "");
const packDl = (name, rel) => outUrl(packPath(name, rel)) + "?dl=1";
const clipsOf = cfg => ANIM_GROUPS.flatMap(([g]) => (cfg.animations?.[g] || []).map(c => ({ ...c, group: g })));
const idOk = s => /^[a-z][a-z0-9_]{0,47}$/.test(s);
const toId = s => { const v = String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40); return /^[a-z]/.test(v) ? v : v ? "x_" + v : ""; };

async function runPack(body) {
  const j = await api("api/run/makepack", body);
  return j;
}

// ------------------------------------------------------------------ list + new pack

pages.pack = async function (name) {
  if (name) return packPage(decodeURIComponent(name));
  const [packs, tpl] = await Promise.all([api("api/packs"), api("api/pack-template")]);
  const lib = await api("api/library").catch(() => []);
  const rigged = lib.filter(x => x.kind === "model" && x.files.includes(`${x.name}-joints.json`) && x.files.includes(`${x.name}.blend`)).map(x => x.name);
  const t = tpl.config;
  main.innerHTML = `<div class="stack">
    <div><h2>Character packs</h2><p class="muted">A VRM companion and everything that goes with it: the avatar with blinking, moods and mouth shapes, extra outfits, animations made from text (idles, thinking, listening, speaking, emotes), backgrounds, a voice sample and the persona, ready for <b>Utsuwa</b> and <b>Open WebUI</b> voice calls.</p></div>
    ${packs.length ? `<div class="tiles">${packs.map(p => `<div class="tile"><a href="#pack/${encodeURIComponent(p.name)}">
      <div class="thumb"${p.thumb ? ` style="background-image:url('${outUrl(p.thumb)}')"` : ""}>${p.thumb ? "" : "☺"}</div></a>
      <div class="cap"><a href="#pack/${encodeURIComponent(p.name)}"><b>${esc(p.title)}</b><span class="kind">${p.built ? "Pack" : "Not built yet"} · ${fmtTime(p.mtime)}</span></a></div></div>`).join("")}</div>` : ""}
    <form class="card stack" id="pack-new"><h3>New character pack</h3>
      <div class="grid basic">
        <label>Name<input type="text" name="name" required placeholder="Mira" maxlength="40"></label>
        <label>Start from<select name="source"><option value="prompt">A description (makes a new 3D model)</option>
          ${rigged.length ? `<option value="existing">A rigged character in the library</option>` : ""}</select></label>
        <label class="full" data-src="prompt">What they look like<span class="help">Clothes, hair, build. Drawn in an A-pose, then built in 3D</span>
          <textarea name="prompt" placeholder="${esc((t.model?.prompt || "").trim())}"></textarea></label>
        <label data-src="prompt">Body<select name="build">${tpl.templates.map(n => `<option${n === (t.model?.build || "") ? " selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
        <label data-src="prompt">Style<span class="help">Optional: anime, realistic, cartoon, painted, or describe one</span><input type="text" name="style" maxlength="200"></label>
        <label data-src="existing" hidden>Character<select name="existing">${rigged.map(n => `<option>${esc(n)}</option>`).join("")}</select></label>
        <label class="full">Personality<span class="help">How they speak, behave and see the world</span>
          <textarea name="personality" placeholder="${esc((t.character?.personality || "").trim())}"></textarea></label>
        <label class="full">Voice<span class="help">A description for the voice sample (MOSS-TTS)</span><input type="text" name="voice" placeholder="${esc(t.voice?.description || "")}"></label>
      </div>
      <p class="small muted" style="margin:0">Starts with the template's outfit, 10 animations and a background; change them on the pack's page before or after building.</p>
      <div class="row"><button class="primary" type="submit" name="go" value="build">Create and build</button>
        <button type="submit" name="go" value="edit">Create, then edit first</button><span class="error" id="pack-err"></span></div>
    </form></div>`;
  const form = $("#pack-new");
  const syncSrc = () => form.querySelectorAll("[data-src]").forEach(l => { l.hidden = l.dataset.src !== form.elements.source.value; });
  form.elements.source.onchange = syncSrc; syncSrc();
  form.onsubmit = async e => {
    e.preventDefault();
    const go = e.submitter?.value || "edit", f = form.elements, err = $("#pack-err");
    err.textContent = "";
    const title = f.name.value.trim(), name = toId(title).replace(/_/g, "-");
    if (!name) { err.textContent = "give it a name"; return; }
    const cfg = structuredClone(t);
    cfg.character.name = title;
    if (f.personality.value.trim()) cfg.character.personality = f.personality.value.trim();
    if (f.voice.value.trim()) cfg.voice.description = f.voice.value.trim();
    if (f.source.value === "existing") cfg.model = { source: "existing", name: f.existing.value };
    else {
      if (!f.prompt.value.trim()) { err.textContent = "describe what they look like"; return; }
      cfg.model = { ...cfg.model, source: "prompt", prompt: f.prompt.value.trim(), build: f.build.value, style: f.style.value.trim() };
    }
    try {
      const r = await api(`api/pack/${encodeURIComponent(name)}`, { create: true, config: cfg });
      if (go === "build") { const j = await runPack({ name: r.name }); location.hash = `#pack/${encodeURIComponent(r.name)}`; return j; }
      location.hash = `#pack/${encodeURIComponent(r.name)}/edit`;
    } catch (x) { err.textContent = x.message; }
  };
};

// ------------------------------------------------------------------ one pack

let packViewer = null;
const packView = {};   // per pack: which avatar is shown, face close-up

async function packPage(arg) {
  const [name, sub] = arg.split("/");
  let info;
  try { info = await api(`api/pack/${encodeURIComponent(name)}`); }
  catch (e) { main.innerHTML = `<p class="error">${esc(e.message)}</p>`; return; }
  const cfg = info.config, files = info.files, st = packView[name] ||= { look: "", face: false };
  const has = rel => !!files[rel];
  const vrmRel = st.look ? `looks/${st.look}.vrm` : `${name}.vrm`;
  const clips = clipsOf(cfg);
  const busy = info.active.length > 0;
  const looks = (cfg.looks || []).filter(l => has(`looks/${l.id}.vrm`));
  const title = cfg.character?.name || name;

  const jobsHtml = info.active.map(j => `<a href="#jobs/${j.id}">${esc(j.title)}</a> <span class="muted">(${esc(j.status)})</span>`).join("<br>");
  const partBoxes = info.parts.map(p => `<label class="check"><input type="checkbox" name="part" value="${p}"><span>${esc(PACK_PARTS_INFO[p] || p)}</span></label>`).join("");

  main.innerHTML = `<div class="stack pack-page">
    <div class="row spread"><p class="small" style="margin:0"><a href="#pack">Character packs</a> / <b>${esc(title)}</b></p>
      <span class="row">${has(`${name}.vrm`) ? `<a class="button small" href="api/pack/${encodeURIComponent(name)}/zip" download>Download pack (.zip)</a>` : ""}</span></div>
    ${info.problems.length ? `<div class="notice">Fix before building: ${info.problems.map(esc).join("; ")}</div>` : ""}
    ${busy ? `<div class="notice">Building: ${jobsHtml}</div>` : ""}
    <div class="pack-top">
      <div class="card stack pack-viewer-card">
        ${has(`${name}.vrm`) ? `<div class="row spread"><select id="pv-look" class="small">${[["", "Main outfit"], ...looks.map(l => [l.id, `Look: ${l.id}`])].map(([v, t]) => `<option value="${esc(v)}"${v === st.look ? " selected" : ""}>${esc(t)}</option>`).join("")}</select>
          <span class="row"><button class="ghost small" id="pv-face" type="button">${st.face ? "Whole body" : "Face"}</button><button class="ghost small" id="pv-reset" type="button" title="Face the front">Reset view</button></span></div>
          <div id="pv" class="pack-viewer"><span class="muted small pv-msg">Loading the avatar…</span></div>
          <div class="pv-buttons"><span class="small muted">Expressions</span>${EXPRESSIONS.map(n => `<button class="ghost small" data-expr="${n}" type="button">${n}</button>`).join("")}</div>
          <p class="small muted" style="margin:0">Drag to turn, scroll to zoom. Clips on the right play here; one-off clips go back to the first idle.</p>`
        : `<p class="muted">No avatar yet. ${busy ? "It's being built." : "Build the pack to make it."}</p>${info.thumb ? `<img class="pack-thumb" src="${outUrl(info.thumb)}" alt="">` : ""}`}
      </div>
      <div class="stack pack-side">
      <div class="card stack">
        <h3 style="margin:0">Build</h3>
        <p class="small muted" style="margin:0">${has(`${name}.vrm`) ? "Built parts are kept: an existing 3D model or outfit isn't remade unless you tick it below." : "Builds the 3D model, avatar, outfits, animations, backgrounds, voice and persona. About 30 minutes from a description (mostly the 3D models), less from an existing character."}</p>
        <div class="row"><button class="primary" id="pk-build" type="button"${busy || info.problems.length ? " disabled" : ""}>${has(`${name}.vrm`) ? "Rebuild everything" : "Build the pack"}</button></div>
        <details><summary class="small">Only some parts</summary><div class="checks">${partBoxes}</div>
          <label class="check"><input type="checkbox" id="pk-rm"><span>Remake the 3D model</span></label>
          <label class="check"><input type="checkbox" id="pk-rl"><span>Redraw and remake the outfits</span></label>
          <button id="pk-parts" type="button" class="small"${busy ? " disabled" : ""}>Build ticked parts</button></details>
        ${has("voice.wav") ? `<div><span class="small muted">Voice sample</span><audio controls preload="none" src="${packFile(name, "voice.wav", files)}" style="width:100%"></audio></div>` : ""}
        ${has("README.md") ? `<p class="small" style="margin:0"><a href="${packFile(name, "README.md", files)}" target="_blank">Upload steps for Utsuwa and Open WebUI</a> · <a href="${packFile(name, "persona.txt", files)}" target="_blank">persona.txt</a></p>` : ""}
      </div>
        <div class="card stack pack-anims"><div class="row spread"><h3 style="margin:0">Animations</h3><span class="small muted">${clips.filter(c => has(`voice-animations/${c.id}.vrma`)).length} of ${clips.length} made</span></div>
          <div class="pack-anim-list">${ANIM_GROUPS.filter(([g]) => clips.some(c => c.group === g)).map(([g, label]) => `<h4>${esc(label)}</h4>${clips.filter(c => c.group === g).map(c => { const f = `voice-animations/${c.id}.vrma`, made = has(f);
            return `<div class="pack-anim" data-clip="${esc(c.id)}" title="${esc(c.prompt + (c.description ? "\n" + c.description : ""))}">
              ${made ? `<button class="small pa-play" data-play="${esc(c.id)}" type="button">▶ ${esc(c.name || c.id)}</button>` : `<span class="small pa-name">${esc(c.name || c.id)} <span class="muted">· not made</span></span>`}
              <span class="small muted pa-len">${esc(c.seconds ?? 4)} s</span>
              <button class="ghost small" data-take="${esc(c.id)}" type="button" title="Make it again with a new random seed"${busy ? " disabled" : ""}>${made ? "Another take" : "Make"}</button>
              ${made ? `<a class="small" href="${packDl(name, f)}" download title="Download">.vrma</a>` : ""}</div>`; }).join("")}`).join("")}</div>
          <p class="small muted" style="margin:0">Hover a clip for its prompt; edit prompts under Settings.</p></div>
      </div>
    </div>


    ${["faces.png", "animations.png"].some(has) || Object.keys(files).some(f => f.startsWith("backgrounds/")) ? `<div class="card stack"><h3 style="margin:0">Pictures</h3><div class="media-grid">
      ${Object.keys(files).filter(f => /^(faces|animations)\.png$|^backgrounds\/.*\.(png|jpe?g|webp)$/.test(f)).sort().map(f =>
        `<div class="media"><a href="${packFile(name, f, files)}" target="_blank"><img loading="lazy" src="${packFile(name, f, files)}" alt="${esc(f)}"></a><div class="cap"><span>${esc(f)}</span><span class="muted">${fmtSize(files[f].size)}</span></div></div>`).join("")}
    </div></div>` : ""}

    <details class="card" id="pk-settings"${sub === "edit" ? " open" : ""}><summary><h3 style="display:inline">Settings</h3> <span class="small muted">character, voice, model, outfits, animations, backgrounds</span></summary>
      <form id="pk-form" class="stack" style="margin-top:12px"></form></details>
  </div>`;

  // -- build buttons
  const start = async body => {
    try { await runPack({ name, ...body }); packPage(arg); } catch (e) { tell(e.message); }
  };
  $("#pk-build").onclick = () => start({});
  $("#pk-parts").onclick = () => {
    const only = [...main.querySelectorAll('input[name="part"]:checked')].map(i => i.value);
    if (!only.length) return tell("Tick the parts to build.");
    start({ only: only.join(","), rebuild_model: $("#pk-rm").checked, rebuild_looks: $("#pk-rl").checked });
  };
  main.querySelectorAll("[data-take]").forEach(b => b.onclick = async () => {
    const id = b.dataset.take;
    for (const [g] of ANIM_GROUPS) for (const c of cfg.animations?.[g] || []) if (c.id === id) c.seed = Math.floor(Math.random() * 2 ** 31);
    try {
      await api(`api/pack/${encodeURIComponent(name)}`, { config: cfg });
      await runPack({ name, only: "animations,previews", clips: id });
      packPage(arg);
    } catch (e) { tell(e.message); }
  });

  // -- viewer
  if (packViewer) { packViewer.dispose(); packViewer = null; }
  const box = $("#pv");
  if (box) {
    try {
      const { createViewer } = await import(new URL("static/vrmviewer.js", document.baseURI).href);
      if (!document.body.contains(box)) return;
      packViewer = createViewer(box);
      const idle = clips.find(c => c.group === "idles" && has(`voice-animations/${c.id}.vrma`));
      if (idle) packViewer.setIdle(packFile(name, `voice-animations/${idle.id}.vrma`, files));
      packViewer.setFace(st.face);
      await packViewer.load(packFile(name, vrmRel, files));
      box.querySelector(".pv-msg")?.remove();
    } catch (e) { box.innerHTML = `<p class="error small">The 3D view couldn't start: ${esc(e.message)}</p>`; }
    main.querySelectorAll("[data-play]").forEach(b => b.onclick = () => {
      const c = clips.find(x => x.id === b.dataset.play);
      main.querySelectorAll(".pack-anim.playing").forEach(x => x.classList.remove("playing"));
      b.closest(".pack-anim")?.classList.add("playing");
      const r = box.getBoundingClientRect();
      if (r.bottom < 80 || r.top > innerHeight - 80) box.scrollIntoView({ behavior: "smooth", block: "center" });
      packViewer?.play(packFile(name, `voice-animations/${c.id}.vrma`, files), { loop: c.group !== "emotes" });
      if (c.group !== "emotes" && c.group !== "idles") setTimeout(() => idle && packViewer?.setIdle(packFile(name, `voice-animations/${idle.id}.vrma`, files)), (c.seconds || 4) * 2000);
    });
    main.querySelectorAll("[data-expr]").forEach(b => b.onclick = () => {
      if (b.dataset.expr === "blink") packViewer?.express("blink", 1, 0.25);
      else packViewer?.express(b.dataset.expr, 1, 1.6);
    });
    const lk = $("#pv-look");
    if (lk) lk.onchange = () => { st.look = lk.value; packViewer?.load(packFile(name, st.look ? `looks/${st.look}.vrm` : `${name}.vrm`, files)); };
    const fb = $("#pv-face");
    if (fb) fb.onclick = () => { st.face = !st.face; packViewer?.setFace(st.face); fb.textContent = st.face ? "Whole body" : "Face"; };
    const rb = $("#pv-reset");
    if (rb) rb.onclick = () => packViewer?.reset();
  }

  settingsForm(name, info, arg, busy);

  // refresh when this pack's jobs change
  listen(ev => { if (ev.type === "job" && ev.outdir === name && ["done", "failed", "cancelled"].includes(ev.status)) packPage(arg); });
}

// ------------------------------------------------------------------ settings editor

function settingsForm(name, info, arg, busy) {
  const cfg = structuredClone(info.config);
  cfg.character ||= {}; cfg.voice ||= {}; cfg.model ||= {}; cfg.expressions ||= {}; cfg.animations ||= {};
  cfg.looks ||= []; cfg.backgrounds ||= [];
  const form = $("#pk-form");
  const inp = (path, label, o = {}) => {
    const v = path.split(".").reduce((a, k) => a?.[k], cfg) ?? "";
    const help = o.help ? `<span class="help">${esc(o.help)}</span>` : "";
    if (o.area) return `<label class="full">${esc(label)}${help}<textarea data-path="${path}">${esc(String(v).trim())}</textarea></label>`;
    if (o.options) return `<label>${esc(label)}${help}<select data-path="${path}">${o.options.map(([k, t]) => `<option value="${esc(k)}"${String(v) === k ? " selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
    if (o.file) {   // a file picked here is uploaded next to charpack.yaml and stored by name
      const local = v && !/^[\/~]/.test(v), url = local ? outUrl(`${name}/${v}`) + `?v=${Date.now()}` : "";
      const shown = !v ? `<span class="muted">none</span>` : local ? (o.file === "voice" ? `<audio controls preload="none" src="${url}"></audio>` : `<a href="${url}" target="_blank">${esc(v)}</a>`) : `<code>${esc(v)}</code>`;
      return `<div class="${o.full ? "full " : ""}pk-file"><span>${esc(label)}${help}</span><input type="hidden" data-path="${path}" value="${esc(v)}">
        <div class="row">${shown}<label class="button-like small">${v ? "Replace…" : "Choose file…"}<input type="file" data-upload="${o.file}" accept="${o.file === "voice" ? "audio/*,.wav,.mp3,.ogg,.flac,.m4a,.opus" : "image/png,image/jpeg,image/webp"}" hidden></label>
        ${v ? `<button class="ghost small" type="button" data-clear="${path}">Remove</button>` : ""}<span class="small muted" data-upmsg></span></div></div>`;
    }
    if (o.check) return `<label class="check"><input type="checkbox" data-path="${path}"${v !== false ? " checked" : ""}><span>${esc(label)}${help}</span></label>`;
    return `<label class="${o.full ? "full" : ""}">${esc(label)}${help}<input type="text" data-path="${path}" value="${esc(v)}"${o.ph ? ` placeholder="${esc(o.ph)}"` : ""}></label>`;
  };
  const rows = (key, list, cols) => `<div class="pack-rows" data-list="${key}">${list.map((r, i) => `<div class="pack-row" data-i="${i}">
      ${cols.map(([k, ph, cls]) => `<input type="${k === "seconds" ? "number" : "text"}" class="${cls || ""}" data-k="${k}" value="${esc(r[k] ?? "")}" placeholder="${esc(ph)}"${k === "seconds" ? ' min="0.5" max="10" step="0.5"' : ""}>`).join("")}
      <button class="ghost small danger" type="button" data-del title="Remove">✕</button></div>`).join("")}
    <button class="ghost small" type="button" data-add="${key}">+ Add</button></div>`;
  // emotes are picked by name and description; the loops only need what to do
  const clipCols = g => g === "emotes"
    ? [["id", "id", "pk-id"], ["name", "Name", "pk-name"], ["seconds", "s", "pk-sec"], ["prompt", "a person …", "pk-prompt"], ["description", "When to use it (the chat model reads this)", "pk-desc"]]
    : [["id", "id", "pk-id"], ["seconds", "s", "pk-sec"], ["prompt", "a person …", "pk-prompt"]];
  const m = cfg.model;
  form.innerHTML = `
    <h4>Character</h4><div class="grid">
      ${inp("character.name", "Name")}
      ${inp("character.app_mode", "Utsuwa mode", { options: [["companion", "Companion"], ["dating_sim", "Dating sim"]] })}
      ${inp("character.personality", "Personality", { area: true, help: "How they speak, behave and see the world. {{char}} and {{user}} work in Utsuwa" })}
      ${inp("character.system_prompt", "System prompt (optional)", { area: true, help: "Replaces Utsuwa's default framing. Leave out \"no emojis\" rules if you use emoji reactions in Open WebUI calls" })}
    </div>
    <h4>Voice</h4><div class="grid">
      ${inp("voice.description", "Voice description", { full: true, help: "For the MOSS-TTS sample. Utsuwa's voice is a global setting" })}
      ${inp("voice.sample_text", "Sample line (optional)", { full: true })}
      ${inp("voice.reference_wav", "Your own voice clip (optional)", { full: true, file: "voice", help: "10–20 s of clear speech, any common audio format. Used instead of the description; the first 30 s are kept" })}
    </div>
    <h4>3D model</h4><div class="grid">
      ${inp("model.source", "Start from", { options: [["prompt", "A description"], ["existing", "A rigged character in the library"], ["art", "Your own art (a picture of the character)"]] })}
      <span data-msrc="prompt">${inp("model.build", "Body", { options: info.templates.map(n => [n, n]) })}</span>
      <span data-msrc="prompt">${inp("model.style", "Style (optional)")}</span>
      <span data-msrc="existing">${inp("model.name", "Character", { options: info.rigged.map(n => [n, n]) })}</span>
      <span data-msrc="art" class="full">${inp("model.image", "Picture", { file: "art", full: true, help: "One character, whole body, plain background works best" })}</span>
      <span data-msrc="prompt" class="full">${inp("model.prompt", "What they look like", { area: true })}</span>
      ${inp("expressions.enabled", "Face expressions (blink, moods, mouth shapes)", { check: true })}
    </div>
    ${info.model_built && m.source !== "existing" ? `<p class="small muted" style="margin:0">The 3D model is built; changing the description only matters with <b>Remake the 3D model</b>.</p>` : ""}
    <h4>Outfits</h4><p class="small muted" style="margin:0">Each is redrawn from the character's concept picture by Flux and built in 3D (about 6 minutes each). Utsuwa: Wardrobe looks.</p>
    ${rows("looks", cfg.looks, [["id", "id", "pk-id"], ["prompt", "a white summer dress and sandals", "pk-prompt"]])}
    ${ANIM_GROUPS.map(([g, label, help]) => `<h4>${esc(label)}</h4><p class="small muted" style="margin:0">${esc(help)} Prompts: plain physical wording, "a person …", up to 10 s.</p>${rows("animations." + g, cfg.animations[g] || [], clipCols(g))}`).join("")}
    <h4>Backgrounds</h4>${rows("backgrounds", cfg.backgrounds, [["id", "id", "pk-id"], ["prompt", "cozy bedroom at dusk, warm lamp light, no people", "pk-prompt"]])}
    <div class="row"><button class="primary" type="submit"${busy ? " disabled" : ""}>Save settings</button>
      <span class="small muted">Then build the parts you changed above.</span><span class="error" id="pk-err"></span></div>`;

  const syncSrc = () => { const s = form.querySelector('[data-path="model.source"]').value;
    form.querySelectorAll("[data-msrc]").forEach(x => { x.hidden = x.dataset.msrc !== s; x.style.display = x.hidden ? "none" : "contents"; }); };
  form.querySelector('[data-path="model.source"]').onchange = syncSrc; syncSrc();

  const listAt = key => key.split(".").reduce((a, k) => a[k] ||= [], cfg);
  const collect = () => {   // form -> cfg
    form.querySelectorAll("[data-path]").forEach(el => {
      const keys = el.dataset.path.split("."), last = keys.pop();
      const obj = keys.reduce((a, k) => a[k] ||= {}, cfg);
      obj[last] = el.type === "checkbox" ? el.checked : el.value;
    });
    for (const wrap of form.querySelectorAll("[data-list]")) {
      const old = listAt(wrap.dataset.list);
      const fresh = [...wrap.querySelectorAll(".pack-row")].map(row => {
        const r = { ...(old[+row.dataset.i] || {}) };
        row.querySelectorAll("[data-k]").forEach(i => { const v = i.value.trim(); if (i.dataset.k === "seconds") { if (v) r.seconds = +v; } else if (v || r[i.dataset.k] != null) r[i.dataset.k] = v; });
        if (!r.id && (r.name || r.prompt)) r.id = toId(r.name || r.prompt.replace(/^a person /i, "")).slice(0, 30);
        return r;
      }).filter(r => r.id || r.prompt);
      const keys = wrap.dataset.list.split("."), last = keys.pop();
      keys.reduce((a, k) => a[k] ||= {}, cfg)[last] = fresh;
    }
    if (cfg.model.source === "existing") cfg.model = { source: "existing", name: cfg.model.name };
    else cfg.model.name = "";   // the hidden Character menu still has a value
    return cfg;
  };
  form.addEventListener("click", e => {
    const add = e.target.closest("[data-add]"), del = e.target.closest("[data-del]");
    if (!add && !del) return;
    collect();
    if (add) listAt(add.dataset.add).push(add.dataset.add.startsWith("animations") ? { seconds: add.dataset.add.endsWith("emotes") ? 3 : 8 } : {});
    if (del) { const wrap = del.closest("[data-list]"); listAt(wrap.dataset.list).splice(+del.closest(".pack-row").dataset.i, 1); }
    info.config = cfg; settingsForm(name, info, arg, busy); $("#pk-settings").open = true;
  });
  // picking a file uploads it, then saves the settings (with any other edits) so it sticks
  form.querySelectorAll("[data-upload]").forEach(i => i.onchange = async () => {
    const f = i.files[0], msg = i.closest(".pk-file").querySelector("[data-upmsg]");
    if (!f) return;
    msg.textContent = "Uploading…"; msg.classList.remove("error");
    try {
      const r = await api(`api/pack/${encodeURIComponent(name)}/upload`, { kind: i.dataset.upload, file: await readFile(f) });
      i.closest(".pk-file").querySelector("[data-path]").value = r.value;
      form.requestSubmit();
    } catch (x) { msg.textContent = x.message; msg.classList.add("error"); }
  });
  form.querySelectorAll("[data-clear]").forEach(b => b.onclick = () => {
    form.querySelector(`[data-path="${b.dataset.clear}"]`).value = ""; form.requestSubmit();
  });
  form.onsubmit = async e => {
    e.preventDefault();
    const err = $("#pk-err"); err.textContent = "";
    const c = collect();
    const bad = [...c.looks, ...c.backgrounds, ...clipsOf(c)].map(x => x.id).filter(id => !idOk(id));
    if (bad.length) { err.textContent = `ids start with a letter, then a-z 0-9 _ : ${bad.join(", ")}`; return; }
    try { await api(`api/pack/${encodeURIComponent(name)}`, { config: c }); location.hash = `#pack/${encodeURIComponent(name)}`; packPage(name); }
    catch (x) { err.textContent = x.message; }
  };
}
