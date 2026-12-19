"use strict";
// LoRAs: teach Flux one character, object or style, from your own pictures or a storyboard character.
// The training set is edited here (pictures + captions); captions are written by the vision model
// as pictures arrive, one at a time, straight from the page (not the job queue). Training is a job.

const LORA_KINDS = [
  ["character", "Character", "One person or creature, by name: face, hair, build (and outfit)"],
  ["object", "Object", "One specific thing: a sword, a car, a building, a logo'd product"],
  ["style", "Style", "A look: medium, palette, line work. The pictures can show anything"],
];
const LORA_TIPS = {
  character: "15–40 pictures of the same character. Vary the framing (close-ups and full body), angle, expression, setting and lighting. Avoid other people in the frame, sunglasses or hidden faces, and many near-identical shots. If every picture has the same background, the LoRA learns the background too.",
  object: "15–30 pictures of the same object from different sides and distances, in different places and light. Keep it the main thing in each picture; avoid crowds of other objects.",
  style: "20–40 pictures in the one style, showing many different subjects (people, places, objects, close and far), so the LoRA learns the look rather than the content. Avoid text, signatures and borders.",
};
const LORA_STEPS = [[750, "Quick"], [1250, "Standard"], [2000, "Thorough"]];
const LORA_TRY = {
  character: n => `${n} reading a map in a forest clearing, morning light`,
  object: n => `${n} on a wooden table in a busy tavern, candle light`,
  style: () => "a harbour town at sunset with fishing boats",
};
const loraKindName = k => (LORA_KINDS.find(x => x[0] === k) || [k, k])[1];

// Pictures go up resized to at most 2048 px and with phone-camera rotation applied (the vision
// model doesn't read EXIF orientation; training does, but this keeps both seeing the same thing)
async function loraPrep(file) {
  const MAX = 2048;
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: "from-image" }); }
  catch { return readFile(file); }
  const big = Math.max(bmp.width, bmp.height) > MAX;
  if (!big && file.type !== "image/jpeg") { bmp.close?.(); return readFile(file); }
  const k = big ? MAX / Math.max(bmp.width, bmp.height) : 1;
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);   // transparent PNGs: white, not black
  g.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close?.();
  return { filename: (file.name || "picture").replace(/\.[^.]+$/, "") + ".jpg", data: c.toDataURL("image/jpeg", 0.93) };
}

pages.lora = async function (arg) {
  if (arg) return loraProject(arg);
  const o = await api("api/lora");
  const mode = sessionStorage.getItem("lora-mode") || "gallery";
  main.innerHTML = `<div class="stack">
    <div><h2>Library</h2><p class="muted">A LoRA is a small add-on that teaches Flux one character, object or style, so it draws it the same way every time. Make one from your own pictures, or from a storyboard character. Once trained, pick it in <a href="#image">Images</a>; style LoRAs also appear in the Style menu of <a href="#3d">3D model</a>. Training takes about 3 hours on this machine; other jobs wait meanwhile.</p></div>
    ${sectionSwitch("library", "#lora")}
    ${o.train_ready ? "" : `<div class="notice small">The training environment isn't set up yet (README, "LoRAs"). You can still collect and caption pictures.</div>`}
    <div class="switch" role="tablist">
      <a href="#" role="tab" data-mode="gallery" class="${mode === "gallery" ? "active" : ""}">From your pictures</a>
      <a href="#" role="tab" data-mode="story" class="${mode === "story" ? "active" : ""}">From a storyboard</a></div>
    <form class="card stack" id="lora-new" ${mode === "gallery" ? "" : "hidden"}>
      <h3 style="margin:0">New LoRA</h3>
      <div><b class="small">What should it learn?</b>
        <div class="ann-targets" role="radiogroup">${LORA_KINDS.map(([v, t, d], i) =>
          `<label class="ann-target"><input type="radio" name="kind" value="${v}"${i === 0 ? " checked" : ""}><span><b>${t}</b><span class="muted small">${esc(d)}</span></span></label>`).join("")}</div></div>
      <div class="grid">
        <label>Name<span class="help">What you'll type in prompts, e.g. mara or oak-staff</span><input type="text" name="name" required maxlength="40" pattern="[a-zA-Z0-9][a-zA-Z0-9 -]{1,39}" autocomplete="off"></label>
        <label data-for="character object">It is<span class="help">A few words, e.g. "a woman", "an old dwarf", "a sword"</span><input type="text" name="subject" maxlength="80" placeholder="a woman"></label>
        <label data-for="object style">For model<span class="help">A LoRA only works with the model it was trained for</span><select name="base">${Object.entries(o.bases).map(([b, v]) =>
          `<option value="${b}"${v.ready ? "" : " disabled"}>${esc(v.label)}${v.ready ? "" : " (not installed)"}</option>`).join("")}</select></label>
        <label class="check" data-for="character"><input type="checkbox" name="clothes_vary"><span>Clothes change between pictures<span class="help">Then captions describe the clothes, and you can dress the character in prompts. Leave off for a character with one outfit.</span></span></label>
      </div>
      <p class="muted small" data-for="character">Character LoRAs are for Flux only. Only use photos of real people who have agreed to it.</p>
      <p class="muted small" data-for="object style">Z-Image and Chroma LoRAs can't be trained on pictures of real people: those are checked and refused at training.</p>
      <div class="row"><button class="primary" type="submit">Create and add pictures</button><span class="error" id="lora-err"></span></div>
    </form>
    <div class="card stack" id="lora-story" ${mode === "story" ? "" : "hidden"}>
      <h3 style="margin:0">From a storyboard character</h3>
      <p class="muted small">Flux draws about 24 training pictures of the character from their reference sheet (varied framing, angle, light and expression), and the vision model checks each one. About 25 minutes. Then look through them, and train.</p>
      ${o.stories.length ? o.stories.map(st => `<div class="stack"><b>${esc(st.title)}${st.title !== st.name ? ` <span class="muted small">(${esc(st.name)})</span>` : ""}</b><div class="lora-cast">${st.cast.map(c => `
        <div class="lora-castm">${c.sheet ? `<img src="${outUrl(c.sheet)}" alt="" loading="lazy">` : `<span class="thumb-ph">${ICON.story}</span>`}
          <div><b>${esc(c.name)}</b><span class="muted small">${esc(c.tag)}</span>
          ${c.project ? `<a class="button" href="#lora/${encodeURIComponent(c.name)}">Open</a>`
            : c.taken ? `<span class="muted small">Has a LoRA, made from ${esc(c.taken)}</span><a class="button" href="#lora/${encodeURIComponent(c.name)}">Open</a>`
            : !c.valid ? `<span class="muted small">Rename to lower-case letters to train</span>`
            : `<button type="button" data-story="${esc(st.name)}" data-who="${esc(c.name)}">Make training pictures</button>`}</div></div>`).join("")}</div></div>`).join("")
        : `<p class="muted">No storyboard has a character with a reference sheet yet.</p>`}
      <span class="error" id="lora-story-err"></span>
    </div>
    <div class="stack"><h3 style="margin:0">Your LoRAs</h3>
      ${o.projects.length ? `<div class="tiles">${o.projects.map(p => {
        const href = `#lora/${encodeURIComponent(p.name)}`;
        const state = p.busy ? "working…" : p.installed ? "ready" : p.images ? `${p.captioned}/${p.images} captioned` : "no pictures yet";
        return `<div class="tile"><a href="${href}"><div class="thumb"${p.thumb ? ` style="background-image:url('${outUrl(p.thumb)}');background-size:cover"` : ""}>${p.thumb ? "" : "✧"}</div></a>
          <div class="cap"><a href="${href}"><b>${esc(p.name)}</b><span class="kind">${loraKindName(p.kind)} · ${esc(o.bases[p.base]?.label || p.base)} · ${p.images} pictures · ${state}</span></a>
            <span class="item-actions"><button type="button" class="ghost small danger" data-del="${esc(p.name)}" data-inst="${p.installed ? 1 : ""}"${p.busy ? " disabled" : ""}>Delete</button></span></div></div>`;
      }).join("")}</div>` : `<p class="muted">None yet.</p>`}
      ${o.orphans.length ? `<div class="stack"><b class="small">Installed without a training set</b>
        <p class="muted small">LoRA files copied in by hand, or whose training set was deleted elsewhere.</p>
        ${o.orphans.map(x => `<div class="row small"><b>${esc(x.name)}</b><span class="muted">${esc(loraKindName(x.kind))} · ${esc(o.bases[x.base]?.label || x.base)}</span>
          <button type="button" class="small danger" data-orphan="${esc(x.name)}">Uninstall</button></div>`).join("")}</div>` : ""}
    </div></div>`;

  main.querySelectorAll("[data-del]").forEach(b => b.onclick = async () => {
    const n = b.dataset.del;
    if (!await ask(`Delete ${n}? Its training pictures and captions, its trained files${b.dataset.inst ? " and the installed LoRA (2D and storyboards stop using it)" : ""} go to the Trash.`, { ok: "Delete", danger: true })) return;
    try { await api(`api/lora/${encodeURIComponent(n)}/delete`, {}); pages.lora(); }
    catch (err) { if (err.message !== "log in") tell(err.message); }
  });
  main.querySelectorAll("[data-orphan]").forEach(b => b.onclick = async () => {
    const n = b.dataset.orphan;
    if (!await ask(`Uninstall ${n}? Its file goes to the Trash; 2D and storyboards stop using it.`, { ok: "Uninstall", danger: true })) return;
    try { await api(`api/lora-installed/${encodeURIComponent(n)}/uninstall`, {}); pages.lora(); }
    catch (err) { if (err.message !== "log in") tell(err.message); }
  });

  main.querySelectorAll("[data-mode]").forEach(a => a.onclick = e => {
    e.preventDefault();
    try { sessionStorage.setItem("lora-mode", a.dataset.mode); } catch { }
    main.querySelectorAll("[data-mode]").forEach(b => b.classList.toggle("active", b === a));
    $("#lora-new").hidden = a.dataset.mode !== "gallery";
    $("#lora-story").hidden = a.dataset.mode !== "story";
  });

  const form = $("#lora-new");
  const syncKind = () => {
    const k = form.elements.kind.value;
    form.querySelectorAll("[data-for]").forEach(el => el.hidden = !el.dataset.for.split(" ").includes(k));
    form.elements.subject.placeholder = k === "object" ? "a sword" : "a woman";
  };
  form.querySelectorAll("[name=kind]").forEach(r => r.onchange = syncKind);
  syncKind();
  form.onsubmit = async e => {
    e.preventDefault();
    $("#lora-err").textContent = "";
    const f = form.elements;
    try {
      const m = await api("api/lora", { name: f.name.value.trim().toLowerCase().replace(/\s+/g, "-"), kind: f.kind.value,
        subject: f.subject.value.trim(), clothes_vary: f.clothes_vary.checked,
        base: o.allowed[f.kind.value].includes(f.base.value) ? f.base.value : "flux" });
      location.hash = `#lora/${encodeURIComponent(m.name)}`;
    } catch (err) { $("#lora-err").textContent = err.message; }
  };

  main.querySelectorAll("[data-story]").forEach(b => b.onclick = async () => {
    b.disabled = true;
    try {
      await api("api/run/charlora", { step: "dataset", story: b.dataset.story, character: b.dataset.who });
      location.hash = `#lora/${encodeURIComponent(b.dataset.who)}`;
    } catch (err) { $("#lora-story-err").textContent = err.message; b.disabled = false; }
  });
};

async function loraProject(name) {
  let info = await api(`api/lora/${encodeURIComponent(name)}`);
  const m = info.meta;
  const cards = new Map();   // file -> card element
  let capQueue = [], capRunning = false, capStop = false, capDone = 0, capTotal = 0;

  main.innerHTML = `<div class="stack">
    <div><a href="#lora" class="small">← LoRAs</a>
      <h2 style="margin:4px 0">${esc(m.name)} <span class="kind">${loraKindName(m.kind)} LoRA · for ${esc(info.base_label)}</span></h2>
      <p class="muted small" id="lr-sub"></p></div>
    <div id="lr-active"></div>
    <div class="card stack">
      <div class="row spread"><h3 style="margin:0">Training pictures</h3><span class="small" id="lr-count"></span></div>
      <p class="muted small">${esc(LORA_TIPS[m.kind])}</p>
      <div class="ann-drop lora-drop" id="lr-drop" tabindex="0"><div class="muted">Drop pictures here, paste one (Ctrl+V), or choose below. Captions are written as they arrive.</div></div>
      <div class="row">
        <label class="button-like">Choose pictures<input type="file" id="lr-file" accept="image/png,image/jpeg,image/webp" multiple hidden></label>
        <button type="button" id="lr-lib">From library</button>
        <span class="small" id="lr-up"></span>
      </div>
      <div id="lr-picker" class="stack" hidden></div>
      <div class="row" id="lr-caprow"></div>
      <div class="lora-grid" id="lr-grid"></div>
    </div>
    <details class="card" id="lr-settings"><summary><b>Caption settings</b> <span class="muted small">trigger word, what it is, notes for the captions</span></summary>
      <form class="stack" style="margin-top:12px"><div class="grid">
        <label>Trigger word<span class="help">The made-up word the LoRA learns. Prompts can use the name (${esc(m.name)}): it's swapped for this</span><input type="text" name="trigger" value="${esc(m.trigger)}" pattern="[a-z0-9]{3,20}" maxlength="20"></label>
        ${m.kind === "style" ? "" : `<label>It is<span class="help">e.g. "a woman", "a sword"</span><input type="text" name="subject" value="${esc(m.subject)}" maxlength="80"></label>`}
        ${m.kind === "character" ? `<label class="check"><input type="checkbox" name="clothes_vary"${m.outfit ? "" : " checked"}><span>Clothes change between pictures<span class="help">Captions then describe the clothes</span></span></label>` : ""}
      </div>
      <label>Notes for the captions<span class="help">Anything the vision model should know, e.g. "she always has a red scarf: don't mention it", "the creature is a fox spirit, not a dog"</span><textarea name="notes" rows="2" maxlength="1000">${esc(m.notes)}</textarea></label>
      <div class="row"><button type="submit">Save</button><span class="small muted">New captions follow these. To redo the existing ones, use <b>Rewrite all</b>.</span><span class="small" id="lr-set-msg"></span></div></form>
    </details>
    <div class="card stack" id="lr-train"></div>
    <div class="card stack" id="lr-result" hidden></div>
    <div class="card stack" id="lr-remove"></div>
  </div>`;

  const grid = $("#lr-grid");
  const url = f => outUrl(`loras/${m.name}/data/${f}`);
  const locked = () => info.locked;

  // ---------------------------------------------------------- picture cards
  function cardHtml(im) {
    return `<div class="lora-pic${im.problem ? " flagged" : ""}" data-file="${esc(im.file)}">
      <a href="${url(im.file)}?v=${im.mtime}" target="_blank" class="lora-img"><img loading="lazy" src="${url(im.file)}?v=${im.mtime}" alt="${esc(im.file)}"><span class="lora-busy" hidden><span class="spinner" aria-hidden="true"></span></span></a>
      <textarea rows="4" aria-label="caption for ${esc(im.file)}" placeholder="${im.caption == null ? "Waiting for a caption…" : ""}">${esc(im.caption ?? "")}</textarea>
      <div class="lora-pic-foot"><span class="small lora-note"></span>
        <span class="item-actions"><button type="button" class="ghost small" data-act="re" title="The vision model writes it again">Rewrite</button><button type="button" class="ghost small danger" data-act="rm" title="Take it out of the training set">Remove</button></span></div></div>`;
  }
  function noteHtml(im, el) {
    const ta = el.querySelector("textarea");
    const parts = [];
    if (im.problem) parts.push(`<span class="bad-text" title="The vision model thinks this is a weak training picture">⚠ ${esc(im.problem)}</span>`);
    if (im.real_person && info.lora_limit != null) parts.push(`<span class="bad-text" title="${esc(info.base_label)} LoRAs can't be trained on real people">real person</span>`);
    const cap = ta.value.trim();
    if (cap && !new RegExp(`\\b${m.trigger}\\b`).test(cap)) parts.push(`<span class="warn-text" title="Training adds it to the start">no trigger word</span>`);
    if (!parts.length && im.by) parts.push(`<span class="muted">${im.by === "you" ? "edited by you" : "by the vision model"}</span>`);
    el.querySelector(".lora-note").innerHTML = parts.join(" · ");
    el.classList.toggle("flagged", !!im.problem || (!!im.real_person && info.lora_limit != null));
  }
  function bindCard(el, im) {
    const ta = el.querySelector("textarea");
    let saved = ta.value;
    const save = async () => {
      const text = ta.value.trim();
      if (text === saved.trim() || !text) { if (!text) ta.value = saved; return; }
      try {
        await api(`api/lora/${encodeURIComponent(m.name)}/caption`, { file: im.file, text });
        saved = ta.value; im.caption = text; im.by = "you"; delete ta.dataset.dirty;
        noteHtml(im, el);
      } catch (err) { if (err.message !== "log in") tell(err.message); }
    };
    ta.oninput = () => { ta.dataset.dirty = "1"; };
    ta.onblur = save;
    ta.onkeydown = e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); ta.blur(); } };
    el.querySelector("[data-act=re]").onclick = () => { capQueue.unshift(im.file); capTotal++; runCaptions(); };
    el.querySelector("[data-act=rm]").onclick = async () => {
      try {
        await api(`api/lora/${encodeURIComponent(m.name)}/remove`, { files: [im.file] });
        capQueue = capQueue.filter(f => f !== im.file);
        el.remove(); cards.delete(im.file);
        info.images = info.images.filter(x => x.file !== im.file);
        drawCounts();
      } catch (err) { if (err.message !== "log in") tell(err.message); }
    };
    el._setSaved = v => { saved = v; };
    noteHtml(im, el);
  }
  // Add new cards, drop removed ones, refresh captions nobody is typing in
  function syncGrid() {
    const have = new Set(info.images.map(i => i.file));
    for (const [f, el] of cards) if (!have.has(f)) { el.remove(); cards.delete(f); }
    for (const im of info.images) {
      let el = cards.get(im.file);
      if (!el) {
        const t = document.createElement("div");
        t.innerHTML = cardHtml(im);
        el = t.firstElementChild;
        grid.appendChild(el);
        cards.set(im.file, el);
        bindCard(el, im);
        continue;
      }
      const ta = el.querySelector("textarea");
      if (document.activeElement !== ta && !ta.dataset.dirty && im.caption != null && ta.value !== im.caption) {
        ta.value = im.caption; el._setSaved(im.caption);
      }
      noteHtml(im, el);
    }
    // keep file order (uploads are numbered, so this is the order they came in)
    info.images.forEach(im => grid.appendChild(cards.get(im.file)));
    grid.querySelectorAll("textarea, button").forEach(x => x.disabled = locked());
  }

  function drawCounts() {
    const n = info.images.length, done = info.images.filter(i => i.caption).length;
    const flagged = info.images.filter(i => i.problem).length;
    $("#lr-count").innerHTML = `<b>${n}</b> pictures · ${done} captioned${flagged ? ` · <span class="bad-text">${flagged} flagged</span>` : ""}`;
    const missing = info.images.filter(i => !i.caption && !capQueue.includes(i.file)).map(i => i.file);
    const row = $("#lr-caprow");
    if (capRunning) {
      row.innerHTML = `<span class="spinner" aria-hidden="true"></span><span class="small">Writing captions: ${capDone} of ${capTotal}…</span><button type="button" class="small" id="lr-capstop">Stop</button>`;
      $("#lr-capstop").onclick = () => { capStop = true; };
    } else {
      row.innerHTML = (missing.length ? `<button type="button" class="primary" id="lr-capmiss">Write ${missing.length} missing caption${missing.length > 1 ? "s" : ""}</button>` : "")
        + (n ? `<button type="button" id="lr-capall" title="The vision model rewrites every caption (yours too)">Rewrite all</button>` : "")
        + (n ? `<span class="muted small">Captions say what changes between pictures and leave out what the LoRA should learn${m.kind === "style" ? " (the style)" : m.kind === "object" ? " (its look)" : m.outfit ? " (looks and outfit)" : " (looks)"}. Edit any you like: click away to save.</span>` : "");
      $("#lr-capmiss")?.addEventListener("click", () => queueCaptions(missing));
      $("#lr-capall")?.addEventListener("click", async () => {
        if (info.images.some(i => i.by === "you") && !await ask("Rewrite every caption, including ones you edited?", { ok: "Rewrite all" })) return;
        queueCaptions(info.images.map(i => i.file));
      });
      row.querySelectorAll("button").forEach(b => b.disabled = locked());
    }
    drawTrain();
  }

  // ---------------------------------------------------------- captions, one at a time
  function queueCaptions(files) {
    for (const f of files) if (!capQueue.includes(f)) { capQueue.push(f); capTotal++; }
    runCaptions();
  }
  async function runCaptions() {
    if (capRunning) return drawCounts();
    capRunning = true; capStop = false;
    drawCounts();
    while (capQueue.length && !capStop && location.hash.startsWith("#lora/")) {
      const f = capQueue.shift();
      const el = cards.get(f), im = info.images.find(i => i.file === f);
      if (!el || !im) { capDone++; continue; }
      el.querySelector(".lora-busy").hidden = false;
      try {
        const r = await api(`api/lora/${encodeURIComponent(m.name)}/recaption`, { file: f });
        Object.assign(im, { caption: r.caption, problem: r.problem, by: "vision" });
        const ta = el.querySelector("textarea");
        if (document.activeElement !== ta) { ta.value = r.caption; el._setSaved(r.caption); delete ta.dataset.dirty; }
        noteHtml(im, el);
      } catch (err) {
        if (err.message === "log in") break;
        el.querySelector(".lora-note").innerHTML = `<span class="bad-text">${esc(err.message)}</span>`;
        if (/Lemonade|took too long|connect/i.test(err.message)) { capStop = true; }
      } finally { el.querySelector(".lora-busy").hidden = true; }
      capDone++;
      drawCounts();
    }
    capRunning = false; capQueue = capStop ? [] : capQueue; capDone = 0; capTotal = capQueue.length;
    if (location.hash.startsWith("#lora/")) drawCounts();
  }

  // ---------------------------------------------------------- adding pictures
  async function addFiles(files) {
    files = [...files].filter(f => /^image\/(png|jpeg|webp)$/.test(f.type));
    if (!files.length) { $("#lr-up").innerHTML = `<span class="bad-text">Use png, jpg or webp pictures</span>`; return; }
    if (locked()) { tell("A job is drawing or training with this set; wait for it first."); return; }
    const added = [];
    for (let i = 0; i < files.length; i++) {
      $("#lr-up").textContent = `Adding ${i + 1} of ${files.length}…`;
      try {
        const r = await api(`api/lora/${encodeURIComponent(m.name)}/add`, { image: await loraPrep(files[i]) });
        added.push(r.file);
      } catch (err) {
        if (err.message === "log in") return;
        $("#lr-up").innerHTML = `<span class="bad-text">${esc(files[i].name)}: ${esc(err.message)}</span>`;
        break;
      }
    }
    if (added.length) {
      $("#lr-up").textContent = `Added ${added.length}.`;
      await refresh();
      queueCaptions(added);
    }
  }
  async function addFromLibrary(paths) {
    const added = [];
    for (let i = 0; i < paths.length; i++) {
      $("#lr-up").textContent = `Adding ${i + 1} of ${paths.length}…`;
      try { added.push((await api(`api/lora/${encodeURIComponent(m.name)}/add`, { from: paths[i] })).file); }
      catch (err) { if (err.message !== "log in") $("#lr-up").innerHTML = `<span class="bad-text">${esc(err.message)}</span>`; break; }
    }
    if (added.length) { $("#lr-up").textContent = `Added ${added.length}.`; await refresh(); queueCaptions(added); }
  }
  $("#lr-file").onchange = e => { addFiles(e.target.files); e.target.value = ""; };
  const drop = $("#lr-drop");
  drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); addFiles(e.dataTransfer.files); });
  loraPaste = files => addFiles(files);

  // Library: pick an item, tick pictures, add them
  $("#lr-lib").onclick = async () => {
    const pk = $("#lr-picker");
    if (!pk.hidden) { pk.hidden = true; return; }
    const lib = (await api("api/library")).filter(x => x.files.some(f => /\.(png|jpe?g|webp)$/i.test(f)));
    pk.hidden = false;
    pk.innerHTML = `<div class="ann-pick">${lib.map((x, i) => `<button type="button" class="ann-item" data-i="${i}" title="${esc(x.name)}">
      ${x.thumb ? `<img loading="lazy" src="${outUrl(x.thumb)}" alt="">` : `<span class="thumb-ph">${ICON[x.kind] || ""}</span>`}<span class="small">${esc(x.name)}</span></button>`).join("")}</div>`;
    pk.querySelectorAll(".ann-item").forEach(b => b.onclick = () => {
      const x = lib[+b.dataset.i];
      const files = x.files.filter(f => /\.(png|jpe?g|webp)$/i.test(f)).slice(0, 120);
      const sel = new Set();
      pk.innerHTML = `<div class="row small"><button type="button" class="small ghost" id="lr-back">← All items</button><b>${esc(x.name)}</b>
          <button type="button" class="small" id="lr-all">Select all</button><button type="button" class="small primary" id="lr-addsel" disabled>Add selected</button></div>
        <div class="ann-pick">${files.map(f => `<button type="button" class="ann-file" data-f="${esc(f)}" aria-pressed="false" title="${esc(f)}"><img loading="lazy" src="${outUrl(`${x.path}/${f}`)}" alt=""><span class="small">${esc(f)}</span></button>`).join("")}</div>`;
      const upd = () => { $("#lr-addsel").disabled = !sel.size; $("#lr-addsel").textContent = sel.size ? `Add ${sel.size}` : "Add selected"; };
      pk.querySelectorAll(".ann-file").forEach(fb => fb.onclick = () => {
        const f = fb.dataset.f;
        sel.has(f) ? sel.delete(f) : sel.add(f);
        fb.setAttribute("aria-pressed", String(sel.has(f))); fb.classList.toggle("sel", sel.has(f)); upd();
      });
      $("#lr-all").onclick = () => { pk.querySelectorAll(".ann-file").forEach(fb => { sel.add(fb.dataset.f); fb.classList.add("sel"); fb.setAttribute("aria-pressed", "true"); }); upd(); };
      $("#lr-back").onclick = () => { pk.hidden = true; $("#lr-lib").click(); };
      $("#lr-addsel").onclick = () => { pk.hidden = true; addFromLibrary([...sel].map(f => `${x.path}/${f}`)); };
    });
  };

  // ---------------------------------------------------------- settings
  $("#lr-settings form").onsubmit = async e => {
    e.preventDefault();
    const f = e.target.elements, body = { trigger: f.trigger.value.trim(), notes: f.notes.value };
    if (f.subject) body.subject = f.subject.value.trim();
    if (f.clothes_vary) body.clothes_vary = f.clothes_vary.checked;
    try {
      Object.assign(m, await api(`api/lora/${encodeURIComponent(m.name)}/settings`, body));
      $("#lr-set-msg").innerHTML = `<span class="ok-text">Saved</span>`;
      await refresh();
    } catch (err) { $("#lr-set-msg").innerHTML = `<span class="bad-text">${esc(err.message)}</span>`; }
  };

  // ---------------------------------------------------------- training
  function drawTrain() {
    const box = $("#lr-train");
    const n = info.images.length, done = info.images.filter(i => i.caption).length;
    const flagged = info.images.filter(i => i.problem).length;
    const training = info.active.find(a => a.step === "train");
    const checks = [
      [n >= 10, n >= 15 ? `${n} pictures` : n >= 10 ? `${n} pictures (works; 15 or more is better)` : `${n} pictures: at least 10 needed`],
      [done === n && n > 0, done === n ? "every picture has a caption" : `${n - done} still need a caption`],
      [!flagged, flagged ? `${flagged} flagged by the vision model: look at them, remove any that don't belong` : "nothing flagged"],
    ];
    const people = info.lora_limit == null ? 0 : info.images.filter(i => i.real_person).length;
    if (info.lora_limit != null) checks.push([people <= info.lora_limit, people > info.lora_limit
      ? `${people} pictures show a real person: ${info.base_label} LoRAs can't learn real people, remove them`
      : "no real people (pictures not checked yet are checked when training starts)"]);
    const ready = n >= 10 && done === n && info.train_ready && !capRunning && people <= (info.lora_limit ?? Infinity);
    box.innerHTML = `<h3 style="margin:0">Train</h3>
      <ul class="lora-checks">${checks.map(([ok, t], i) => `<li class="${ok ? "ok-text" : i === 2 ? "warn-text" : "bad-text"}">${ok ? "✓" : i === 2 ? "!" : "✗"} ${esc(t)}</li>`).join("")}</ul>
      ${training ? `<p class="small">Training is ${training.status === "queued" ? "queued" : "running"}: <a href="#jobs/${esc(training.id)}">see the job</a></p>${etaHtml(training.eta)}` : `
      <div class="row"><label class="inline">Length <select id="lr-steps">${LORA_STEPS.map(([s, t]) =>
        `<option value="${s}"${s === 1250 ? " selected" : ""}>${t}: ${s} steps, ${fmtLeft(s * info.secs_per_step + 600).replace("about ", "~")}</option>`).join("")}</select></label>
        <button class="primary" id="lr-go"${ready && !info.locked ? "" : " disabled"}>${info.installed ? "Train again" : "Start training"}</button></div>
      <p class="muted small">Training unloads Lemonade's models: chat and pictures in Open WebUI are slow to come back while it runs, and other portal jobs wait. The desktop keeps a slice of the GPU. It installs itself when done.</p>`}
      ${info.train_ready ? "" : `<p class="bad-text small">The training environment isn't set up (README, "LoRAs").</p>`}`;
    $("#lr-go")?.addEventListener("click", async () => {
      const steps = +$("#lr-steps").value;
      if (!await ask(`Train ${m.name} for ${steps} steps? It takes ${fmtLeft(steps * info.secs_per_step + 600)}, and other jobs wait until it's done.`, { ok: "Start training" })) return;
      try {
        const j = await api("api/run/charlora", { step: "train", name: m.name, steps });
        location.hash = `#jobs/${j.id}`;
      } catch (err) { if (err.message !== "log in") tell(err.message); }
    });
  }

  function drawResult() {
    const box = $("#lr-result");
    if (!info.installed && !info.samples.length) { box.hidden = true; return; }
    box.hidden = false;
    const byStep = {};
    info.samples.forEach(s => (byStep[s.step] ||= []).push(s.file));
    const steps = Object.keys(byStep).map(Number).filter(s => s > 0).sort((a, b) => a - b);
    box.innerHTML = `<h3 style="margin:0">${info.installed ? "Ready to use" : "Trained"}</h3>
      ${info.installed ? `<p class="small">Installed${info.meta.installed?.checkpoint && info.meta.installed.checkpoint !== "final" ? ` (from step ${info.meta.installed.checkpoint})` : ""} at strength ${info.installed.weight}. ${m.kind === "style"
          ? `Pick it in the Style menu in Images and describe any scene: “in ${esc(info.installed.trigger)} style” is added for you. It's also in the Style menu of 3D model.`
          : `Pick it in Images (Advanced › Character or object LoRA) and write <b>${esc(m.name)}</b> in the prompt where it should appear.`}</p>
        <div class="row"><button class="primary" id="lr-try">Try it in Images</button>
        <button type="button" id="lr-uninst" title="Stop using it; the training set and trained files stay, so it can be installed again">Uninstall</button>
        ${info.meta.source?.story ? `<a class="button" href="#story/${encodeURIComponent(info.meta.source.story)}">Open the storyboard</a>` : ""}</div>` : ""}
      ${steps.length ? `<p class="muted small">Test pictures drawn during training (on the base model, so softer than the real thing). If a later step looks overcooked, install an earlier one.</p>
        <div class="lora-samples">${steps.map(s => `<figure><div>${byStep[s].map(f => `<a href="${outUrl(f)}" target="_blank"><img loading="lazy" src="${outUrl(f)}" alt="step ${s}"></a>`).join("")}</div><figcaption class="small muted">step ${s}</figcaption></figure>`).join("")}</div>` : ""}
      ${info.checkpoints.length && info.trained ? `<details><summary class="small">Use an earlier save or another strength</summary><div class="row" style="margin-top:8px">
        <label class="inline">Save <select id="lr-cp"><option value="">final</option>${info.checkpoints.map(c => `<option value="${c}">step ${c}</option>`).join("")}</select></label>
        <label class="inline">Strength <input type="number" id="lr-w" min="0.3" max="2" step="0.05" value="${info.installed?.weight ?? 1.1}" style="width:5em"></label>
        <button id="lr-inst">Install</button></div><p class="muted small">1.1 suits most; lower it if pictures look glossy or over-sharpened, raise it if the likeness is weak.</p></details>` : ""}`;
    $("#lr-try")?.addEventListener("click", () => sendTo("image", { model: m.base || "flux", lora: m.name, prompt: LORA_TRY[m.kind](m.name) }));
    $("#lr-uninst")?.addEventListener("click", uninstall);
    $("#lr-inst")?.addEventListener("click", async () => {
      try {
        const j = await api("api/run/charlora", { step: "install", name: m.name, checkpoint: $("#lr-cp").value || undefined, weight: $("#lr-w").value });
        tell(`Installing: it takes a few seconds (job ${j.id}).`);
      } catch (err) { if (err.message !== "log in") tell(err.message); }
    });
  }

  function drawHead() {
    const src = info.meta.source;
    $("#lr-sub").innerHTML = `Trigger word <code>${esc(info.meta.trigger)}</code>${m.kind !== "style" ? ` · ${esc(info.meta.subject)}` : ""}`
      + (src?.story ? ` · from storyboard <a href="#story/${encodeURIComponent(src.story)}">${esc(src.story)}</a>` : "")
      + (info.installed ? ` · <span class="ok-text">installed</span>` : info.trained ? " · trained, not installed" : "");
    drawRemove();
    const a = info.active;
    $("#lr-active").innerHTML = a.length ? `<div class="notice small stack">${a.map(j => `<div><b>${esc(j.title)}</b> · ${j.status} · <a href="#jobs/${esc(j.id)}">job</a>${j.step === "dataset" ? " · pictures appear below as they're drawn" : ""}${j.eta ? etaHtml(j.eta, true) : ""}</div>`).join("")}${info.locked ? `<div class="muted">The set can't be changed until this finishes.</div>` : ""}</div>` : "";
    $("#lr-drop").classList.toggle("disabled", info.locked);
  }

  async function uninstall() {
    if (!await ask(`Uninstall ${m.name}? ${info.meta.source?.story ? "2D and the storyboard stop" : "2D stops"} using it. The training set and trained files stay, so you can install it again from here.`, { ok: "Uninstall", danger: true })) return;
    try { await api(`api/lora/${encodeURIComponent(m.name)}/uninstall`, {}); await refresh(); }
    catch (err) { if (err.message !== "log in") tell(err.message); }
  }

  function drawRemove() {
    const box = $("#lr-remove"), busy = info.active.length > 0;
    const size = info.train_bytes ? ` (${fmtSize(info.train_bytes)})` : "";
    box.innerHTML = `<h3 style="margin:0">Remove</h3>
      ${info.installed ? `<div class="row"><button type="button" id="lr-uninst2"${busy ? " disabled" : ""}>Uninstall</button>
        <span class="muted small">Stop using it in Images${info.meta.source?.story ? " and the storyboard" : ""}. The training set and trained files stay, so it can be installed again.</span></div>` : ""}
      <div class="row"><button type="button" class="danger" id="lr-delall"${busy ? " disabled" : ""}>Delete ${esc(m.name)}</button>
        <span class="muted small">The training pictures and captions, the trained files${size}${info.installed ? " and the installed LoRA" : ""}, all to the Trash (restorable from the file manager).</span></div>
      ${busy ? `<p class="muted small">A job is working on this; wait for it or cancel it first.</p>` : ""}`;
    $("#lr-uninst2")?.addEventListener("click", uninstall);
    $("#lr-delall").onclick = async () => {
      if (!await ask(`Delete ${m.name}? ${info.images.length} training picture${info.images.length === 1 ? "" : "s"} and ${info.images.length === 1 ? "its caption" : "their captions"}, the trained files${size}${info.installed ? " and the installed LoRA" : ""} go to the Trash.`, { ok: "Delete", danger: true })) return;
      try { await api(`api/lora/${encodeURIComponent(m.name)}/delete`, {}); location.hash = "#lora"; }
      catch (err) { if (err.message !== "log in") tell(err.message); }
    };
  }

  async function refresh() {
    try { info = await api(`api/lora/${encodeURIComponent(m.name)}`); }
    catch (err) { if (/no such/.test(err.message)) location.hash = "#lora"; return; }
    drawHead(); syncGrid(); drawCounts(); drawResult();
  }

  drawHead(); syncGrid(); drawCounts(); drawResult();
  listen(ev => {
    if ((ev.type === "lora" && ev.name === m.name) || (ev.type === "job" && ev.outdir === `loras/${m.name}`) || ev.type === "reconnect") refresh();
  });
  // pictures appear on disk while a storyboard set is drawn, and training's ETA moves: look again now and then
  timers.push(setInterval(() => { if (info.active.length && !capRunning) refresh(); }, 15000));
}

// Paste pictures into an open LoRA page
let loraPaste = null;
document.addEventListener("paste", e => {
  if (!loraPaste || !location.hash.startsWith("#lora/") || e.target.closest?.("textarea, input")) return;
  const files = [...(e.clipboardData?.items || [])].filter(i => i.type.startsWith("image/")).map(i => i.getAsFile());
  if (files.length) { e.preventDefault(); loraPaste(files); }
});
