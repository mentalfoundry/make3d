"use strict";
// 2D characters: concept art, sprite sets at classic sizes, visual-novel portrait builder.
// Uses app.js's helpers ($, esc, api, outUrl, F, fieldHtml, formValues, tile, listen, timers, ...).

const SPRITE_SETS = [["idle", "Idle (breathing, breeze)"], ["run", "Running"], ["slide", "Sliding"], ["jump", "Jumping (and landing)"],
  ["hit", "Minor damage (flinch)"], ["damage", "Major damage (knockback)"], ["attack", "Attack"],
  ["walk8", "8-direction walk (top-down)"]];
const DEFAULT_SPRITE_SETS = ["idle", "run", "slide", "jump", "hit", "damage"];
const SPRITE_SIZES = [16, 24, 32, 48, 64, 96, 128];
const EXPRESSION_LIST = ["happy", "laughing", "sad", "crying", "angry", "shocked", "surprised",
  "embarrassed", "smug", "worried", "determined"];
const STYLE_OPTIONS = [["anime", "Anime / visual novel"], ["pixel", "Pixel art"], ["cartoon", "Cartoon"],
  ["chibi", "Chibi"], ["comic", "Comic book"], ["painterly", "Painterly"]];

const checks = (name, items, on) => `<div class="checks">${items.map(([v, t]) =>
  `<label class="check"><input type="checkbox" name="${name}" value="${esc(v)}"${on.includes(v) ? " checked" : ""}><span>${esc(t)}</span></label>`).join("")}</div>`;
const checked = (form, name) => [...form.querySelectorAll(`input[name="${name}"]:checked`)].map(i => i.value);

async function run2d(body, errEl) {
  try {
    const job = await api("api/run/make2d", body);
    location.hash = `#jobs/${job.id}`;
  } catch (e) { if (errEl) errEl.textContent = e.message; else tell(e.message); }
}

pages["2d"] = async function (name) {
  if (name) return charPage(name);
  const lib = (await api("api/library")).filter(x => x.kind === "2d");
  const fields = [
    F.text("name", "Name", { req: true, ph: "hero" }),
    F.sel("style", "Art style", STYLE_OPTIONS),
    F.area("description", "Description", { ph: "a young adventurer with spiky red hair, a green hooded tunic, leather boots and a round shield on the back", help: "Leave empty if you upload concept art: the vision model describes it" }),
    F.file("image", "Or start from your own concept art", { help: "Full body, ideally front view on a plain background" }),
    F.num("options", "Variations", { adv: "Run", min: 1, max: 8, step: 1, ph: "4", help: "Drawn side by side, pick one after" }),
    F.num("seed", "Seed", { adv: "Run", min: 0, step: 1, ph: "42" }),
  ];
  main.innerHTML = `<div class="stack">
    <div><h2>2D characters</h2><p class="muted">Concept art, then platformer sprite sets (running, sliding, jumping and landing, minor and major damage, or your own) at classic sprite sizes, and visual-novel portraits you build from interchangeable eyes, noses and mouths.</p></div>
    ${lib.length ? `<div class="tiles">${lib.map(tile).join("")}</div>` : ""}
    <form class="card stack" id="tool-form"><h3>New character</h3>${fieldsHtml(fields, "make2d")}
      <div class="row"><button class="primary" type="submit">Draw concept art</button><span class="error" id="form-err"></span></div>
    </form></div>`;
  if (lib.length) bindItemButtons(main.querySelector(".tiles"), () => pages["2d"]());
  const form = $("#tool-form");
  bindFields(form, fields);
  form.onsubmit = async e => {
    e.preventDefault();
    $("#form-err").textContent = "";
    await run2d({ step: "new", ...await formValues(form, fields) }, $("#form-err"));
  };
};

// ------------------------------------------------------------------ character page

const view2d = {};   // per character: chosen sprite size, background, portrait choices (kept across refreshes)

async function charPage(name) {
  const info = await api(`api/2d/${encodeURIComponent(name)}`);
  const c = info.character, st = view2d[name] ||= { size: null, bg: "checker", portrait: null };
  const base = `2d/${name}`, v = f => `${outUrl(`${base}/${f}`)}?v=${info.mtimes[f] || ""}`;
  const busy = info.active.length > 0;
  const sets = Object.entries(info.sets);
  const sizes = [...new Set(sets.flatMap(([, s]) => s.sizes))].sort((a, b) => a - b);
  if (!sizes.includes(st.size)) st.size = sizes.includes(48) ? 48 : sizes[sizes.length - 1] ?? null;
  const pick = (c.concept_source || "").match(/^option-(\d+)$/)?.[1];

  main.innerHTML = `<div class="stack">
    <div class="row spread"><p class="small" style="margin:0"><a href="#2d">2D characters</a> / <b>${esc(name)}</b></p>
      <span class="row"><a class="button ghost small" href="api/2d/${encodeURIComponent(name)}/zip?part=all" download>Download all</a>${itemButtons(base, name)}</span></div>
    ${busy ? `<div class="notice small">${info.active.map(j => `<a href="#jobs/${j.id}">${esc(j.title)}</a> (${j.status})`).join("<br>")}</div>` : ""}

    <section class="card stack" id="concept">
      <h3>Concept</h3>
      <div class="concepts">${info.concepts.length ? info.concepts.map(f => {
        const n = f.match(/\d+/)[0];
        return `<figure class="${n === pick ? "chosen" : ""}"><a href="${v(f)}" target="_blank"><img src="${v(f)}" alt="option ${n}"></a>
          <figcaption>${n === pick ? "<b>in use</b>" : `<button class="ghost small" data-pick="${n}"${busy ? " disabled" : ""}>Use this</button>`}</figcaption></figure>`;
      }).join("") : `<figure class="chosen"><img src="${v("concept.png")}" alt="concept"><figcaption>your concept art</figcaption></figure>`}</div>
      <p class="muted small">${esc(c.description)}</p>
    </section>

    <section class="card stack" id="sprites">
      <div class="row spread"><h3>Sprites</h3>
        ${sizes.length ? `<span class="row small">
          <label class="inline">Size <select id="sp-size">${sizes.map(s => `<option${s === st.size ? " selected" : ""}>${s}</option>`).join("")}</select></label>
          <label class="inline">Background <select id="sp-bg">${[["checker", "checker"], ["light", "light"], ["dark", "dark"]].map(([k, t]) => `<option value="${k}"${k === st.bg ? " selected" : ""}>${t}</option>`).join("")}</select></label>
          <a href="${outUrl(`${base}/sprites/sheet-${st.size}.png`)}" target="_blank">sheet</a>
          <a href="${outUrl(`${base}/sprites/atlas-${st.size}.json`)}?dl=1" download>atlas</a>
          <a href="api/2d/${encodeURIComponent(name)}/zip?part=sprites" download>zip</a></span>` : ""}</div>
      <div class="sprite-sets bg-${st.bg}" id="sp-sets">${sets.length ? sets.map(([k, s]) => spriteSetHtml(name, k, s, st.size, busy)).join("") : `<p class="muted">No sprites yet.</p>`}</div>
      <details${sets.length ? "" : " open"}><summary>Draw sprite sets</summary>
        <form class="stack" id="sp-form">
          <p class="muted small">Each frame is drawn from a side view of the character, checked by the vision model (the weak ones are drawn again), cut out, scaled to the same body size and set on a shared baseline. About 1–2 minutes a frame; the standard sets are 28 frames. Idle isn't drawn: it's made in seconds from the standing sprite (breathing, and a breeze in the hair and clothes). The 8-direction walk is for top-down games, seen from above at about 30°: 5 directions are drawn (a standing pose and 6 walking frames each, about 35 drawings), the 3 facing left are mirrored, and a standing pose for each direction comes free.</p>
          <div><b class="small">Sets</b>${checks("sets", SPRITE_SETS, sets.length ? [] : DEFAULT_SPRITE_SETS)}</div>
          ${sizeFields(c)}
          <div class="row"><button class="primary" type="submit"${busy ? " disabled" : ""}>Draw</button>
            <label class="check"><input type="checkbox" name="redraw"><span>Redraw frames that already exist</span></label>
            <span class="error" id="sp-err"></span></div>
        </form></details>
      <details><summary>New pose set from a prompt</summary>
        <form class="stack" id="add-form"><div class="grid">
          <label class="full">What should it show?<input type="text" name="add" placeholder="casting a fireball from both hands" required></label>
          <label>Frames<input type="number" name="frames" min="2" max="8" step="1" placeholder="the model decides"></label></div>
          <div class="row"><button class="primary" type="submit"${busy ? " disabled" : ""}>Plan and draw</button><span class="error" id="add-err"></span></div>
        </form></details>
      ${sets.length ? `<details><summary>Re-make the sizes (no drawing)</summary>
        <form class="stack" id="pack-form">${sizeFields(c)}
          <div class="row"><button class="primary" type="submit"${busy ? " disabled" : ""}>Re-make</button><span class="error" id="pack-err"></span></div>
        </form></details>` : ""}
    </section>

    <section class="card stack" id="portrait"><h3>Portrait</h3><div id="pt-body"></div></section>
  </div>`;

  bindItemButtons(main, p => { location.hash = p ? `#2d/${p.split("/").pop()}` : "#2d"; });
  main.querySelectorAll("[data-pick]").forEach(b => b.onclick = async () => {
    try { await api(`api/2d/${encodeURIComponent(name)}/pick`, { option: +b.dataset.pick }); charPage(name); }
    catch (e) { tell(e.message); }
  });
  const sizeSel = $("#sp-size");
  if (sizeSel) sizeSel.onchange = () => { st.size = +sizeSel.value; charPage(name); };
  const bgSel = $("#sp-bg");
  if (bgSel) bgSel.onchange = () => { st.bg = bgSel.value; $("#sp-sets").className = `sprite-sets bg-${st.bg}`; };
  animateSprites(name, info, st.size);
  main.querySelectorAll("[data-redo]").forEach(b => b.onclick = async () => {
    const [set, frame] = b.dataset.redo.split(":");
    if (await ask(`Draw frame ${frame} of "${set}" again?`, { ok: "Redraw" })) run2d({ step: "sprites", name, sets: [set], only: frame });
  });
  main.querySelectorAll("[data-redoset]").forEach(b => b.onclick = async () => {
    if (await ask(`Draw every frame of ${b.dataset.label || b.dataset.redoset} again? The other animations stay as they are.`, { ok: "Redraw" })) run2d({ step: "sprites", name, sets: [b.dataset.redoset], redraw: true });
  });
  const spf = $("#sp-form");
  spf.onsubmit = e => {
    e.preventDefault();
    const s = checked(spf, "sets");
    if (!s.length) { $("#sp-err").textContent = "pick at least one set"; return; }
    run2d({ step: "sprites", name, sets: s, redraw: spf.elements.redraw.checked, ...sizeValues(spf) }, $("#sp-err"));
  };
  const af = $("#add-form");
  af.onsubmit = e => {
    e.preventDefault();
    run2d({ step: "sprites", name, add: af.elements.add.value.trim(), ...(af.elements.frames.value ? { frames: af.elements.frames.value } : {}), ...sizeValues(af) }, $("#add-err"));
  };
  const pf = $("#pack-form");
  if (pf) pf.onsubmit = e => { e.preventDefault(); run2d({ step: "pack", name, ...sizeValues(pf) }, $("#pack-err")); };

  portraitSection(name, info, busy);
  listen(ev => {
    if ((ev.type === "2d" && ev.name === name) ||
        (ev.type === "job" && ev.outdir === `2d/${name}` && !["queued"].includes(ev.status))) charPage(name);
  });
}

function sizeFields(c) {
  const have = c.sizes || SPRITE_SIZES;
  return `<div><b class="small">Sizes (px)</b>${checks("sizes", SPRITE_SIZES.map(s => [String(s), `${s}×${s}`]), have.map(String))}</div>
    <div class="grid">
      <label>Look<select name="look"><option value="pixel"${c.look !== "smooth" ? " selected" : ""}>Pixel art: shared palette, hard edges</option><option value="smooth"${c.look === "smooth" ? " selected" : ""}>Smooth: scaled down, soft edges</option></select></label>
      <label>Colours<input type="number" name="colors" min="2" max="64" step="1" placeholder="12–32 by size"></label>
      <label>Outline<select name="outline"><option value="auto">At 48 px and smaller</option><option value="on">Always</option><option value="off">Never</option></select></label>
    </div>`;
}
const sizeValues = f => ({ sizes: checked(f, "sizes"), look: f.elements.look.value, outline: f.elements.outline.value,
  ...(f.elements.colors.value ? { colors: f.elements.colors.value } : {}) });

function spriteSetHtml(name, key, s, size, busy) {
  const base = `2d/${name}/sprites/${key}`;
  const frames = Array.from({ length: s.count }, (_, i) => String(i + 1).padStart(2, "0"));
  const has = s.sizes.includes(size);
  const zoom = Math.max(1, Math.floor(160 / (size || 160)));
  const custom = key !== "idle-base" && !s.procedural;   // nothing to redraw in these
  return `<div class="sprite-set">
    <div class="row spread"><b>${esc(s.label)}</b><span class="row"><span class="muted small">${s.frames.length} frame${s.frames.length === 1 ? "" : "s"} · ${s.fps} fps</span>
      ${custom ? `<button type="button" class="small" data-redoset="${esc(key)}" data-label="${esc(s.label)}"${busy ? " disabled" : ""} title="Draw every frame of this animation again">↻ Redraw</button>` : ""}</span></div>
    ${!s.count ? `<p class="muted small">${s.drawn.length} of ${s.frames.length} frames drawn; the sized sprites are made after the last one.</p>`
      : has ? `<canvas class="sprite-anim" data-set="${esc(key)}" width="${size * zoom}" height="${size * zoom}"></canvas>`
      : `<p class="muted small">Not made at ${size}px: re-make the sizes.</p>`}
    <div class="frames">${frames.map((f, i) => {
      const ck = s.checks?.[String(i + 1)];
      const tip = (s.frames[i] || "") + (ck ? `\nsame ${ck.same}/10, pose ${ck.pose}/10, clean ${ck.clean}/10${ck.problem ? ` (${ck.problem})` : ""}` : "");
      return `<figure title="${esc(tip)}"><img src="${outUrl(`${base}/hd/${f}.png`)}?v=${s.mtime}" alt="frame ${i + 1}">
        ${custom ? `<button class="ghost small" data-redo="${esc(key)}:${i + 1}"${busy ? " disabled" : ""} title="Draw this frame again">↻ ${i + 1}</button>` : ""}</figure>`;
    }).join("")}</div>
    ${has ? `<span class="small"><a href="${outUrl(`${base}/${size}/sheet.png`)}?v=${s.mtime}" target="_blank">strip</a> · <a href="${outUrl(`${base}/${size}/anim.gif`)}?v=${s.mtime}" target="_blank">gif</a></span>` : ""}
  </div>`;
}

function animateSprites(name, info, size) {
  main.querySelectorAll("canvas.sprite-anim").forEach(cv => {
    const s = info.sets[cv.dataset.set];
    const imgs = Array.from({ length: s.count }, (_, i) => {
      const im = new Image();
      im.src = `${outUrl(`2d/${name}/sprites/${cv.dataset.set}/${size}/${String(i + 1).padStart(2, "0")}.png`)}?v=${s.mtime}`;
      return im;
    });
    const ctx = cv.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    let k = 0;
    const tick = () => {
      const im = imgs[k % imgs.length];
      if (im.complete && im.naturalWidth) {
        ctx.clearRect(0, 0, cv.width, cv.height);
        ctx.drawImage(im, 0, 0, cv.width, cv.height);
      }
      k++;
    };
    tick();
    timers.push(setInterval(tick, 1000 / Math.max(1, s.fps)));
  });
}

// ------------------------------------------------------------------ portrait builder

function portraitSection(name, info, busy) {
  const body = $("#pt-body"), p = info.portrait;
  const form = `<details${p ? "" : " open"}><summary>${p ? "Draw the portrait again" : "Draw a portrait"}</summary>
    <form class="stack" id="pt-form">
      <p class="muted small">A front-facing bust from the concept, a few face-shape variants of it, then each expression and nose as an edit of the same bust. The eyes (with brows), nose and mouth of each are cut out so you can mix them on any outline. About 13 minutes (under a minute an image).</p>
      <div class="grid"><label>Face outlines<input type="number" name="outlines" min="1" max="5" step="1" placeholder="3"></label></div>
      <div><b class="small">Expressions</b>${checks("expressions", EXPRESSION_LIST.map(e => [e, e]), EXPRESSION_LIST)}</div>
      <div class="row"><button class="primary" type="submit"${busy ? " disabled" : ""}>Draw</button><span class="error" id="pt-err"></span></div>
    </form></details>`;
  if (!p) {
    body.innerHTML = form;
  } else {
    const exprs = p.parts.eyes.map(x => x.name);
    body.innerHTML = `<div class="pt-builder">
      <div class="pt-stage"><canvas id="pt-canvas" width="${p.size[0]}" height="${p.size[1]}"></canvas></div>
      <div class="pt-controls stack">
        ${pickerHtml("base", "Face outline", p.bases.map((b, i) => [String(i), `${i + 1}`, b.shape]))}
        ${pickerHtml("eyes", "Eyes", p.parts.eyes.map(x => [x.name, x.name]))}
        ${pickerHtml("nose", "Nose", [["none", "as drawn"], ...p.parts.nose.map(x => [x.name, x.name === "base" ? "outline 1's" : x.name])])}
        ${pickerHtml("mouth", "Mouth", p.parts.mouth.map(x => [x.name, x.name]))}
        <p class="muted small">Drag on the picture to move the part you last picked (arrow keys nudge it). Parts come from outline 1 and are fitted to each outline's boxes.</p>
        <div class="row"><button class="ghost small" id="pt-reset">Reset position</button>
          <label class="check small"><input type="checkbox" id="pt-boxes"><span>Edit face boxes</span></label>
          <button class="ghost small" id="pt-saveboxes" hidden>Save boxes</button></div>
        <div class="row"><input type="text" id="pt-label" placeholder="name, e.g. happy-blush" style="max-width:220px">
          <button class="primary small" id="pt-save">Save</button><button class="ghost small" id="pt-dl">Download PNG</button></div>
        <div class="row"><button class="ghost small" id="pt-all">Save every expression on this outline</button>
          <a class="small" href="api/2d/${encodeURIComponent(name)}/zip?part=portrait" download>zip</a></div>
        <span class="error" id="pt-msg"></span>
      </div></div>
      ${p.saved?.length ? `<h4>Saved</h4><div class="pt-saved">${p.saved.map(s => `<figure>
        <img src="${outUrl(`2d/${name}/portrait/${s.file}`)}?v=${p.mtime}" alt="${esc(s.label)}" data-load="${esc(s.label)}" title="Load these choices">
        <figcaption>${esc(s.label)} <button class="link small" data-unsave="${esc(s.label)}">✕</button></figcaption></figure>`).join("")}</div>` : ""}
      <details><summary>Redraw or add expressions</summary>
        <form class="stack" id="pt-redo">
          <div><b class="small">Redraw</b>${checks("only", exprs.filter(e => e !== "neutral").map(e => [e, e]), [])}</div>
          <label>Add an expression<input type="text" name="add" placeholder="winking playfully"></label>
          <div class="row"><button class="primary" type="submit"${busy ? " disabled" : ""}>Draw</button><span class="error" id="redo-err"></span></div>
        </form></details>
      ${form}`;
    portraitBuilder(name, info);
  }
  const f = $("#pt-form");
  f.onsubmit = async e => {
    e.preventDefault();
    if (p && !await ask("Draw the whole portrait again? Saved expressions keep their images, but the parts are replaced.", { ok: "Redraw" })) return;
    run2d({ step: "portrait", name, expressions: checked(f, "expressions"), new_base: !!p,
      ...(f.elements.outlines.value ? { outlines: f.elements.outlines.value } : {}) }, $("#pt-err"));
  };
  const r = $("#pt-redo");
  if (r) r.onsubmit = e => {
    e.preventDefault();
    const only = checked(r, "only"), add = r.elements.add.value.trim();
    if (!only.length && !add) { $("#redo-err").textContent = "pick expressions to redraw or describe a new one"; return; }
    run2d({ step: "portrait", name, only, ...(add ? { add } : {}) }, $("#redo-err"));
  };
}

const pickerHtml = (kind, label, opts) => `<div class="pt-pick" data-kind="${kind}"><b class="small">${label}</b>
  <div class="opts">${opts.map(([v, t, tip]) => `<button class="opt" data-v="${esc(v)}"${tip ? ` title="${esc(tip)}"` : ""}>${esc(t)}</button>`).join("")}</div></div>`;

const imgCache = new Map();
function loadImg(url) {
  if (!imgCache.has(url)) imgCache.set(url, new Promise((res, rej) => {
    const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url;
  }));
  return imgCache.get(url);
}

function portraitBuilder(name, info) {
  const p = info.portrait, st = view2d[name];
  const sel = st.portrait ||= { base: "0", eyes: "neutral", nose: "none", mouth: "neutral", offsets: {}, active: "eyes" };
  const cv = $("#pt-canvas"), ctx = cv.getContext("2d");
  const url = f => `${outUrl(`2d/${name}/portrait/${f}`)}?v=${p.mtime}`;
  const part = (kind, n) => p.parts[kind].find(x => x.name === n);
  let editBoxes = false, boxes = null;

  // a part's rectangle on the chosen outline: drawn for outline 1, fitted to this outline's boxes
  function rectOn(kind, prt, bi) {
    const b1 = p.bases[0].boxes[kind], bk = p.bases[bi].boxes[kind];
    const sx = bk[2] / b1[2], sy = bk[3] / b1[3], [x, y, w, h] = prt.rect;
    const o = sel.offsets[`${bi}:${kind}`] || [0, 0];
    return [bk[0] + (x - b1[0]) * sx + o[0], bk[1] + (y - b1[1]) * sy + o[1], w * sx, h * sy];
  }
  async function draw() {
    const bi = +sel.base;
    const layers = [[await loadImg(url(p.bases[bi].file))]];
    for (const kind of ["nose", "mouth", "eyes"]) {
      const prt = part(kind, sel[kind]);
      if (prt && !(bi === 0 && sel[kind] === (kind === "nose" ? "base" : "neutral") && !sel.offsets[`${bi}:${kind}`]))
        layers.push([await loadImg(url(prt.file)), rectOn(kind, prt, bi)]);
    }
    ctx.clearRect(0, 0, cv.width, cv.height);
    for (const [im, r] of layers) r ? ctx.drawImage(im, ...r) : ctx.drawImage(im, 0, 0, cv.width, cv.height);
    if (editBoxes) {
      ctx.lineWidth = 3;
      for (const [k, col] of [["eyes", "#2f9be0"], ["nose", "#e0a640"], ["mouth", "#e0503c"]]) {
        const [x, y, w, h] = boxes[k];
        ctx.strokeStyle = col; ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = col; ctx.fillRect(x + w - 12, y + h - 12, 12, 12);
      }
    }
  }
  function mark() {
    main.querySelectorAll(".pt-pick").forEach(g => g.querySelectorAll(".opt").forEach(b =>
      b.classList.toggle("on", sel[g.dataset.kind] === b.dataset.v)));
    main.querySelectorAll(".pt-pick").forEach(g => g.classList.toggle("active", g.dataset.kind === sel.active));
  }
  main.querySelectorAll(".pt-pick").forEach(g => g.addEventListener("click", e => {
    const b = e.target.closest(".opt"); if (!b) return;
    sel[g.dataset.kind] = b.dataset.v;
    if (g.dataset.kind !== "base") sel.active = g.dataset.kind;
    if (editBoxes) boxes = JSON.parse(JSON.stringify(p.bases[+sel.base].boxes));
    mark(); draw();
  }));

  // dragging: moves the active part, or (editing boxes) a box / its corner
  const at = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; };
  let drag = null;
  cv.onpointerdown = e => {
    const [x, y] = at(e);
    if (editBoxes) {
      for (const k of ["eyes", "nose", "mouth"]) {
        const [bx, by, bw, bh] = boxes[k];
        if (x >= bx + bw - 16 && x <= bx + bw + 4 && y >= by + bh - 16 && y <= by + bh + 4) { drag = { k, resize: true, x, y, b: [...boxes[k]] }; break; }
        if (x >= bx && x <= bx + bw && y >= by && y <= by + bh) { drag = { k, x, y, b: [...boxes[k]] }; break; }
      }
    } else {
      const key = `${sel.base}:${sel.active}`;
      drag = { key, x, y, o: [...(sel.offsets[key] || [0, 0])] };
    }
    if (drag) { try { cv.setPointerCapture(e.pointerId); } catch { } }
  };
  cv.onpointermove = e => {
    if (!drag) return;
    const [x, y] = at(e), dx = x - drag.x, dy = y - drag.y;
    if (drag.k) boxes[drag.k] = drag.resize ? [drag.b[0], drag.b[1], Math.max(8, drag.b[2] + dx), Math.max(8, drag.b[3] + dy)]
      : [drag.b[0] + dx, drag.b[1] + dy, drag.b[2], drag.b[3]];
    else sel.offsets[drag.key] = [drag.o[0] + dx, drag.o[1] + dy];
    draw();
  };
  cv.onpointerup = cv.onpointercancel = () => { drag = null; };
  cv.tabIndex = 0;
  cv.onkeydown = e => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!d || editBoxes) return;
    e.preventDefault();
    const key = `${sel.base}:${sel.active}`, o = sel.offsets[key] || [0, 0], s = e.shiftKey ? 8 : 1;
    sel.offsets[key] = [o[0] + d[0] * s, o[1] + d[1] * s];
    draw();
  };
  $("#pt-reset").onclick = () => { delete sel.offsets[`${sel.base}:${sel.active}`]; draw(); };
  $("#pt-boxes").onchange = e => {
    editBoxes = e.target.checked;
    boxes = JSON.parse(JSON.stringify(p.bases[+sel.base].boxes));
    $("#pt-saveboxes").hidden = !editBoxes;
    draw();
  };
  $("#pt-saveboxes").onclick = async () => {
    try {
      await api(`api/2d/${encodeURIComponent(name)}/boxes`, { base: +sel.base, boxes });
      $("#pt-msg").textContent = +sel.base === 0 ? "saved; the parts were cut again" : "saved";
    } catch (e) { $("#pt-msg").textContent = e.message; }
  };
  const combo = () => ({ base: +sel.base, eyes: sel.eyes, nose: sel.nose, mouth: sel.mouth,
    offsets: Object.fromEntries(Object.entries(sel.offsets).filter(([k]) => k.startsWith(`${sel.base}:`))) });
  const label = () => $("#pt-label").value.trim() || `${sel.eyes === sel.mouth ? sel.eyes : `${sel.eyes}-${sel.mouth}`}${+sel.base ? `-o${+sel.base + 1}` : ""}`;
  async function saveOne(lbl) {
    const was = editBoxes; editBoxes = false; await draw(); editBoxes = was;
    await api(`api/2d/${encodeURIComponent(name)}/save`, { label: lbl, png: cv.toDataURL("image/png"), combo: combo() });
    if (was) draw();
  }
  $("#pt-save").onclick = async () => { try { await saveOne(label()); } catch (e) { $("#pt-msg").textContent = e.message; } };
  $("#pt-dl").onclick = async () => {
    const was = editBoxes; editBoxes = false; await draw(); editBoxes = was;
    const a = document.createElement("a");
    a.href = cv.toDataURL("image/png"); a.download = `${name}-${label()}.png`; a.click();
    if (was) draw();
  };
  $("#pt-all").onclick = async () => {
    const keep = { eyes: sel.eyes, mouth: sel.mouth };
    try {
      for (const e of p.parts.eyes.map(x => x.name)) {
        sel.eyes = e; sel.mouth = part("mouth", e) ? e : keep.mouth;
        $("#pt-msg").textContent = `saving ${e}…`;
        await saveOne(`${e}${+sel.base ? `-o${+sel.base + 1}` : ""}`);
      }
      Object.assign(sel, keep);
    } catch (e) { $("#pt-msg").textContent = e.message; }
  };
  main.querySelectorAll("[data-load]").forEach(im => im.onclick = () => {
    const s = p.saved.find(x => x.label === im.dataset.load)?.combo;
    if (!s) return;
    Object.assign(sel, { base: String(s.base ?? 0), eyes: s.eyes, nose: s.nose, mouth: s.mouth });
    for (const [k, v] of Object.entries(s.offsets || {})) sel.offsets[k] = v;
    $("#pt-label").value = im.dataset.load;
    mark(); draw();
  });
  main.querySelectorAll("[data-unsave]").forEach(b => b.onclick = async () => {
    if (!await ask(`Delete the saved "${b.dataset.unsave}"?`, { ok: "Delete", danger: true })) return;
    try { await api(`api/2d/${encodeURIComponent(name)}/unsave`, { label: b.dataset.unsave }); } catch (e) { tell(e.message); }
  });
  mark(); draw();
}
