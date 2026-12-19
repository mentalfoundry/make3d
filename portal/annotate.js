"use strict";
// Annotate: a picture in, a prompt out (the vision chat model), ready to use in another tab.

const ANN_TARGETS = [
  ["2d", "2D picture", "Redraw it: subject, composition, lighting, colours, medium"],
  ["3d", "3D asset", "One object or character on its own: shape, materials, colours"],
  ["character", "Character", "Appearance only, for storyboard casts and <references>"],
  ["video", "Video shot", "The scene, plus the motion and sound to animate it"],
  ["style", "Style only", "Medium, palette, line work, mood: for a Style field"],
];
const ANN_DETAIL = [["short", "Short"], ["normal", "Normal"], ["detailed", "Detailed"]];
// Text to 2D shapes, to test a description at the original's proportions
const ANN_SHAPES = [["square", 1], ["portrait", 832 / 1216], ["landscape", 1216 / 832], ["wide", 1344 / 768], ["tall", 768 / 1344]];

// "Use in": text carried into another page's form (applied by route() after that page draws)
let pendingPrefill = null;
function sendTo(page, fields) { pendingPrefill = { page, fields }; location.hash = "#" + page; }
function applyPrefill(page) {
  const p = pendingPrefill;
  if (!p || p.page !== page) return;
  pendingPrefill = null;
  const put = (el, v) => { if (el.type === "checkbox") el.checked = !!v; else el.value = v; el.dispatchEvent(new Event("input", { bubbles: true })); el.dispatchEvent(new Event("change", { bubbles: true })); };
  const has = (sel, v) => [...sel.options].some(o => o.value === v && !o.disabled);
  for (const [k, v] of Object.entries(p.fields)) {
    const el = main.querySelector(`[name="${k}"]`);
    const style = main.querySelector("select[data-style]");
    if (k === "style" && style) {   // the style menu: a listed look, or Custom… with the text
      if (has(style, v)) put(style, v);
      else { put(style, "custom"); put(style.parentElement.querySelector("input[type=text]"), v); }
    } else if (k === "lora" && !el) {   // style LoRAs are in the style menu, the rest under Advanced
      if (style && has(style, "lora:" + v)) put(style, "lora:" + v);
      else { const c = main.querySelector("[name=char_lora]"); if (c) put(c, v); }
    } else if (el) put(el, v);
  }
  const first = main.querySelector(`[name="${Object.keys(p.fields)[0]}"]`);
  if (first) { first.scrollIntoView({ block: "center" }); first.classList.add("prefilled"); setTimeout(() => first.classList.remove("prefilled"), 1600); }
}

// One paste listener for the page's lifetime; it feeds whichever Annotate page is showing
let annPaste = null;
document.addEventListener("paste", e => {
  if (!annPaste || !location.hash.startsWith("#annotate")) return;
  const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith("image/"));
  if (item) { e.preventDefault(); annPaste(item.getAsFile()); }
});

const annStore = {
  get() { try { return JSON.parse(localStorage.getItem("annotate-opts") || "{}"); } catch { return {}; } },
  set(v) { try { localStorage.setItem("annotate-opts", JSON.stringify(v)); } catch { } },
};

pages.annotate = async function (from) {
  const opts = { target: "2d", detail: "normal", ...annStore.get() };
  let src = from || null;    // out/-relative path of the image (library, or an upload the server kept)
  let upload = null;         // a new image not sent yet: { filename, data }
  let lastTarget = null;
  main.innerHTML = `<div class="stack">
    <div><h2>Images</h2><p class="muted">Turn a picture into a prompt: the vision model describes it for what you want to make with it. A few seconds, and it runs straight away even while other jobs work.</p></div>
    ${sectionSwitch("image", "#annotate")}
    <div class="card stack">
      <div class="ann-drop" id="ann-drop" tabindex="0"><div class="muted" id="ann-empty">Drop an image here, paste one (Ctrl+V), or choose one below</div><img id="ann-img" alt="" hidden></div>
      <div class="row">
        <label class="button-like">Choose image<input type="file" id="ann-file" accept="image/png,image/jpeg,image/webp" hidden></label>
        <button type="button" id="ann-lib">From library</button>
        <span class="muted small" id="ann-src"></span>
      </div>
      <div id="ann-picker" class="stack" hidden></div>
      <div><b class="small">Describe it for</b>
        <div class="ann-targets" role="radiogroup">${ANN_TARGETS.map(([v, t, d]) =>
          `<label class="ann-target"><input type="radio" name="ann-target" value="${v}"${v === opts.target ? " checked" : ""}><span><b>${esc(t)}</b><span class="muted small">${esc(d)}</span></span></label>`).join("")}</div></div>
      <div class="row"><b class="small">Detail</b><span class="switch" role="radiogroup">${ANN_DETAIL.map(([v, t]) =>
        `<a href="#" role="radio" data-detail="${v}" class="${v === opts.detail ? "active" : ""}" aria-checked="${v === opts.detail}">${t}</a>`).join("")}</span></div>
      <label>Focus<span class="help">Optional: what to concentrate on, e.g. "only the woman on the left" or "ignore the background"</span><input type="text" id="ann-focus" maxlength="300"></label>
      <div class="row"><button class="primary" id="ann-go" disabled>Annotate</button><span class="small" id="ann-msg"></span></div>
    </div>
    <div class="card stack" id="ann-result" hidden>
      <h3 style="margin:0">Description</h3>
      <textarea id="ann-text" rows="7" aria-label="description"></textarea>
      <div class="row"><button type="button" id="ann-copy">Copy</button><span class="muted small">Use in</span><span class="row" id="ann-use" style="gap:6px"></span>
        <button type="button" id="ann-test" title="Draw the description in Images and compare it with the original">Test it</button></div>
      <div id="ann-test-out"></div>
    </div></div>`;

  const img = $("#ann-img"), drop = $("#ann-drop");
  const showImage = (url, label) => {
    img.src = url; img.hidden = false; $("#ann-empty").hidden = true;
    $("#ann-src").textContent = label || "";
    $("#ann-go").disabled = false;
  };
  const takeFile = async f => {
    if (!f || !/^image\/(png|jpeg|webp)$/.test(f.type)) { $("#ann-msg").innerHTML = `<span class="bad-text">Use a png, jpg or webp image</span>`; return; }
    upload = await readFile(f);
    if (!upload.filename || !/\.(png|jpe?g|webp)$/i.test(upload.filename)) upload.filename = "pasted." + f.type.split("/")[1].replace("jpeg", "jpg");
    src = null;
    showImage(upload.data, f.name && f.name !== "image.png" ? f.name : "pasted image");
    $("#ann-msg").textContent = "";
  };
  if (src) showImage(outUrl(src), src);

  $("#ann-file").onchange = e => takeFile(e.target.files[0]);
  drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); takeFile(e.dataTransfer.files[0]); });
  annPaste = takeFile;

  // Library picker: items first, then the pictures in the one you open
  $("#ann-lib").onclick = async () => {
    const pk = $("#ann-picker");
    if (!pk.hidden) { pk.hidden = true; return; }
    const lib = (await api("api/library")).filter(x => x.files.some(f => /\.(png|jpe?g|webp)$/i.test(f)));
    pk.hidden = false;
    pk.innerHTML = `<div class="ann-pick">${lib.map((x, i) => `<button type="button" class="ann-item" data-i="${i}" title="${esc(x.name)}">
      ${x.thumb ? `<img loading="lazy" src="${outUrl(x.thumb)}" alt="">` : `<span class="thumb-ph">${ICON[x.kind] || ""}</span>`}<span class="small">${esc(x.name)}</span></button>`).join("")}</div>`;
    pk.querySelectorAll(".ann-item").forEach(b => b.onclick = () => {
      const x = lib[+b.dataset.i];
      const files = x.files.filter(f => /\.(png|jpe?g|webp)$/i.test(f)).slice(0, 80);
      pk.innerHTML = `<div class="row small"><button type="button" class="small ghost" id="ann-back">← All items</button><b>${esc(x.name)}</b></div>
        <div class="ann-pick">${files.map(f => `<button type="button" class="ann-file" data-f="${esc(f)}" title="${esc(f)}"><img loading="lazy" src="${outUrl(`${x.path}/${f}`)}" alt=""><span class="small">${esc(f)}</span></button>`).join("")}</div>`;
      $("#ann-back").onclick = () => { pk.hidden = true; $("#ann-lib").click(); };
      pk.querySelectorAll(".ann-file").forEach(fb => fb.onclick = () => {
        src = `${x.path}/${fb.dataset.f}`; upload = null;
        showImage(outUrl(src), src); pk.hidden = true;
      });
    });
  };

  main.querySelectorAll("[name=ann-target]").forEach(r => r.onchange = () => { opts.target = r.value; annStore.set(opts); });
  main.querySelectorAll("[data-detail]").forEach(a => a.onclick = e => {
    e.preventDefault(); opts.detail = a.dataset.detail; annStore.set(opts);
    main.querySelectorAll("[data-detail]").forEach(b => { b.classList.toggle("active", b === a); b.setAttribute("aria-checked", String(b === a)); });
  });

  const useButtons = target => {
    const text = () => $("#ann-text").value.trim();
    const uses = target === "style"
      ? [["Images", () => sendTo("image", { style: text() })], ["Storyboard", () => sendTo("story", { style: text() })]]
      : [["Images", () => sendTo("image", { prompt: text() })], ["3D model", () => sendTo("3d", { description: text() })],
         ["Video", () => sendTo("video", { prompt: text() })], ["Storyboard", () => sendTo("story", { idea: text() })]];
    $("#ann-use").innerHTML = uses.map(([t], i) => `<button type="button" class="small" data-use="${i}">${t}</button>`).join("");
    $("#ann-use").querySelectorAll("[data-use]").forEach(b => b.onclick = uses[+b.dataset.use][1]);
    $("#ann-test").hidden = target === "style";
  };

  $("#ann-go").onclick = async () => {
    const go = $("#ann-go");
    go.disabled = true;
    $("#ann-msg").innerHTML = `<span class="muted">Looking at the picture…</span>`;
    try {
      const body = { target: opts.target, detail: opts.detail, focus: $("#ann-focus").value.trim() };
      if (upload) body.image = upload; else body.from = src;
      const r = await api("api/annotate", body);
      src = r.src; upload = null;   // kept on the server: asking again doesn't re-upload
      lastTarget = opts.target;
      $("#ann-text").value = r.text;
      $("#ann-result").hidden = false;
      $("#ann-test-out").innerHTML = "";
      useButtons(lastTarget);
      const tName = ANN_TARGETS.find(t => t[0] === lastTarget)[1];
      $("#ann-msg").innerHTML = `<span class="muted">${esc(tName)} · ${r.seconds} s · ${esc(r.model)}</span>`;
      $("#ann-result").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      if (err.message !== "log in") $("#ann-msg").innerHTML = `<span class="bad-text">${esc(err.message)}</span>`;
    } finally { go.disabled = false; }
  };

  $("#ann-copy").onclick = async () => {
    const ta = $("#ann-text");
    try { await navigator.clipboard.writeText(ta.value); }
    catch { ta.select(); document.execCommand("copy"); }
    $("#ann-copy").textContent = "Copied"; setTimeout(() => $("#ann-copy") && ($("#ann-copy").textContent = "Copy"), 1500);
  };

  // Test it: draw the description with Text to 2D at the original's shape, side by side
  $("#ann-test").onclick = async () => {
    const out = $("#ann-test-out");
    let prompt = $("#ann-text").value.trim();
    if (!prompt) return;
    if (lastTarget === "video") prompt = prompt.replace(/\s*Sound:.*$/s, "");
    if (lastTarget === "3d") prompt = "A 3D game asset on a plain light grey background, full view: " + prompt;
    if (lastTarget === "character") prompt = "Full-body character reference, standing, plain light background: " + prompt;
    const ratio = img.naturalWidth && img.naturalHeight ? img.naturalWidth / img.naturalHeight : 1;
    const shape = ANN_SHAPES.reduce((a, b) => Math.abs(Math.log(b[1] / ratio)) < Math.abs(Math.log(a[1] / ratio)) ? b : a)[0];
    const orig = img.src;
    out.innerHTML = `<p class="muted small">Starting…</p>`;
    let job;
    try { job = await api("api/run/makeimage", { prompt: prompt.slice(0, 3900), count: "1", shape, name: "annotate-test" }); }
    catch (err) { out.innerHTML = `<p class="error">${esc(err.message)}</p>`; return; }
    const draw = (status, redraw) => {
      out.innerHTML = `<div class="ann-compare">
        <figure><img src="${orig}" alt="original"><figcaption class="small muted">Original</figcaption></figure>
        <figure>${redraw ? `<a href="${redraw}" target="_blank"><img src="${redraw}" alt="redraw"></a>`
          : `<div class="ann-wait"><div class="spinner" aria-hidden="true"></div><span>${esc(status)}</span></div>`}
          <figcaption class="small muted">From the description · <a href="#jobs/${esc(job.id)}">job</a></figcaption></figure></div>`;
    };
    draw("Queued: waits for any running job");
    const finish = async () => {
      const files = await api(outUrl(job.outdir) + "/").catch(() => []);
      const png = files.filter(f => /\.png$/i.test(f.name)).sort((a, b) => b.mtime - a.mtime)[0];
      draw("", png ? `${outUrl(`${job.outdir}/${png.name}`)}?v=${Math.round(png.mtime)}` : null);
      if (!png) out.querySelector(".ann-wait span").textContent = "Finished, but no picture came out: see the job";
    };
    listen(ev => {
      if (ev.type !== "job" || ev.id !== job.id) return;
      if (ev.status === "running") draw("Drawing… about 30 seconds");
      else if (ev.status === "done") finish();
      else if (["failed", "cancelled", "interrupted"].includes(ev.status)) draw(`The drawing ${ev.status}: see the job`);
    });
  };
};
