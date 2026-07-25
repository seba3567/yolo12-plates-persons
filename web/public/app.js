/**
 * YOLO12 Plates — frontend JS
 * Drag & drop, preview con bboxes, lista de patentes.
 */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const dz = $("#dropzone");
const fileInput = $("#fileInput");
const pickBtn = $("#pickBtn");
const runBtn = $("#runBtn");
const autoConf = $("#autoConf");
const confSlider = $("#confSlider");
const confValue = $("#confValue");
const confLabel = $("#confLabel");
const patternSelect = $("#patternSelect");
const ocrSelect = $("#ocrSelect");
const preprocCheck = $("#preprocCheck");
const result = $("#result");
const canvas = $("#canvas");
const meta = $("#meta");
const platesList = $("#platesList");
const count = $("#count");
const log = $("#log");

let currentFile = null;
let currentBitmap = null;
let busy = false;

// ---------------- Drop / Pick ----------------

dz.addEventListener("click", (e) => {
  if (e.target.tagName === "BUTTON") return;
  fileInput.click();
});
pickBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});
dz.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) loadFile(f);
});

["dragenter", "dragover"].forEach((ev) =>
  dz.addEventListener(ev, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dz.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((ev) =>
  dz.addEventListener(ev, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dz.classList.remove("dragover");
  })
);
dz.addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f) loadFile(f);
});

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

autoConf.addEventListener("change", () => {
  const useAuto = autoConf.checked;
  confSlider.disabled = useAuto;
  confLabel.classList.toggle("disabled", useAuto);
});

runBtn.addEventListener("click", () => {
  if (currentFile && !busy) runDetect();
});

// ---------------- File handling ----------------

function loadFile(file) {
  if (!file.type.startsWith("image/")) {
    logMsg(`Tipo no soportado: ${file.type}`, "err");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    logMsg(`Imagen demasiado grande (${(file.size / 1024 / 1024).toFixed(1)} MB)`, "err");
    return;
  }
  currentFile = file;
  logMsg(`Cargado: ${file.name} (${(file.size / 1024).toFixed(0)} KB, ${file.type})`, "info");
  // preview antes de detectar
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    currentBitmap = img;
    drawImageOnly(img);
    result.hidden = false;
    runBtn.disabled = false;
    platesList.innerHTML = "";
    count.textContent = "0";
    meta.innerHTML = "";
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

// ---------------- Canvas drawing ----------------

function fitCanvas(img) {
  const maxW = canvas.parentElement.clientWidth - 24;
  const maxH = window.innerHeight * 0.7;
  const ratio = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
  canvas.width = Math.round(img.naturalWidth * ratio);
  canvas.height = Math.round(img.naturalHeight * ratio);
  return ratio;
}

function drawImageOnly(img) {
  const ratio = fitCanvas(img);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  return ratio;
}

function drawPlates(img, plates) {
  const ratio = drawImageOnly(img);
  const ctx = canvas.getContext("2d");
  ctx.lineWidth = Math.max(2, Math.round(canvas.width / 400));

  plates.forEach((p, i) => {
    const [x1, y1, x2, y2] = p.bbox;
    const rx1 = x1 * ratio;
    const ry1 = y1 * ratio;
    const rw = (x2 - x1) * ratio;
    const rh = (y2 - y1) * ratio;

    // bbox
    ctx.strokeStyle = "#4ade80";
    ctx.fillStyle = "rgba(74, 222, 128, 0.10)";
    ctx.fillRect(rx1, ry1, rw, rh);
    ctx.strokeRect(rx1, ry1, rw, rh);

    // label
    const text = p.text || `?#${i + 1}`;
    const sub = `${(p.confidence * 100).toFixed(0)}%`;
    ctx.font = `bold ${Math.max(14, Math.round(canvas.width / 40))}px ui-monospace, monospace`;
    const tm = ctx.measureText(text);
    const sm = ctx.measureText(sub);
    const padX = 6;
    const lblW = Math.max(tm.width, sm.width) + padX * 2;
    const lblH = 36;
    const lblY = Math.max(0, ry1 - lblH - 4);

    // bg
    ctx.fillStyle = "#4ade80";
    ctx.fillRect(rx1, lblY, lblW, lblH);
    // text
    ctx.fillStyle = "#0b1a10";
    ctx.textBaseline = "top";
    ctx.fillText(text, rx1 + padX, lblY + 4);
    ctx.font = `11px ui-monospace, monospace`;
    ctx.fillText(sub, rx1 + padX, lblY + 20);
  });
}

// ---------------- API call ----------------

async function runDetect() {
  if (!currentFile) return;
  busy = true;
  runBtn.disabled = true;
  runBtn.classList.add("running");
  runBtn.textContent = "Detectando…";
  log.hidden = false;
  logMsg("Subiendo y procesando…", "info");

  const t0 = performance.now();
  try {
    const fd = new FormData();
    fd.append("image", currentFile);

    const params = new URLSearchParams({
      pattern: patternSelect.value,
      ocr: ocrSelect.value,
    });
    if (preprocCheck.checked) {
      params.set("preprocess", "1");
    } else {
      params.set("preprocess", "0");
    }
    if (autoConf.checked) {
      params.set("auto", "1");
    } else {
      params.set("conf", confSlider.value);
    }
    const r = await fetch(`/api/detect?${params}`, { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);

    const dt = (performance.now() - t0).toFixed(0);
    logMsg(`Respuesta en ${dt} ms · ${data.plates_count} detecciones · ${data.provider}`, "ok");

    showMeta(data);
    showPlates(data.plates);

    if (currentBitmap) drawPlates(currentBitmap, data.plates);
  } catch (e) {
    logMsg(`Error: ${e.message}`, "err");
  } finally {
    busy = false;
    runBtn.disabled = false;
    runBtn.classList.remove("running");
    runBtn.textContent = "Detectar";
  }
}

function showMeta(d) {
  const confLabel = d.auto_conf
    ? `${d.conf_threshold} <span class="tag">auto</span>`
    : `${d.conf_threshold}`;
  const ocrLabel = d.ocr_engine === "none"
    ? "off"
    : `${d.ocr_engine}${d.preprocess ? " +preproc" : ""}${!d.tesseract_available && d.ocr_engine !== "easyocr" && d.ocr_engine !== "none" ? " (tess N/A)" : ""}`;
  const fields = [
    ["Imagen", `${d.image.width}×${d.image.height}`],
    ["Patentes", `${d.plates_count}`],
    ["Proveedor", d.provider],
    ["Inferencia (Python)", `${d.elapsed_ms} ms · ${d.fps} FPS`],
    ["Total server", `${d.server_total_ms} ms`],
    ["Confianza", confLabel],
    ["OCR", ocrLabel],
  ];
  meta.innerHTML = fields
    .map(([k, v]) => `<span>${k}</span><b>${v ?? "—"}</b>`)
    .join("");
}

function showPlates(plates) {
  count.textContent = plates.length;
  if (plates.length === 0) {
    platesList.innerHTML = `<li style="color:var(--muted)">Sin patentes detectadas con confianza ≥ ${confSlider.value}. Probá bajar el slider.</li>`;
    return;
  }
  platesList.innerHTML = plates
    .map((p, i) => {
      const txt = p.text
        ? `<span class="ptxt">${escapeHtml(p.text)}</span>`
        : `<span class="ptxt empty">(OCR no reconoció texto)</span>`;
      const tag = p.pattern_matched
        ? `<span class="ptag">${p.pattern_matched}</span>`
        : (p.raw_text ? `<span class="ptag">no match</span>` : "");
      const conf = `<span>${(p.confidence * 100).toFixed(0)}% bbox</span>`;
      const ocr = p.ocr_conf
        ? `<span>${(p.ocr_conf * 100).toFixed(0)}% ocr</span>`
        : "";
      const raw = p.raw_text && p.raw_text !== p.text
        ? `<span>raw: <code>${escapeHtml(p.raw_text)}</code></span>`
        : "";
      return `<li>
        <div>${txt}${tag}</div>
        <div class="prow">${conf}${ocr}${raw}</div>
      </li>`;
    })
    .join("");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function logMsg(msg, kind = "") {
  const span = document.createElement("div");
  span.className = kind;
  span.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
  log.appendChild(span);
  log.scrollTop = log.scrollHeight;
}

// health check al cargar
fetch("/api/health")
  .then((r) => r.json())
  .then((d) => {
    if (d.ok) {
      log.hidden = false;
      logMsg(`Server OK · Bun v${d.bun} · modelo ${d.model_exists ? "OK" : "FALTA"}`, "ok");
    }
  })
  .catch(() => {
    log.hidden = false;
    logMsg("No se pudo conectar al server", "err");
  });
