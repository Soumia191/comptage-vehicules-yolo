// Caméra en direct : aperçu, tracé de la ligne de comptage, démarrage, compteurs en temps réel.
(() => {
  const app = document.getElementById("camera-app");
  if (!app) return;
  const urls = JSON.parse(app.dataset.urls);
  const csrf = app.dataset.csrf;
  const sceneLines = JSON.parse(app.dataset.sceneLines || "{}");
  const demoScenes = JSON.parse(app.dataset.demoScenes || "{}");
  const $ = (id) => document.getElementById(id);
  const stage = $("stage"), img = $("stageImg"), svg = $("stageSvg"), empty = $("stageEmpty");
  const hint = $("stageHint"), badge = $("liveBadge"), badgeText = $("liveBadgeText");
  const errBox = $("camError"), busyBox = $("camBusy");
  const btnPreview = $("btnPreview"), btnFlip = $("btnFlip"), btnStart = $("btnStart"), btnStop = $("btnStop");
  const sceneChoice = $("sceneChoice"), fields = $("setupFields");
  const YELLOW = "#f2b20d";

  let line = { x1: 0.08, y1: 0.62, x2: 0.92, y2: 0.62 };
  let calib = [];              // calibration de la vitesse : 4 coins d'un rectangle au sol
  const calibOn = () => $("calibOn").checked;
  let pending = null;          // premier clic du tracé
  let aspect = 16 / 9;
  let running = false;
  let previewShown = false;
  let pollTimer = null;
  let objectUrl = null;

  // ------------------------------------------------------------------ utilitaires
  const setHidden = (el, hide) => el.toggleAttribute("hidden", !!hide);   // vaut aussi pour le SVG
  const showError = (msg) => { errBox.textContent = msg; errBox.classList.toggle("d-none", !msg); };
  const kind = () => (document.querySelector('input[name="kind"]:checked') || {}).value;
  const sourceValue = () => {
    const k = kind();
    if (k === "webcam") return "webcam:" + $("webcamIndex").value;
    if (k === "demo") return "demo:" + $("demoName").value;
    return "url:" + $("cameraUrl").value.trim();
  };
  const fmtDuration = (s) => {
    s = Math.max(0, Math.round(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return (h ? h + " h " : "") + String(m).padStart(h ? 2 : 1, "0") + " min " + String(r).padStart(2, "0") + " s";
  };
  const setAspect = (w, h) => {
    if (!w || !h) return;
    aspect = w / h;
    stage.style.aspectRatio = `${w} / ${h}`;
  };

  // ------------------------------------------------------------------ ligne de comptage (SVG)
  const W = 1000;
  function render() {
    const H = W / aspect;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const choice = sceneChoice.value;
    let out = "";
    const lines = choice === "ligne" ? [{ id: "", p1: [line.x1, line.y1], p2: [line.x2, line.y2] }]
                                     : (sceneLines[choice] || []);
    lines.forEach((l) => {
      const ax = l.p1[0] * W, ay = l.p1[1] * H, bx = l.p2[0] * W, by = l.p2[1] * H;
      const dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len, ny = dx / len;               // côté « sens 1 » (même convention que le pipeline)
      const mx = (ax + bx) / 2, my = (ay + by) / 2, a = 46;
      out += `<line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}" stroke="#000" stroke-opacity=".45" stroke-width="7"/>`;
      out += `<line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}" stroke="${YELLOW}" stroke-width="4"
               ${choice === "ligne" ? "" : 'stroke-dasharray="18 10"'}/>`;
      const tip = [mx + nx * a, my + ny * a];
      out += `<line x1="${mx}" y1="${my}" x2="${tip[0]}" y2="${tip[1]}" stroke="${YELLOW}" stroke-width="4"/>`;
      const s = 13, px = -ny, py = nx;                   // pointe de flèche
      out += `<polygon fill="${YELLOW}" points="${tip[0] + nx * s},${tip[1] + ny * s} ${tip[0] + px * s * .8},${tip[1] + py * s * .8} ${tip[0] - px * s * .8},${tip[1] - py * s * .8}"/>`;
      const lab = choice === "ligne" ? "sens 1" : l.id;
      out += `<text x="${tip[0] + nx * 26}" y="${tip[1] + ny * 26 + 6}" text-anchor="middle" font-size="22" font-weight="600"
               fill="#fff" stroke="#000" stroke-width="4" paint-order="stroke" font-family="Barlow, sans-serif">${lab}</text>`;
      if (choice === "ligne") {
        [[ax, ay], [bx, by]].forEach(([x, y]) => {
          out += `<circle cx="${x}" cy="${y}" r="9" fill="#fff" stroke="${YELLOW}" stroke-width="4"/>`;
        });
      }
    });
    if (pending) {
      out += `<circle cx="${pending[0] * W}" cy="${pending[1] * H}" r="9" fill="${YELLOW}" stroke="#000" stroke-width="2"/>`;
    }
    if (calibOn() && window.TVCalibration) {
      out += window.TVCalibration.svg(calib, W, H, $("calibWidth").value, $("calibLength").value);
    }
    svg.innerHTML = out;
  }

  function updateDrawingUi() {
    const calibrating = calibOn() && calib.length < 4 && previewShown && !running;
    const drawing = (sceneChoice.value === "ligne" || calibrating) && previewShown && !running;
    stage.classList.toggle("drawing", drawing);
    hint.hidden = !drawing;
    hint.textContent = calibrating ? `Calibration : cliquez le coin ${calib.length + 1} sur 4`
                                   : "Cliquez deux points pour tracer la ligne";
    $("calibFields").hidden = !calibOn();
    btnFlip.hidden = !(sceneChoice.value === "ligne" && previewShown && !running);
    $("sceneHelp").textContent = sceneChoice.value === "ligne"
      ? "Deux clics sur l'image. La flèche indique le sens 1."
      : sceneChoice.value === "sans_ligne"
        ? "Rien à tracer : chaque véhicule en mouvement est compté une fois, sur toute l'image."
        : "Les lignes de la scène sont utilisées telles quelles (vitesse si la scène est calibrée).";
    render();
  }

  svg.addEventListener("click", (e) => {
    if (running) return;
    const r = svg.getBoundingClientRect();
    const p = [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
               Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
    if (calibOn() && calib.length < 4) { calib.push(p); updateDrawingUi(); return; }
    if (sceneChoice.value !== "ligne") return;
    if (!pending) { pending = p; render(); return; }
    if (Math.hypot(p[0] - pending[0], p[1] - pending[1]) < 0.03) return;
    line = { x1: pending[0], y1: pending[1], x2: p[0], y2: p[1] };
    pending = null;
    render();
  });
  btnFlip.addEventListener("click", () => {
    line = { x1: line.x2, y1: line.y2, x2: line.x1, y2: line.y1 };
    render();
  });
  sceneChoice.addEventListener("change", () => { pending = null; updateDrawingUi(); });
  $("calibOn").addEventListener("change", updateDrawingUi);
  $("calibReset").addEventListener("click", () => { calib = []; updateDrawingUi(); });
  ["calibWidth", "calibLength"].forEach((id) => $(id).addEventListener("input", render));
  $("demoName").addEventListener("change", () => {
    const sc = demoScenes[$("demoName").value];
    sceneChoice.value = sc ? String(sc) : "ligne";
    updateDrawingUi();
  });
  document.querySelectorAll('input[name="kind"]').forEach((r) => r.addEventListener("change", () => {
    if (kind() === "demo") {
      const sc = demoScenes[$("demoName").value];
      if (sc) sceneChoice.value = String(sc);
    } else if (sceneChoice.value !== "ligne" && sceneChoice.value !== "sans_ligne") {
      sceneChoice.value = "ligne";
    }
    previewShown = false;
    img.hidden = true; setHidden(svg, true); empty.hidden = false;
    updateDrawingUi();
  }));

  // ------------------------------------------------------------------ aperçu
  async function showPreview() {
    showError("");
    btnPreview.disabled = true;
    const old = btnPreview.innerHTML;
    btnPreview.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span>Ouverture de la source…';
    try {
      const resp = await fetch(urls.preview + "?source=" + encodeURIComponent(sourceValue()), { cache: "no-store" });
      if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.error || "La source ne répond pas.");
      }
      const blob = await resp.blob();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = URL.createObjectURL(blob);
      await new Promise((ok, ko) => { img.onload = ok; img.onerror = ko; img.src = objectUrl; });
      setAspect(img.naturalWidth, img.naturalHeight);
      img.hidden = false; setHidden(svg, false); empty.hidden = true;
      previewShown = true;
      updateDrawingUi();
    } catch (e) {
      showError(e.message || String(e));
    } finally {
      btnPreview.disabled = false;
      btnPreview.innerHTML = old;
    }
  }
  btnPreview.addEventListener("click", showPreview);

  // ------------------------------------------------------------------ démarrage / arrêt
  async function start() {
    showError("");
    const fd = new FormData();
    fd.append("csrf_token", csrf);
    fd.append("source", sourceValue());
    fd.append("scene", sceneChoice.value);
    fd.append("x1", line.x1); fd.append("y1", line.y1); fd.append("x2", line.x2); fd.append("y2", line.y2);
    if ($("topView").checked) fd.append("vue_dessus", "1");
    if (calibOn()) {
      if (calib.length < 4) { showError("Calibration : cliquez les 4 coins du rectangle sur l'image (ou désactivez la calibration)."); return; }
      calib.forEach(([x, y], i) => { fd.append(`c_x${i + 1}`, x); fd.append(`c_y${i + 1}`, y); });
      fd.append("c_largeur", $("calibWidth").value); fd.append("c_longueur", $("calibLength").value);
    }
    if ($("countPersons").checked) fd.append("personnes", "1");
    fd.append("modele", $("modelChoice").value);
    btnStart.disabled = true;
    btnStart.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span>Démarrage…';
    try {
      const resp = await fetch(urls.start, { method: "POST", body: fd });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) throw new Error(data.error || "Impossible de démarrer.");
      enterLive(true);
    } catch (e) {
      showError(e.message || String(e));
      btnStart.disabled = false;
      btnStart.innerHTML = '<i class="bi bi-play-fill me-1"></i>Démarrer le comptage';
    }
  }
  async function stop() {
    btnStop.disabled = true;
    btnStop.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span>Arrêt et enregistrement…';
    try {
      const resp = await fetch(urls.stop, { method: "POST", headers: { "X-CSRF-Token": csrf } });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || "Impossible d'arrêter.");
    } catch (e) {
      showError(e.message || String(e));
      btnStop.disabled = false;
      btnStop.innerHTML = '<i class="bi bi-stop-fill me-1"></i>Arrêter';
      return;
    }
    poll();
  }
  btnStart.addEventListener("click", start);
  btnStop.addEventListener("click", stop);

  function enterLive(mine) {
    running = true;
    fields.disabled = true;
    btnPreview.hidden = true;
    btnFlip.hidden = true;
    btnStart.hidden = true;
    btnStop.hidden = !mine;
    badge.hidden = false; badge.classList.add("on");
    badgeText.textContent = "Démarrage…";
    setHidden(svg, true); hint.hidden = true;
    stage.classList.remove("drawing");
    empty.hidden = true;
    img.hidden = false;
    img.onload = null; img.onerror = null;
    img.src = urls.stream + "?t=" + Date.now();
    poll();
  }

  // ------------------------------------------------------------------ compteurs
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let lastTotal = -1;
  function updatePanel(st) {
    $("vmsTotal").textContent = st.total || 0;
    $("vmsFps").textContent = st.running && st.fps ? st.fps.toFixed(1) : "–";
    $("vmsFrames").textContent = st.frames ? st.frames.toLocaleString("fr-FR") : "–";
    $("vmsElapsed").textContent = st.running ? fmtDuration(st.elapsed_s || 0) : "arrêtée";
    $("vmsSub").textContent = st.running
      ? `${st.source}${st.source_kind === "demo" ? " rejouée comme une caméra" : ""}, démarrée par ${st.user_name}`
      : "Démarrez une caméra pour voir les compteurs.";
    const lines = new Set((st.by_line || []).map((r) => r.line));
    let rows = "";
    (st.by_line || []).forEach((r) => {
      const label = lines.size > 1 ? `${r.direction} (${r.line})` : r.direction;
      rows += `<div class="vms-row"><span>${esc(label)}</span><span class="num">${r.count}</span></div>`;
    });
    Object.entries(st.by_class || {}).forEach(([k, v]) => {
      rows += `<div class="vms-row"><span>${esc(k.charAt(0).toUpperCase() + k.slice(1))}</span><span class="num">${v}</span></div>`;
    });
    $("vmsRows").innerHTML = rows;
    if ((st.recent || []).length && st.total !== lastTotal) {
      const feed = $("feed");
      feed.innerHTML = st.recent.map((ev, i) => {
        const when = ev.heure ? new Date(ev.heure * 1000).toLocaleTimeString("fr-FR")
                              : fmtDuration(ev.t).replace(" min ", ":").replace(" s", "").replace(/^0:/, "0:");
        const approx = st.speed_mode === "approximative" ? "≈ " : "";
        const sp = ev.vitesse ? `, ${approx}${ev.vitesse} km/h` : "";
        return `<li class="${i === 0 && lastTotal >= 0 ? "new" : ""}"><span class="t">${esc(when)}</span>` +
               `<span>${esc(ev.classe)}${esc(sp)}</span><span class="dir">${esc(ev.sens)}</span></li>`;
      }).join("");
    }
    lastTotal = st.total;
  }

  async function poll() {
    clearTimeout(pollTimer);
    let st;
    try {
      st = await (await fetch(urls.state, { cache: "no-store" })).json();
    } catch (e) {
      pollTimer = setTimeout(poll, 3000);
      return;
    }
    updatePanel(st);
    if (st.width && st.height) setAspect(st.width, st.height);
    if (st.running) {
      badgeText.textContent = st.phase === "en direct" ? "En direct" : (st.phase === "ouverture" ? "Ouverture de la source…" : "Chargement du modèle…");
      if (!running) enterLive(st.can_stop);
      if (!st.can_stop) {
        busyBox.textContent = `La caméra est utilisée par ${st.user_name}. Vous voyez le direct ; seul cet utilisateur ou un administrateur peut l'arrêter.`;
        busyBox.classList.remove("d-none");
      }
      pollTimer = setTimeout(poll, 1000);
      return;
    }
    if (running) {                                         // vient de s'arrêter
      running = false;
      badge.classList.remove("on");
      badgeText.textContent = st.error ? "Erreur" : "Session enregistrée";
      if (st.error) showError(st.error);
      setTimeout(() => window.location.reload(), st.error ? 4000 : 1200);
    }
  }

  // ------------------------------------------------------------------ état initial
  render();
  if (app.dataset.running === "1") poll();
})();
