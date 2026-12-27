// Calibration de la vitesse en 4 clics : dessin du rectangle au sol (partagé avec la page caméra)
// et page « Calibrer la vitesse » d'une analyse.
(() => {
  const BLUE = "#4f9dff";

  // SVG du quadrilatère : points numérotés, côtés 1→2 et 2→3 annotés en mètres.
  function calibSvg(points, W, H, widthM, lengthM) {
    if (!points.length) return "";
    const P = points.map(([x, y]) => [x * W, y * H]);
    let out = "";
    if (P.length >= 2) {
      const d = P.map((p, i) => (i ? "L" : "M") + p[0] + " " + p[1]).join(" ") + (P.length === 4 ? " Z" : "");
      out += `<path d="${d}" fill="${P.length === 4 ? "rgba(79,157,255,.18)" : "none"}" stroke="#000" stroke-opacity=".45" stroke-width="7" stroke-linejoin="round"/>`;
      out += `<path d="${d}" fill="none" stroke="${BLUE}" stroke-width="3.5" stroke-dasharray="14 8" stroke-linejoin="round"/>`;
    }
    const side = (a, b, txt) => {
      if (!P[a] || !P[b] || !txt) return;
      const mx = (P[a][0] + P[b][0]) / 2, my = (P[a][1] + P[b][1]) / 2;
      out += `<text x="${mx}" y="${my - 12}" text-anchor="middle" font-size="22" font-weight="600" fill="#fff"
               stroke="#000" stroke-width="4" paint-order="stroke" font-family="Barlow, sans-serif">${txt}</text>`;
    };
    side(0, 1, widthM ? `${widthM} m` : "");
    side(1, 2, lengthM ? `${lengthM} m` : "");
    P.forEach(([x, y], i) => {
      out += `<circle cx="${x}" cy="${y}" r="13" fill="${BLUE}" stroke="#fff" stroke-width="3"/>`;
      out += `<text x="${x}" y="${y + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#fff"
               font-family="Barlow, sans-serif">${i + 1}</text>`;
    });
    return out;
  }
  window.TVCalibration = { svg: calibSvg };

  // ------------------------------------------------------------------ page d'une analyse
  const app = document.getElementById("calib-app");
  if (!app) return;
  const $ = (id) => document.getElementById(id);
  const stage = $("calibStage"), img = $("calibImg"), svg = $("calibSvg");
  const widthIn = $("calibWidth"), lengthIn = $("calibLength"), status = $("calibStatus"), submit = $("calibSubmit");
  const VW = 1000;
  let aspect = 16 / 9;
  let pts = [];

  function render() {
    const H = VW / aspect;
    svg.setAttribute("viewBox", `0 0 ${VW} ${H}`);
    svg.innerHTML = calibSvg(pts, VW, H, widthIn.value, lengthIn.value);
    for (let i = 0; i < 4; i++) {
      $(`c_x${i + 1}`).value = pts[i] ? pts[i][0].toFixed(5) : "";
      $(`c_y${i + 1}`).value = pts[i] ? pts[i][1].toFixed(5) : "";
    }
    const n = pts.length;
    status.textContent = n < 4 ? `Point ${n + 1} sur 4 : cliquez le coin ${n + 1}.` : "Les 4 coins sont placés.";
    submit.disabled = n < 4 || !(parseFloat(widthIn.value) > 0) || !(parseFloat(lengthIn.value) > 0);
  }
  img.addEventListener("load", () => {
    aspect = img.naturalWidth / img.naturalHeight;
    stage.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`;
    render();
  });
  if (img.complete && img.naturalWidth) img.dispatchEvent(new Event("load"));
  svg.addEventListener("click", (e) => {
    if (pts.length >= 4) return;
    const r = svg.getBoundingClientRect();
    pts.push([Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
              Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]);
    render();
  });
  $("calibReset").addEventListener("click", () => { pts = []; render(); });
  $("calibUndo").addEventListener("click", () => { pts.pop(); render(); });
  [widthIn, lengthIn].forEach((el) => el.addEventListener("input", render));
  render();
})();
