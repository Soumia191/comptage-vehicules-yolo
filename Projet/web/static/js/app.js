/* TrafficVision AI — comportements de l'interface */
(function () {
  "use strict";

  const PALETTE = ["#1257ad", "#d98c00", "#7a8494", "#c8342a", "#17804f", "#6e57a8", "#18212d"];

  // Confirmation avant les actions destructives (formulaires data-confirm)
  document.querySelectorAll("form[data-confirm]").forEach((form) => {
    form.addEventListener("submit", (e) => {
      if (!window.confirm(form.dataset.confirm)) e.preventDefault();
    });
  });

  // Menu latéral sur petit écran
  const toggle = document.querySelector("[data-sidebar-toggle]");
  if (toggle) toggle.addEventListener("click", () => document.querySelector(".tv-sidebar").classList.toggle("open"));

  // Nouvelle analyse : vidéo importée ou de démonstration
  const sourceInputs = document.querySelectorAll("input[name=source]");
  function updateSource() {
    const value = document.querySelector("input[name=source]:checked")?.value;
    document.querySelectorAll("[data-source]").forEach((el) => {
      el.classList.toggle("d-none", el.dataset.source !== value);
      el.querySelectorAll("input,select").forEach((i) => (i.disabled = el.dataset.source !== value));
    });
  }
  sourceInputs.forEach((i) => i.addEventListener("change", updateSource));
  if (sourceInputs.length) updateSource();

  const methodSelect = document.querySelector("select[name=methode]");
  if (methodSelect) {
    const modelSelect = document.querySelector("select[name=modele]");
    const sync = () => { if (modelSelect) modelSelect.disabled = methodSelect.value !== "yolo"; };
    methodSelect.addEventListener("change", sync);
    sync();
  }
  const sceneSelect = document.querySelector("select[name=scene]");
  if (sceneSelect) {
    const force = document.querySelector("[data-force-scene]");
    const sync = () => force && force.classList.toggle("d-none", sceneSelect.value === "auto"
      || sceneSelect.selectedOptions[0]?.hasAttribute("data-generic"));
    sceneSelect.addEventListener("change", sync);
    sync();
  }

  // Bouton d'envoi : état « en cours » pendant l'import de la vidéo
  document.querySelectorAll("form[data-busy]").forEach((form) => {
    form.addEventListener("submit", () => {
      const btn = form.querySelector("button[type=submit]");
      if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>' + form.dataset.busy; }
    });
  });

  // Suivi en direct d'une analyse (barre de progression, rechargement à la fin)
  document.querySelectorAll("[data-poll-url]").forEach((box) => {
    const bar = box.querySelector(".progress-bar");
    const label = box.querySelector("[data-progress-label]");
    const tick = () => {
      fetch(box.dataset.pollUrl, { headers: { Accept: "application/json" } })
        .then((r) => r.json())
        .then((d) => {
          if (bar) { bar.style.width = d.progress + "%"; bar.setAttribute("aria-valuenow", d.progress); }
          if (label) label.textContent = d.label + (d.finished ? "" : " — " + d.progress + " %");
          if (d.finished) window.location.reload();
          else setTimeout(tick, 2000);
        })
        .catch(() => setTimeout(tick, 5000));
    };
    setTimeout(tick, 1500);
  });

  // Graphiques Chart.js déclarés en HTML : <canvas data-chart="bar" data-labels='[...]' data-values='[...]'>
  if (window.Chart) {
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.font.size = 13;
    Chart.defaults.color = "#5d6878";
    Chart.defaults.plugins.legend.labels.boxWidth = 12;
    document.querySelectorAll("canvas[data-chart]").forEach((cv) => {
      const type = cv.dataset.chart;
      const labels = JSON.parse(cv.dataset.labels || "[]");
      const values = JSON.parse(cv.dataset.values || "[]");
      if (!values.length || values.every((v) => v === 0)) {
        cv.parentElement.innerHTML = '<div class="empty-state"><i class="bi bi-bar-chart"></i>Aucune donnée</div>';
        return;
      }
      const color = cv.dataset.color || PALETTE[0];
      const isRound = type === "doughnut";
      new Chart(cv, {
        type: type,
        data: {
          labels: labels,
          datasets: [{
            label: cv.dataset.label || "",
            data: values,
            backgroundColor: isRound ? PALETTE.slice(0, values.length) : color,
            borderColor: isRound ? "#fff" : color,
            borderWidth: isRound ? 2 : 0,
            borderRadius: type === "bar" ? 4 : 0,
            fill: type === "line" ? { target: "origin", above: color + "22" } : false,
            tension: 0.3, cubicInterpolationMode: "monotone",
            pointRadius: type === "line" ? 2 : 0,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          indexAxis: cv.dataset.horizontal ? "y" : "x",
          cutout: isRound ? "62%" : undefined,
          plugins: { legend: { display: isRound, position: "right" } },
          scales: isRound ? {} : {
            x: { grid: { display: false } },
            y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "#e6e9ee" } },
          },
        },
      });
    });
  }
})();
