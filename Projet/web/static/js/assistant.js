// Assistant IA (RAG) : conversation, réponse en flux, sources citées.
(() => {
  const app = document.getElementById("assistant-app");
  if (!app) return;
  const $ = (id) => document.getElementById(id);
  const log = $("chatLog"), form = $("chatForm"), input = $("chatQ"), send = $("chatSend");
  const llm = $("llm"), llmHelp = $("llmHelp"), topk = $("topk");
  const history = [];
  let busy = false;

  // ------------------------------------------------------------------ rendu
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function inline(s) {
    return esc(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\[(\d{1,2})\]/g, '<span class="cite" title="Source $1">$1</span>');
  }
  function markdown(text) {                 // petit rendu Markdown sûr (texte échappé d'abord)
    const lines = text.replace(/\r/g, "").split("\n");
    let html = "", list = null, para = [];
    const flushPara = () => { if (para.length) { html += `<p>${para.map(inline).join("<br>")}</p>`; para = []; } };
    const closeList = () => { if (list) { html += `</${list}>`; list = null; } };
    for (const raw of lines) {
      const line = raw.trimEnd();
      let m;
      if (!line.trim()) { flushPara(); closeList(); continue; }
      if ((m = line.match(/^\s*#{1,6}\s+(.*)$/))) { flushPara(); closeList(); html += `<h4>${inline(m[1])}</h4>`; continue; }
      if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
        flushPara(); if (list !== "ul") { closeList(); html += "<ul>"; list = "ul"; }
        html += `<li>${inline(m[1])}</li>`; continue;
      }
      if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        flushPara(); if (list !== "ol") { closeList(); html += "<ol>"; list = "ol"; }
        html += `<li>${inline(m[1])}</li>`; continue;
      }
      closeList(); para.push(line);
    }
    flushPara(); closeList();
    return html;
  }
  function addMessage(role, html) {
    const empty = $("chatEmpty");
    if (empty) empty.remove();
    const el = document.createElement("div");
    el.className = `msg ${role === "user" ? "user" : "bot"}`;
    el.innerHTML = `<div class="who">${role === "user" ? "Vous" : "Assistant"}</div><div class="body">${html}</div>`;
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
    return el;
  }
  function renderSources(el, items, meta) {
    if (!items || !items.length) return;
    const d = document.createElement("details");
    d.className = "sources";
    d.innerHTML = `<summary>Sources (${items.length}), ${esc(meta || "")}</summary>` + items.map((s) =>
      `<div class="src"><b><span class="cite">${s.rank}</span> ${esc(s.label)}</b>` +
      `<span class="kind">${s.kind === "run" ? "résultats de l'analyse" : s.kind === "config" ? "configuration" : "documentation"}</span>` +
      `<p>${esc(s.text)}${s.text.length >= 480 ? "…" : ""}</p></div>`).join("");
    el.appendChild(d);
  }

  // ------------------------------------------------------------------ options
  function updateHelp() {
    const v = llm.value;
    if (v === "chatgpt") llmHelp.textContent = "La question et les passages trouvés sont envoyés à l'API OpenAI. Pour rester sur ce PC, choisissez un modèle Ollama.";
    else if (v.startsWith("ollama:")) llmHelp.textContent = "Modèle local : aucune donnée ne quitte ce PC. Plus lent sur processeur.";
    else llmHelp.textContent = llmHelp.dataset.key === "1"
      ? "Réponse composée des phrases les plus pertinentes des documents."
      : "Pour des réponses rédigées : clé OPENAI_API_KEY dans .streamlit/secrets.toml, ou Ollama lancé sur ce PC.";
  }
  llm.addEventListener("change", updateHelp);
  topk.addEventListener("input", () => { $("topkVal").textContent = topk.value; });
  updateHelp();

  // ------------------------------------------------------------------ question
  async function ask(question) {
    if (busy || !question.trim()) return;
    busy = true; send.disabled = true; input.value = "";
    addMessage("user", markdown(question));
    const bot = addMessage("bot", '<span class="typing" aria-label="Réponse en cours"><span></span><span></span><span></span></span>');
    const body = bot.querySelector(".body");
    let text = "", notice = "";
    try {
      const resp = await fetch(app.dataset.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": app.dataset.csrf },
        body: JSON.stringify({
          question, context: $("ctx").value, model: llm.value, embeddings: $("emb").checked,
          ollama_embed: app.dataset.ollamaEmbed === "1", k: Number(topk.value), history: history.slice(-4),
        }),
      });
      if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.error || `Erreur ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
          if (!line.trim()) continue;
          const msg = JSON.parse(line);
          if (msg.type === "meta") {
            $("indexCard").classList.remove("d-none");
            $("indexInfo").innerHTML = `${msg.n_doc} passages de documentation<br>${msg.n_run} fiches de l'analyse<br>Recherche ${esc(msg.mode)}`;
          } else if (msg.type === "notice") {
            notice = `<div class="notice-inline">${esc(msg.text)}</div>`;
          } else if (msg.type === "token") {
            text += msg.text;
            body.innerHTML = notice + markdown(text);
            log.scrollTop = log.scrollHeight;
          } else if (msg.type === "sources") {
            renderSources(bot, msg.items, msg.meta);
          }
        }
      }
      history.push({ role: "user", content: question }, { role: "assistant", content: text });
    } catch (e) {
      body.innerHTML = `<div class="notice-inline">${esc(e.message || String(e))}</div>`;
    } finally {
      busy = false; send.disabled = false; input.focus();
      log.scrollTop = log.scrollHeight;
    }
  }

  form.addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(input.value); }
  });
  document.querySelectorAll("[data-suggest]").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
  $("chatReset").addEventListener("click", () => window.location.reload());
})();
