// Tablero: conecta la página con la API (api.py). Consulta cada POLL_MS; la lógica pura
// (cuerpos JSON y HTML) está en logic.js.

import {
  EXAMPLES,
  INCIDENTS,
  OBSERVATION,
  PEOPLE,
  TO_DECIDE,
  buildAnswer,
  buildReport,
  cardHtml,
  clipHtml,
  detailHtml,
  escapeHtml,
  filterIncidents,
  newDeviceId,
  questionsFor,
} from "./logic.js";

const POLL_MS = 3000;
const OPERATOR = "comandante"; // quién decide: la API lo guarda en el evento `decision`

const state = {
  deviceId: localStorage.getItem("multiagente_device") || newDeviceId(),
  seq: Number(localStorage.getItem("multiagente_seq") || 0),
  incidents: [],
  filter: "por_decidir",
  selected: null,
  editing: false,
};
localStorage.setItem("multiagente_device", state.deviceId);

const $ = (id) => document.getElementById(id);

/** Repinta solo si cambió: así la consulta periódica no recrea botones ni borra el foco. */
function paint(el, html) {
  if (el.dataset.html === html) return;
  el.innerHTML = html;
  el.dataset.html = html;
}

function nextSeq() {
  state.seq += 1;
  localStorage.setItem("multiagente_seq", String(state.seq));
  return state.seq;
}

async function api(path, options = {}) {
  try {
    const json = typeof options.body === "string";
    const res = await fetch(path, {
      ...options,
      headers: json ? { "Content-Type": "application/json" } : options.headers,
    });
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  } catch {
    return { ok: false, status: 0, data: { error: "no hay conexión con la API" } };
  }
}

function notify(text, error = false) {
  const el = $("notice");
  el.textContent = text;
  el.className = error ? "notice show error" : "notice show";
  clearTimeout(notify.timer);
  notify.timer = setTimeout(() => (el.className = "notice"), 6000);
}

// --- Entrada: pestañas, reporte y radio --------------------------------------------------

function setupTabs() {
  document.querySelectorAll("[data-tab]").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll("[data-tab]").forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
        $(t.dataset.tab).hidden = !active;
      });
    });
  });
}

function paintQuestions(checked = []) {
  $("questions").innerHTML = questionsFor($("incident").value)
    .map(
      (q) => `<fieldset><legend>${q.title}</legend>${q.signals
        .map(
          (s) =>
            `<label><input type="checkbox" value="${s.value}"${checked.includes(s.value) ? " checked" : ""}> ${s.label}</label>`,
        )
        .join("")}</fieldset>`,
    )
    .join("");
}

function fillExample(example) {
  $("text").value = example.text;
  $("incident").value = example.incident;
  $("barrio").value = example.barrio;
  $("people").value = example.people;
  paintQuestions(example.signals);
  document.querySelector(`input[name=observation][value=${example.observation}]`).checked = true;
  $("text").focus();
}

async function setupReportForm() {
  $("incident").innerHTML = INCIDENTS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  $("people").innerHTML = PEOPLE.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  $("observation").innerHTML = OBSERVATION.map(
    ([v, l], i) =>
      `<label><input type="radio" name="observation" value="${v}"${i === 0 ? " checked" : ""}> ${l}</label>`,
  ).join("");
  const barrios = await fetch("/data/barrios.json").then((r) => r.json()).catch(() => []);
  $("barrio").innerHTML = barrios
    .map((b) => `<option value="${escapeHtml(b.name)}">${escapeHtml(b.name)}</option>`)
    .join("");
  $("incident").addEventListener("change", () => paintQuestions());
  paintQuestions();

  $("examples").innerHTML = EXAMPLES.map(
    (e, i) => `<button type="button" class="chip" data-example="${i}">${e.label}</button>`,
  ).join("");
  $("examples").addEventListener("click", (event) => {
    const i = event.target.dataset.example;
    if (i !== undefined) fillExample(EXAMPLES[Number(i)]);
  });

  $("report-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const submit = event.submitter;
    submit.disabled = true;
    submit.textContent = "Los agentes están trabajando…";
    const body = buildReport({
      deviceId: state.deviceId,
      seq: nextSeq(),
      text: $("text").value,
      incident: $("incident").value,
      people: $("people").value,
      barrio: $("barrio").value,
      signals: [...$("questions").querySelectorAll("input:checked")].map((i) => i.value),
      observation: document.querySelector("input[name=observation]:checked").value,
    });
    const res = await api("/api/reports", { method: "POST", body: JSON.stringify(body) });
    submit.disabled = false;
    submit.textContent = "Enviar a los agentes";
    if (!res.ok) return notify(`No se pudo enviar: ${res.data.error || res.status}`, true);
    $("report-form").reset();
    paintQuestions();
    await refresh();
    // El reporte puede haberse agrupado en un incidente que ya existía.
    const found = await findIncidentOf(res.data.report_id);
    notify(found && found !== res.data.report_id
      ? "Reporte recibido: la correlación lo agrupó en un incidente que ya existía."
      : "Reporte recibido y procesado por los agentes.");
    await select(found || state.selected);
  });
}

async function findIncidentOf(reportId) {
  for (const card of state.incidents) {
    if (card.incident_id === reportId) return card.incident_id;
  }
  for (const card of state.incidents) {
    const res = await api(`/api/incidents/${encodeURIComponent(card.incident_id)}`);
    if (res.ok && res.data.report_ids.includes(reportId)) return card.incident_id;
  }
  return null;
}

function setupRadio() {
  $("radio-file").addEventListener("change", async () => {
    const file = $("radio-file").files[0];
    if (!file) return;
    notify("Clip enviado; transcribiendo…");
    const res = await api("/api/radio", {
      method: "POST",
      body: file,
      headers: { "Content-Type": file.type || "audio/ogg" },
    });
    $("radio-file").value = "";
    if (!res.ok) return notify(`No se pudo subir el clip: ${res.data.error || res.status}`, true);
    notify(res.data.status === "pendiente"
      ? `No se pudo transcribir (${res.data.note || "sin transcriptor"}): escribe su texto abajo.`
      : "Clip transcrito: el agente de recepción lo separó en reportes.");
    await refresh();
  });

  $("radio-list").addEventListener("click", async (event) => {
    const audioId = event.target.dataset.clip;
    if (!audioId) return;
    const text = document.querySelector(`[data-clip-text="${audioId}"]`).value.trim();
    if (!text) return notify("Escribe el texto del clip.", true);
    const res = await api(`/api/radio/${audioId}/transcription`, {
      method: "POST",
      body: JSON.stringify({ text, operator: OPERATOR }),
    });
    if (!res.ok) return notify(`No se pudo guardar: ${res.data.error || res.status}`, true);
    notify("Texto guardado: el agente de recepción lo separó en reportes.");
    await refresh();
  });
}

// --- Incidentes --------------------------------------------------------------------------

function renderIncidents() {
  const open = filterIncidents(state.incidents, "por_decidir").length;
  $("count-open").textContent = `(${open})`;
  $("count-all").textContent = `(${state.incidents.length})`;
  const shown = filterIncidents(state.incidents, state.filter);
  const empty = state.incidents.length
    ? `<p class="empty">No hay incidentes por atender. Mira «Todos».</p>`
    : `<p class="empty">Todavía no hay incidentes. Envía un reporte o prueba un ejemplo.</p>`;
  paint(
    $("incidents"),
    shown.length
      ? shown.map((c) => cardHtml(c, { selected: c.incident_id === state.selected })).join("")
      : empty,
  );
}

function setupIncidents() {
  document.querySelectorAll("[data-filter]").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.filter = tab.dataset.filter;
      document.querySelectorAll("[data-filter]").forEach((t) => t.classList.toggle("active", t === tab));
      renderIncidents();
    });
  });
  $("incidents").addEventListener("click", (event) => {
    const card = event.target.closest("[data-incident]");
    if (card) select(card.dataset.incident);
  });
}

// --- Detalle y decisión ------------------------------------------------------------------

async function select(incidentId) {
  if (incidentId !== state.selected) state.editing = false;
  state.selected = incidentId;
  renderIncidents();
  await renderSelected();
}

async function renderSelected() {
  const panel = $("detail");
  if (!state.selected) {
    paint(panel, `<p class="empty">Elige un incidente para ver qué hizo cada agente y decidir su despacho.</p>`);
    return;
  }
  const id = encodeURIComponent(state.selected);
  const [detail, trace, questions] = await Promise.all([
    api(`/api/incidents/${id}`),
    api(`/api/incidents/${id}/trace`),
    api(`/api/questions/${state.deviceId}`),
  ]);
  if (!detail.ok || !trace.ok) {
    paint(panel, `<p class="error">${escapeHtml(detail.data.error || trace.data.error)}</p>`);
    return;
  }
  const reports = new Set(detail.data.report_ids);
  const pending = (questions.data.questions || []).filter((q) => reports.has(q.report_id));
  if (state.editing && !TO_DECIDE.has(detail.data.status)) state.editing = false;
  paint(panel, detailHtml(detail.data, trace.data, pending, { editing: state.editing }));
}

async function decide(fichaId, action) {
  const body = { ficha_id: fichaId, action, operator: OPERATOR };
  if (action === "editar") {
    const text = $("edit-message").value.trim();
    if (!text) return notify("El mensaje no puede quedar vacío.", true);
    body.edited_message = text;
  }
  const res = await api("/api/decisions", { method: "POST", body: JSON.stringify(body) });
  if (!res.ok) return notify(`No se pudo decidir: ${res.data.error || res.status}`, true);
  state.editing = false;
  notify({
    aprobar: "Despacho aprobado.",
    editar: "Mensaje editado y despacho aprobado.",
    rechazar: "Ficha rechazada: el agente de coordinación preparó otra.",
  }[action]);
  await refresh();
}

function setupDetail() {
  $("detail").addEventListener("click", async (event) => {
    const target = event.target.closest("button");
    if (!target) return;
    if (target.dataset.decide) return decide(target.dataset.ficha, target.dataset.decide);
    if ("edit" in target.dataset || "cancelEdit" in target.dataset) {
      state.editing = "edit" in target.dataset;
      await renderSelected();
      if (state.editing) $("edit-message").focus();
      return;
    }
    if (!target.dataset.answer) return;
    const option = target.dataset.option === undefined ? null : Number(target.dataset.option);
    const body = buildAnswer({
      deviceId: state.deviceId,
      seq: nextSeq(),
      questionId: target.dataset.question,
      answer: target.dataset.answer,
      option,
    });
    const res = await api("/api/answers", { method: "POST", body: JSON.stringify(body) });
    if (!res.ok) return notify(`No se pudo responder: ${res.data.error || res.status}`, true);
    notify("Respuesta registrada: queda como dato para los rescatistas.");
    await refresh();
  });
}

// --- Ciclo -------------------------------------------------------------------------------

async function refresh() {
  const [incidents, radio] = await Promise.all([api("/api/incidents"), api("/api/radio")]);
  if (!incidents.ok) {
    notify("Sin conexión con la API: reintentando…", true);
    return;
  }
  state.incidents = incidents.data.incidents;
  renderIncidents();
  // No se repinta la radio mientras se escribe el texto de un clip.
  if (radio.ok && !document.activeElement?.closest?.("#radio-list")) {
    const clips = radio.data.clips;
    paint($("radio-list"), clips.length ? clips.map(clipHtml).join("") : `<p class="empty">Sin clips todavía.</p>`);
  }
  // Mientras se edita el mensaje no se repinta el detalle (borraría lo escrito).
  if (!state.editing) await renderSelected();
}

setupTabs();
await setupReportForm();
setupRadio();
setupIncidents();
setupDetail();
await refresh();
setInterval(refresh, POLL_MS);
