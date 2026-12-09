// Tablero (src/multiagente/dashboard/logic.js): cuerpos JSON de la API y HTML de cada parte.
// Se ejecutan con: node --test "tests/js/*.test.mjs"

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  EXAMPLES,
  INCIDENTS,
  OBSERVATION,
  buildAnswer,
  buildReport,
  cardHtml,
  detailHtml,
  fichaHtml,
  filterIncidents,
  pipeline,
  clipHtml,
  newDeviceId,
  questionHtml,
  questionsFor,
  traceHtml,
} from "../../src/multiagente/dashboard/logic.js";
import { example } from "./api_examples.mjs";

const CARD = example("IncidentList", "GET /api/incidents").incidents[0];
const TRACE = example("IncidentTrace", "GET /api/incidents/a1b2c3d4-7/trace");
const QUESTIONS = example("QuestionList", "GET /api/questions/a1b2c3d4").questions;

test("el reporte lleva los valores legibles de la API y el texto sin espacios", () => {
  const body = buildReport({
    deviceId: "a1b2c3d4", seq: 7, text: "  se cayó la casa  ", incident: "colapso",
    people: "de_2_a_5", barrio: "Chipre", signals: ["atrapados"], observation: "directa",
  });
  assert.deepEqual(body, {
    device_id: "a1b2c3d4", seq: 7, incident: "colapso", people: "de_2_a_5",
    signals: ["atrapados", "observacion_directa"], barrio: "Chipre", text: "se cayó la casa",
  });
  const empty = buildReport({ ...body, deviceId: "a1b2c3d4", text: "   ", signals: [] });
  assert.equal("text" in empty, false);
});

test("«Me lo contaron» no marca observación directa; «Lo estoy viendo» sí", () => {
  const base = { deviceId: "a1b2c3d4", seq: 1, incident: "herido", people: "una",
                 barrio: "Centro", signals: [] };
  assert.deepEqual(buildReport({ ...base, observation: "segunda_mano" }).signals, []);
  assert.deepEqual(buildReport({ ...base, observation: "directa" }).signals,
                   ["observacion_directa"]);
  assert.deepEqual(OBSERVATION[0], ["directa", "Lo estoy viendo"]);  // la opción por defecto
});

test("no se pregunta lo que el tipo ya dice", () => {
  const values = (incident) => questionsFor(incident).flatMap((q) => q.signals.map((x) => x.value));
  assert.ok(!values("incendio").includes("incendio"));
  assert.ok(values("colapso").includes("incendio"));  // un colapso puede tener fuego
  assert.ok(!values("fuga_gas").includes("riesgo_escena"));
  assert.ok(values("colapso").includes("atrapados"));
  assert.ok(!INCIDENTS.some(([v]) => v === "atrapados"));  // atrapados es pregunta, no tipo
  const body = buildReport({ deviceId: "a1b2c3d4", seq: 2, incident: "incendio", people: "no_se",
                             barrio: "Centro", signals: ["incendio", "atrapados"],
                             observation: "segunda_mano" });
  assert.deepEqual(body.signals, ["atrapados"]);
});

test("la respuesta coincide con los ejemplos de la API", () => {
  assert.deepEqual(
    buildAnswer({ deviceId: "a1b2c3d4", seq: 10, questionId: "#12", answer: "si" }),
    example("AnswerRequest", "POST /api/answers"),
  );
  assert.deepEqual(
    buildAnswer({ deviceId: "a1b2c3d4", seq: 11, questionId: "#14", answer: "opcion", option: 2 }),
    example("AnswerRequest", "POST /api/answers (opción)"),
  );
});

test("el identificador del ciudadano son 8 hex", () => {
  assert.match(newDeviceId(), /^[0-9a-f]{8}$/);
});

test("la ficha por decidir trae aprobar, editar y rechazar; una decidida, no", () => {
  const detail = example("IncidentDetail", "GET /api/incidents/a1b2c3d4-7");
  const open = fichaHtml({ ...detail, status: "pendiente", ficha_id: "#5" });
  assert.ok(open.includes('data-decide="aprobar" data-ficha="#5"'));
  assert.ok(open.includes('data-decide="rechazar" data-ficha="#5"'));
  assert.ok(open.includes("data-edit"));
  const editing = fichaHtml({ ...detail, status: "pendiente", ficha_id: "#5" }, { editing: true });
  assert.ok(editing.includes('id="edit-message"') && editing.includes('data-decide="editar"'));
  assert.ok(!fichaHtml({ ...detail, status: "aprobada", ficha_id: "#5" }).includes("data-decide"));
  assert.ok(fichaHtml({ ...detail, ficha_id: null }).includes("todavía no la prepara"));
});

test("la tarjeta de la lista es compacta, sin decisiones, y escapa el título", () => {
  const html = cardHtml({ ...CARD, title: "<script>x</script>" }, { selected: true });
  assert.ok(!html.includes("<script>") && html.includes("&lt;script&gt;"));
  assert.ok(!html.includes("data-decide") && html.includes("selected"));
});

test("«Por atender» deja las fichas por decidir y los incidentes sin ficha", () => {
  const list = ["pendiente", "aprobada", "sin_ficha", "rechazada", "conflicto"].map(
    (status, i) => ({ ...CARD, incident_id: String(i), status }),
  );
  assert.deepEqual(filterIncidents(list, "por_decidir").map((c) => c.status),
                   ["pendiente", "sin_ficha", "conflicto"]);
  assert.equal(filterIncidents(list, "todos").length, 5);
});

test("el detalle marca qué agentes actuaron, según la traza", () => {
  const steps = pipeline(TRACE);
  const acted = steps.filter(([, , done]) => done).map(([actor]) => actor);
  assert.deepEqual(acted, ["recepcion", "triaje", "correlacion", "coordinacion", "comandante"]);
  const detail = example("IncidentDetail", "GET /api/incidents/a1b2c3d4-7");
  const html = detailHtml(detail, TRACE, QUESTIONS.slice(0, 1));
  assert.ok(html.includes('class="pipeline"') && html.includes("Traza: qué hizo cada agente"));
  assert.ok(html.includes("El agente de recepción pregunta al ciudadano"));
});

test("cada ejemplo llena el formulario con valores válidos", () => {
  const types = new Set(INCIDENTS.map(([v]) => v));
  for (const e of EXAMPLES) {
    assert.ok(types.has(e.incident), e.label);
    const body = buildReport({ deviceId: "a1b2c3d4", seq: 1, ...e });
    assert.equal(body.text, e.text);
  }
});

test("la traza muestra cada evento en orden, con su agente, detalles y referencias", () => {
  const html = traceHtml(TRACE);
  const order = ["Ciudadano", "Recepción", "Triaje", "Correlación", "Coordinación", "Decisión humana"];
  const positions = order.map((label) => html.indexOf(`<span class="actor">${label}</span>`));
  assert.ok(positions.every((p) => p >= 0), "falta un agente");
  assert.deepEqual([...positions].sort((a, b) => a - b), positions);
  assert.ok(html.includes("regla: atrapados → crítica"));
  assert.ok(html.includes("← #5"));
  assert.ok(traceHtml({ entries: [] }).includes("Sin eventos"));
});

test("la pregunta del agente trae un botón por respuesta y siempre No sé", () => {
  const [siNo, opciones] = QUESTIONS;
  const a = questionHtml(siNo);
  assert.ok(a.includes('data-answer="si"') && a.includes('data-answer="no"'));
  assert.ok(a.includes('data-answer="no_se"'));
  const b = questionHtml(opciones);
  assert.ok(b.includes('data-answer="opcion" data-option="3"') && b.includes("Más de 20"));
  assert.ok(b.includes('data-answer="no_se"'));
});

test("un clip pendiente pide su texto; uno transcrito lo muestra", () => {
  const clip = example("RadioList", "GET /api/radio").clips[0];
  assert.ok(clipHtml(clip).includes(clip.text) && !clipHtml(clip).includes("textarea"));
  const pending = clipHtml({ ...clip, status: "pendiente", text: null });
  assert.ok(pending.includes(`data-clip-text="${clip.audio_id}"`));
});
