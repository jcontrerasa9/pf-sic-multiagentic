"""Mensajes de ciudadanos para las pruebas: cuerpos JSON de /api/reports y /api/answers, y
`receive`, que los entrega como lo hace la API."""

from multiagente.api import AnswerRequest, MessageAck, ReportRequest
from multiagente.domain import Flag, Incident, People, flag_names, name_of
from multiagente.orquestador import Orquestador

DEVICE = 0xA1B2C3D4
BARRIOS = {1: "El Cable", 2: "Av. Santander", 3: "Chipre", 4: "Centro", 5: "Palermo", 6: "Milán"}
ANSWERS = {0: "no", 1: "si", 2: "no_se"}  # respuesta con un toque; 0x10 + k es la opción k


def report(
    text: str = "",
    *,
    incident: Incident = Incident.COLAPSO,
    flags: Flag = Flag.OBSERVACION_DIRECTA,
    people: People = People.NO_SE,
    seq: int = 7,
    barrio: int | None = 3,
    geohash: str | None = None,
    device: int = DEVICE,
) -> dict:
    body = {
        "device_id": f"{device:08x}",
        "seq": seq,
        "incident": name_of(incident),
        "people": name_of(people),
        "signals": list(flag_names(flags)),
    }
    if geohash is not None:
        body["geohash"] = geohash
    else:
        body["barrio"] = BARRIOS[barrio or 4]
    if text:
        body["text"] = text
    return body


def answer(question_id: str, code: int = 1, *, device: int = DEVICE, seq: int = 100) -> dict:
    body = {"device_id": f"{device:08x}", "seq": seq, "question_id": question_id}
    if code in ANSWERS:
        return {**body, "answer": ANSWERS[code]}
    return {**body, "answer": "opcion", "option": code - 0x10}


def receive(node: Orquestador, body: dict) -> MessageAck:
    """Valida el cuerpo con el modelo de la API y lo entrega al nodo."""
    if "question_id" in body:
        return node.receive_answer(AnswerRequest.model_validate(body))
    return node.receive_report(ReportRequest.model_validate(body))
