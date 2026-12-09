# Agente 5 · Vigía

Código: `src/multiagente/agents/vigia.py`. Pruebas: `tests/test_vigia.py`, `tests/test_vigia_orquestador.py`. Evento: `solicitud_vigia` en `src/multiagente/store/event_types.py`.

| Campo | Agente 5 · Vigía |
| :---- | :---- |
| Objetivo | Que ningún incidente abierto quede olvidado ni rezagado: pedir reevaluación cuando llega evidencia nueva y alertar las demoras en los casos graves |
| Entradas | El registro de eventos: los incidentes abiertos sin atender, ordenados por antigüedad, y la evidencia que llegó después de su última urgencia o ficha (reportes agrupados, radio, confirmaciones de campo) |
| Salidas | Solicitudes (`Solicitud`) para el triaje, la coordinación o el tablero, publicadas como eventos `solicitud_vigia` con su motivo. Cada una dispara algo real (abajo, "Qué pasa con cada solicitud") |
| Herramientas | `incidentes_sin_atender`, `evidencia_desde`, `solicitar_reevaluacion`, `alertar_tablero` |
| Memoria | Ninguna propia: el estado (y las solicitudes ya hechas) sale del registro |
| Límites | Nunca cambia urgencias (`level` ni `floor`) ni fichas, y no despacha: solo pide y alerta. Como máximo una solicitud por incidente y acción |
| Errores | Una falla del vigía se registra y no interrumpe al orquestador ni la recepción de reportes |
| Terminación | Ronda terminada, con las solicitudes de los casos desatendidos publicadas |

## Cuándo actúa

En rondas, por iniciativa propia (no está en la cadena de un reporte). Revisa:

1. **Sin ficha** (`sin_ficha`): incidentes con urgencia pero sin ficha tras el umbral de olvido (p. ej., la coordinación falló).
2. **Ficha pendiente** (`pendiente`): fichas sin aprobar, editar ni rechazar tras el umbral.
3. **Ambiguos**: incidentes con un reporte en "ambiguo, revisar", con evidencia nueva o tras el umbral. Un caso claro no se reevalúa por evidencia nueva: cada reporte nuevo ya pasó por el triaje al llegar.
4. **Graves sin despacho**: crítico o alto sin despacho aprobado tras el umbral crítico.

## Qué pasa con cada solicitud

El orquestador atiende cada `solicitud_vigia` al publicarla (`Orquestador._serve_watch`):

| Acción | Para | Qué pasa |
| :--- | :--- | :--- |
| `reevaluacion_triaje` | Triaje | El agente de triaje vuelve a correr sobre cada reporte del incidente que sigue ambiguo, con el registro de ahora: ve los otros reportes del incidente (`otros_reportes_del_incidente`) y lo nuevo de la radio. La nueva `urgencia_estimada` reemplaza a la vigente (la referencia) y referencia la solicitud; su primer paso dice "reevaluación pedida por el vigía". Los límites de siempre: el piso nunca baja y solo baja un nivel desde el clasificador. Sin LLM no se publica: nadie podría reevaluar y el caso ya está en revisión humana |
| `crear_ficha` | Coordinación | La coordinación arma la ficha que falta del incidente |
| `revisar_demora` | Tablero | La tarjeta muestra el aviso (`alerta`): la ficha espera la decisión del comandante |
| `alerta_olvido` | Tablero | La tarjeta muestra el aviso (`alerta`) y sube al principio de su nivel |

El aviso del tablero se apaga solo cuando el incidente se despacha (ficha aprobada o editada).

## Motivo

El motivo de cada solicitud sale de una plantilla con el tipo de incidente, el tiempo transcurrido y los reportes nuevos. La clase acepta un LLM para redactarlo, pero el orquestador no se lo pasa: así no llama al modelo en cada ronda.

## En el orquestador y en el tablero

El orquestador (`Orquestador.watch`, en `orquestador.py`) corre una ronda cada `SMA_VIGIA_INTERVAL` segundos (30) con los umbrales `SMA_VIGIA_CRITICO_S` (300: crítico o alto sin despacho → alerta) y `SMA_VIGIA_OLVIDO_S` (900: los demás). Cada solicitud queda en el registro como `solicitud_vigia` y se ve en la traza con el actor `vigia`, p. ej. `alerta de olvido en el tablero: ALERTA DE OLVIDO: Incidente … lleva 6 min sin despacho aprobado.` En el tablero, la tarjeta con aviso se ve marcada ("⚠ Vigía: lleva demasiado sin atender") y el detalle muestra el motivo.

Para la demo, bajar los umbrales para no esperar 5 minutos:

```bash
SMA_VIGIA_CRITICO_S=60 SMA_VIGIA_INTERVAL=10 SMA_DB=multiagente.sqlite python -m multiagente
```

Límite: como máximo una solicitud por incidente y acción, así que un incidente se reevalúa una sola vez aunque después llegue más evidencia.
