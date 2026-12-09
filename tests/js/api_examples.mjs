// Ejemplos de la API (tests/fixtures/api_examples.json). Las pruebas de Python los validan
// contra src/multiagente/api.py; las del tablero comparan con ellos lo que arma.
import { readFileSync } from "node:fs";

const FIXTURE = JSON.parse(
  readFileSync(new URL("../fixtures/api_examples.json", import.meta.url), "utf8"),
);

/** Cuerpo del ejemplo válido de `schema` en la ruta `route`. */
export function example(schema, route) {
  const found = FIXTURE.valid.find((e) => e.schema === schema && e.route === route);
  if (!found) throw new Error(`sin ejemplo ${schema} en ${route}`);
  return found.body;
}
