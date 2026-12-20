import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import Ajv2020 from "ajv/dist/2020.js";

const read = (rel) =>
  JSON.parse(readFileSync(new URL(rel, import.meta.url), "utf8"));
const schema = read("../../schema/report.schema.json");
const sample = read("../../docs/results/mobilenetv2_cpu_run1.json");

test("real report validates against schema", () => {
  const validate = new Ajv2020({ allErrors: true }).compile(schema);
  assert.equal(validate(sample), true, JSON.stringify(validate.errors));
});

test("unexpected top-level field is rejected", () => {
  const validate = new Ajv2020({ allErrors: true }).compile(schema);
  assert.equal(validate({ ...sample, calibrationComparison: [] }), false);
});
