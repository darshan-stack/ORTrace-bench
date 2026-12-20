// Generates lib/report.gen.ts from ../schema/report.schema.json.
// Usage: node scripts/gen-types.mjs  (run from web_lab/)
import { compileFromFile } from "json-schema-to-typescript";
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const schemaPath = join(here, "..", "..", "schema", "report.schema.json");
const outPath = join(here, "..", "lib", "report.gen.ts");

const ts = await compileFromFile(schemaPath, {
  bannerComment:
    "// GENERATED from schema/report.schema.json — do not edit by hand.\n// Regenerate: npm run gen-types (in web_lab/)\n",
  style: { singleQuote: false, semi: true },
});

mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, ts);
console.log(`Wrote ${outPath}`);
