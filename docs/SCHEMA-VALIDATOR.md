# C++ JSON Schema validator coverage

The C++ test target `ortrace_tests` validates real reports against
`schema/report.schema.json` using a small hand-written validator in
`engine_cpp/tests/test_schema.cpp` (no external JSON Schema library was
added). The Python tests use `jsonschema` (full Draft 2020-12); the web test
uses `ajv`.

## Supported keywords

| Keyword | Notes |
|---|---|
| `type` | string or array of strings; `number`, `integer`, `boolean`, `object`, `array`, `string`, `null` |
| `const` | JSON equality |
| `enum` | membership by JSON equality |
| `minLength` | byte length (`std::string::size`) |
| `pattern` | `std::regex_search` (ECMAScript grammar); the code uses a valid regex but does not validate `pattern` syntax |
| `minimum` | numeric `>=` |
| `required` | object keys |
| `properties` | recurses into matching properties |
| `additionalProperties` | literal `false` only; `true` is treated as absent |
| `items` | a single object schema (applies to all array elements) |

Annotation keywords copied from the schema and ignored during validation:
`$schema`, `$id`, `title`, `description`.

## Not supported

Any other Draft 2020-12 keyword fails the guard test. Examples:
`maxLength`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`,
`minItems`, `maxItems`, `uniqueItems`, `minProperties`, `maxProperties`,
`format`, `patternProperties`, `propertyNames`, `dependentRequired`,
`dependentSchemas`, `additionalProperties` as a schema or `true`, `items` as
an array form / `prefixItems`, boolean schemas (`true`/`false`), `$ref` /
`$defs` / `definitions`, `allOf`, `anyOf`, `oneOf`, `not`, `if`/`then`/`else`,
`contains`, `unevaluatedProperties`, `unevaluatedItems`.

## Drift guard

`SchemaTest.SchemaUsesOnlySupportedKeywords` walks
`schema/report.schema.json` and fails with the offending keyword and JSON
path if the schema starts using anything outside the supported/annotation
sets. `SchemaTest.UnsupportedKeywordGuardFiresLoudly` proves the guard fires
(adds `maxLength` to a copy of the schema).

When the schema needs a new keyword, either extend `validate()` in
`engine_cpp/tests/test_schema.cpp` (and update this table) or get approval to
add a full JSON Schema library such as `pboettch/json-schema-validator`.
