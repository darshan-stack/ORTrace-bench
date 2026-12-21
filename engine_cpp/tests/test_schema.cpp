// Minimal JSON Schema validator covering the keywords used by
// schema/report.schema.json (no external schema library available offline).
#include <fstream>
#include <regex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace ortrace {
namespace {

using nlohmann::json;

bool type_matches(const json& v, const std::string& t) {
    if (t == "null") return v.is_null();
    if (t == "boolean") return v.is_boolean();
    if (t == "object") return v.is_object();
    if (t == "array") return v.is_array();
    if (t == "string") return v.is_string();
    if (t == "number") return v.is_number();
    if (t == "integer") return v.is_number_integer();
    return false;
}

void validate(const json& schema, const json& v, const std::string& path,
              std::vector<std::string>& errors) {
    if (schema.contains("type")) {
        const auto& t = schema.at("type");
        bool ok = t.is_string() ? type_matches(v, t.get<std::string>()) : false;
        if (t.is_array()) {
            for (const auto& item : t) {
                ok = ok || type_matches(v, item.get<std::string>());
            }
        }
        if (!ok) {
            errors.push_back(path + ": wrong type");
            return;
        }
    }
    if (schema.contains("const") && v != schema.at("const")) {
        errors.push_back(path + ": const mismatch");
    }
    if (schema.contains("enum")) {
        bool found = false;
        for (const auto& item : schema.at("enum")) found = found || item == v;
        if (!found) errors.push_back(path + ": not in enum");
    }
    if (v.is_string()) {
        const auto& s = v.get_ref<const std::string&>();
        if (schema.contains("minLength") &&
            s.size() < schema.at("minLength").get<std::size_t>()) {
            errors.push_back(path + ": shorter than minLength");
        }
        if (schema.contains("pattern") &&
            !std::regex_search(s, std::regex(schema.at("pattern").get<std::string>()))) {
            errors.push_back(path + ": pattern mismatch");
        }
    }
    if (v.is_number() && schema.contains("minimum") &&
        v.get<double>() < schema.at("minimum").get<double>()) {
        errors.push_back(path + ": below minimum");
    }
    if (v.is_object()) {
        if (schema.contains("required")) {
            for (const auto& key : schema.at("required")) {
                if (!v.contains(key.get<std::string>())) {
                    errors.push_back(path + ": missing " + key.get<std::string>());
                }
            }
        }
        const auto props = schema.contains("properties") ? schema.at("properties") : json::object();
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (props.contains(it.key())) {
                validate(props.at(it.key()), it.value(), path + "/" + it.key(), errors);
            } else if (schema.contains("additionalProperties") &&
                       schema.at("additionalProperties") == false) {
                errors.push_back(path + ": unexpected " + it.key());
            }
        }
    }
    if (v.is_array() && schema.contains("items")) {
        for (std::size_t i = 0; i < v.size(); ++i) {
            validate(schema.at("items"), v[i], path + "/" + std::to_string(i), errors);
        }
    }
}

json load_json(const std::string& path) {
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << "cannot open " << path;
    json j;
    in >> j;
    return j;
}

TEST(SchemaTest, RealReportValidatesAgainstSchema) {
    const json schema = load_json(ORTRACE_SCHEMA_PATH);
    const json report = load_json(ORTRACE_SAMPLE_REPORT_PATH);
    std::vector<std::string> errors;
    validate(schema, report, "$", errors);
    for (const auto& e : errors) ADD_FAILURE() << e;
    EXPECT_TRUE(errors.empty());
}

// Keywords implemented by validate() above. Anything else in the schema is
// rejected by SchemaUsesOnlySupportedKeywords below so the subset validator
// cannot silently drift from schema/report.schema.json.
//   Validation: type, const, enum, minLength, pattern, minimum, required,
//               properties, additionalProperties (literal false only),
//               items (single object schema only)
//   Annotations (ignored by validate): $schema, $id, title, description
const std::set<std::string> kSupportedKeywords = {
    "type", "const", "enum", "minLength", "pattern", "minimum",
    "required", "properties", "additionalProperties", "items",
};
const std::set<std::string> kAnnotationKeywords = {
    "$schema", "$id", "title", "description",
};

void collect_unsupported(const json& schema, const std::string& path,
                         std::vector<std::string>& unsupported) {
    if (schema.is_boolean()) {
        unsupported.push_back(path + ": boolean schemas are not supported");
        return;
    }
    for (auto it = schema.begin(); it != schema.end(); ++it) {
        const std::string& key = it.key();
        const std::string here = path + "/" + key;
        if (key == "properties") {
            for (auto pit = it.value().begin(); pit != it.value().end(); ++pit) {
                collect_unsupported(pit.value(), here + "/" + pit.key(), unsupported);
            }
            continue;
        }
        if (key == "items" || key == "additionalProperties") {
            if (!it.value().is_object()) {
                if (key == "items" || it.value() != false) {
                    unsupported.push_back(here + ": only false / object schema form is supported");
                }
                continue;
            }
            if (key == "additionalProperties") {
                unsupported.push_back(here + ": only literal false is supported");
                continue;
            }
            collect_unsupported(it.value(), here, unsupported);
            continue;
        }
        if (key == "required" || key == "enum" || key == "const") continue;
        if (kSupportedKeywords.count(key) == 0 && kAnnotationKeywords.count(key) == 0) {
            unsupported.push_back(here + ": unsupported keyword '" + key + "'");
        }
    }
}

std::vector<std::string> schema_unsupported_keywords(const json& schema) {
    std::vector<std::string> unsupported;
    collect_unsupported(schema, "$", unsupported);
    return unsupported;
}

TEST(SchemaTest, SchemaUsesOnlySupportedKeywords) {
    const json schema = load_json(ORTRACE_SCHEMA_PATH);
    const auto unsupported = schema_unsupported_keywords(schema);
    if (!unsupported.empty()) {
        std::string msg =
            "schema/report.schema.json uses keywords the C++ subset validator does not implement; "
            "extend validate() in engine_cpp/tests/test_schema.cpp (or get approval for a full "
            "JSON Schema library) and update docs/SCHEMA-VALIDATOR.md:\n";
        for (const auto& u : unsupported) msg += "  - " + u + "\n";
        FAIL() << msg;
    }
}

TEST(SchemaTest, UnsupportedKeywordGuardFiresLoudly) {
    json schema = load_json(ORTRACE_SCHEMA_PATH);
    schema["properties"]["schema_version"]["maxLength"] = 5;
    const auto unsupported = schema_unsupported_keywords(schema);
    ASSERT_EQ(unsupported.size(), 1u);
    EXPECT_NE(unsupported[0].find("maxLength"), std::string::npos) << unsupported[0];
}

TEST(SchemaTest, ValidatorRejectsBrokenReport) {
    const json schema = load_json(ORTRACE_SCHEMA_PATH);
    json report = load_json(ORTRACE_SAMPLE_REPORT_PATH);
    report["schema_version"] = "2.0.0";
    report["runtime"].erase("actual_ep");
    report["benchmark"]["latency_ms"]["p50"] = -1.0;
    report["unexpected"] = true;
    std::vector<std::string> errors;
    validate(schema, report, "$", errors);
    EXPECT_EQ(errors.size(), 4u);
}

}  // namespace
}  // namespace ortrace
