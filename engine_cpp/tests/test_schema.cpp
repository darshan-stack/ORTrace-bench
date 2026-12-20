// Minimal JSON Schema validator covering the keywords used by
// schema/report.schema.json (no external schema library available offline).
#include <fstream>
#include <regex>
#include <string>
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
