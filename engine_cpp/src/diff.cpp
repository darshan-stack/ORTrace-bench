#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ortrace {

using json = nlohmann::json;

struct DiffOptions {
    std::string before_path;
    std::string after_path;
    bool force = false;
    std::string export_html;
    bool has_before_cv = false;
    bool has_after_cv = false;
    double before_cv = 0.0;  // run-to-run CV in percent
    double after_cv = 0.0;
};

json load_report(const std::string& path);
void check_compatibility(const json& before, const json& after, bool force);
std::string build_html_diff(const json& before, const json& after);
DiffOptions parse_diff_cli(int argc, char** argv);

}  // namespace ortrace

namespace {

using json = nlohmann::json;

std::string jstr(const json& j, const std::string& key, const std::string& def) {
    if (j.contains(key) && j[key].is_string()) {
        return j[key].get<std::string>();
    }
    return def;
}

double jnum(const json& j, const std::string& key, double def) {
    if (j.contains(key) && j[key].is_number()) {
        return j[key].get<double>();
    }
    return def;
}

double sem(double stddev, int count) {
    if (count <= 0 || !std::isfinite(stddev) || stddev <= 0.0) {
        return 0.0;
    }
    return stddev / std::sqrt(static_cast<double>(count));
}

double diff_noise(double sem1, double sem2) {
    return std::sqrt(sem1 * sem1 + sem2 * sem2);
}

std::string fmt_ms(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << v;
    return oss.str();
}

std::string fmt_pct(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << v << "%";
    return oss.str();
}

std::string html_escape(const std::string& s) {
    std::ostringstream oss;
    for (char c : s) {
        switch (c) {
            case '<': oss << "&lt;"; break;
            case '>': oss << "&gt;"; break;
            case '&': oss << "&amp;"; break;
            case '"': oss << "&quot;"; break;
            case '\'': oss << "&#39;"; break;
            default: oss << c;
        }
    }
    return oss.str();
}

std::string model_key(const json& j) {
    return j.contains("model") ? jstr(j["model"], "name", "") : "";
}

std::string ort_key(const json& j) {
    return j.contains("runtime") ? jstr(j["runtime"], "ort_version", "") : "";
}

std::string ep_key(const json& j) {
    return jstr(j["runtime"], "actual_ep", "");
}

}  // namespace

namespace ortrace {

json load_report(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open report: " + path);
    }
    json j;
    in >> j;
    return j;
}

void check_compatibility(const json& before, const json& after, bool force) {
    std::vector<std::string> problems;

    if (model_key(before) != model_key(after)) {
        problems.push_back("model differs: before='" + model_key(before) +
                           "', after='" + model_key(after) + "'");
    }
    if (ort_key(before) != ort_key(after)) {
        problems.push_back("ORT version differs: before='" + ort_key(before) +
                           "', after='" + ort_key(after) + "'");
    }
    if (ep_key(before) != ep_key(after)) {
        problems.push_back("execution provider differs: before='" + ep_key(before) +
                           "', after='" + ep_key(after) + "'");
    }

    if (!problems.empty() && !force) {
        std::ostringstream oss;
        oss << "Reports are not comparable. Refusing to diff unless --force is given.\n";
        for (const auto& p : problems) {
            oss << "  - " << p << "\n";
        }
        throw std::runtime_error(oss.str());
    }
    if (!problems.empty() && force) {
        std::cerr << "[WARN] Diffing reports with detected differences (--force):\n";
        for (const auto& p : problems) {
            std::cerr << "  - " << p << "\n";
        }
    }
}

std::string build_html_diff(const json& before, const json& after) {
    auto emit_events = [](const json& j, std::ostringstream& oss) {
        if (!j.contains("timeline") || !j["timeline"].is_array() ||
            j["timeline"].is_null()) {
            return;
        }
        for (const auto& ev : j["timeline"]) {
            double start =
                ev.contains("start_us") ? ev["start_us"].get<double>() : 0.0;
            double dur =
                ev.contains("duration_us") ? ev["duration_us"].get<double>() : 0.0;
            std::string name =
                ev.contains("op_name") ? ev["op_name"].get<std::string>() : "";
            std::string op_type =
                ev.contains("op_type") ? ev["op_type"].get<std::string>() : "";
            std::string ep =
                ev.contains("ep") ? ev["ep"].get<std::string>() : "";
            bool is_memcpy =
                ev.contains("is_memcpy") && ev["is_memcpy"].get<bool>();
            oss << "  { start_us: " << start << ", dur_us: " << dur
                << ", name: \"" << html_escape(name) << "\", op_type: \""
                << html_escape(op_type) << "\", ep: \"" << html_escape(ep)
                << "\", memcpy: " << (is_memcpy ? "true" : "false") << " },\n";
        }
    };

    std::ostringstream before_events, after_events;
    emit_events(before, before_events);
    emit_events(after, after_events);

    std::ostringstream oss;
    oss << "<!DOCTYPE html>\n"
        << "<html lang=\"en\">\n"
        << "<head>\n"
        << "<meta charset=\"UTF-8\">\n"
        << "<title>ortrace diff — timeline comparison</title>\n"
        << "<style>\n"
        << "body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; "
        << "margin: 24px; background: #fafafa; }\n"
        << "h1 { font-size: 18px; margin-bottom: 8px; }\n"
        << ".meta { font-size: 13px; color: #555; margin-bottom: 16px; }\n"
        << ".chart { display: flex; flex-direction: column; gap: 10px; }\n"
        << ".lane { display: flex; align-items: center; gap: 10px; }\n"
        << ".lane-label { width: 120px; font-size: 13px; font-weight: 600; "
        << "color: #333; user-select: none; }\n"
        << ".lane-track { flex: 1; height: 34px; position: relative; border: 1px solid #ddd; "
        << "border-radius: 6px; background: #fff; overflow: hidden; }\n"
        << ".event { position: absolute; height: 30px; border-radius: 4px; "
        << "font-size: 11px; line-height: 30px; padding: 0 6px; overflow: hidden; "
        << "white-space: nowrap; text-overflow: ellipsis; box-sizing: border-box; }\n"
        << ".event.before { background: #4f46e5; color: #fff; }\n"
        << ".event.after { background: #059669; color: #fff; }\n"
        << ".event.memcpy { opacity: 0.55; }\n"
        << ".axis { display: flex; align-items: center; margin-top: 6px; }\n"
        << ".axis-label { width: 120px; font-size: 11px; color: #666; }\n"
        << ".axis-line { flex: 1; height: 1px; background: #ccc; margin-right: 8px; }\n"
        << ".axis-tick { font-size: 10px; color: #888; white-space: nowrap; }\n"
        << ".legend { display: flex; gap: 16px; margin-bottom: 12px; font-size: 12px; }\n"
        << ".legend span { display: flex; align-items: center; gap: 6px; }\n"
        << ".swatch { width: 14px; height: 14px; border-radius: 3px; }\n"
        << "</style>\n"
        << "</head>\n"
        << "<body>\n"
        << "<h1>ortrace diff — timeline comparison</h1>\n"
        << "<div class=\"meta\">Before: " << html_escape(model_key(before))
        << " | After: " << html_escape(model_key(after)) << "</div>\n"
        << "<div class=\"legend\">\n"
        << "  <span><span class=\"swatch\" style=\"background:#4f46e5\"></span>Before</span>\n"
        << "  <span><span class=\"swatch\" style=\"background:#059669\"></span>After</span>\n"
        << "  <span><span class=\"swatch\" style=\"background:#94a3b8\"></span>memcpy (faded)</span>\n"
        << "</div>\n"
        << "<div class=\"chart\">\n"
        << "  <div class=\"lane\">\n"
        << "    <div class=\"lane-label\">Before</div>\n"
        << "    <div class=\"lane-track\" id=\"track-before\"></div>\n"
        << "  </div>\n"
        << "  <div class=\"lane\">\n"
        << "    <div class=\"lane-label\">After</div>\n"
        << "    <div class=\"lane-track\" id=\"track-after\"></div>\n"
        << "  </div>\n"
        << "</div>\n"
        << "<div class=\"axis\"><div class=\"axis-label\">time (µs)</div>"
        << "<div class=\"axis-line\"></div><div class=\"axis-tick\" id=\"tick-end\">0</div></div>\n"
        << "<script>\n"
        << "const beforeEvents = [" << before_events.str() << "];\n"
        << "const afterEvents = [" << after_events.str() << "];\n"
        << "function render(laneId, events) {\n"
        << "  const track = document.getElementById(laneId);\n"
        << "  if (!events.length) return 0;\n"
        << "  let maxEnd = 0;\n"
        << "  for (const e of events) { maxEnd = Math.max(maxEnd, e.start_us + e.dur_us); }\n"
        << "  const width = track.clientWidth || 900;\n"
        << "  const scale = width / maxEnd;\n"
        << "  for (const e of events) {\n"
        << "    const left = e.start_us * scale;\n"
        << "    const w = Math.max(2, e.dur_us * scale);\n"
        << "    const div = document.createElement('div');\n"
        << "    div.className = 'event ' + (laneId === 'track-before' ? 'before' : 'after') +\n"
        << "      (e.memcpy ? ' memcpy' : '');\n"
        << "    div.style.left = left + 'px';\n"
        << "    div.style.width = w + 'px';\n"
        << "    div.title = e.name + ' (' + e.op_type + ', ' + e.ep + ')' +\n"
        << "      '\\n' + e.start_us.toFixed(1) + '–' + (e.start_us + e.dur_us).toFixed(1) + ' µs';\n"
        << "    div.textContent = e.name;\n"
        << "    track.appendChild(div);\n"
        << "  }\n"
        << "  return maxEnd;\n"
        << "}\n"
        << "const mb = render('track-before', beforeEvents);\n"
        << "const ma = render('track-after', afterEvents);\n"
        << "const maxEnd = Math.max(mb || 0, ma || 0);\n"
        << "document.getElementById('tick-end').textContent = maxEnd.toFixed(0) + ' µs';\n"
        << "window.addEventListener('resize', () => {\n"
        << "  document.getElementById('track-before').innerHTML = '';\n"
        << "  document.getElementById('track-after').innerHTML = '';\n"
        << "  render('track-before', beforeEvents);\n"
        << "  render('track-after', afterEvents);\n"
        << "});\n"
        << "</script>\n"
        << "</body>\n"
        << "</html>\n";
    return oss.str();
}

DiffOptions parse_diff_cli(int argc, char** argv) {
    DiffOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: ortrace_diff <before.json> <after.json> [options]\n"
                         "\nOptions:\n"
                         "  --force     Diff even if model/ORT/EP differ\n"
                         "  --html <path>  Write self-contained HTML timeline diff\n"
                         "  --before-cv <percent>  Run-to-run CV (%) measured across repeated\n"
                         "                         before runs; warns if |delta| < max CV\n"
                         "  --after-cv <percent>   Run-to-run CV (%) measured across repeated\n"
                         "                         after runs\n"
                         "  (text table is printed to stdout by default)\n";
            std::exit(0);
        } else if (arg == "--force") {
            opts.force = true;
        } else if (arg == "--html") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for: " + arg);
            }
            opts.export_html = argv[++i];
        } else if (arg == "--before-cv" || arg == "--after-cv") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for: " + arg);
            }
            char* end = nullptr;
            const double value = std::strtod(argv[++i], &end);
            if (end == argv[i] || *end != '\0' || !std::isfinite(value) ||
                value < 0.0) {
                throw std::invalid_argument("Invalid non-negative percentage for " +
                                            arg + ": " + argv[i]);
            }
            if (arg == "--before-cv") {
                opts.has_before_cv = true;
                opts.before_cv = value;
            } else {
                opts.has_after_cv = true;
                opts.after_cv = value;
            }
        } else if (arg[0] != '-') {
            if (opts.before_path.empty()) {
                opts.before_path = arg;
            } else if (opts.after_path.empty()) {
                opts.after_path = arg;
            } else {
                throw std::invalid_argument("Unexpected argument: " + arg);
            }
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    if (opts.before_path.empty() || opts.after_path.empty()) {
        throw std::invalid_argument("Both before.json and after.json are required.");
    }
    return opts;
}

}  // namespace ortrace

int main(int argc, char** argv) {
    try {
        const ortrace::DiffOptions opts = ortrace::parse_diff_cli(argc, argv);

        const auto before = ortrace::load_report(opts.before_path);
        const auto after = ortrace::load_report(opts.after_path);

        ortrace::check_compatibility(before, after, opts.force);

        const auto b_bench = before["benchmark"];
        const auto a_bench = after["benchmark"];
        const auto b_lat = b_bench["latency_ms"];
        const auto a_lat = a_bench["latency_ms"];

        const double b_mean = jnum(b_lat, "mean", 0.0);
        const double a_mean = jnum(a_lat, "mean", 0.0);
        const double b_std = jnum(b_lat, "stddev", 0.0);
        const double a_std = jnum(a_lat, "stddev", 0.0);
        const int b_n = b_lat.contains("count") ? b_lat["count"].get<int>() : 0;
        const int a_n = a_lat.contains("count") ? a_lat["count"].get<int>() : 0;

        const double mean_delta = a_mean - b_mean;
        const double mean_pct = b_mean > 0.0 ? (mean_delta / b_mean) * 100.0 : 0.0;

        const double noise = diff_noise(sem(b_std, b_n), sem(a_std, a_n));
        const bool noise_exceeds = noise > 0.0 && std::abs(mean_delta) < noise;

        std::ostringstream text;
        text << std::fixed << std::setprecision(3);
        text << "ortrace diff\n";
        text << "  before: " << opts.before_path << "\n";
        text << "  after:  " << opts.after_path << "\n\n";
        text << "Metric            | Before   | After    | Delta    | %Change  | Note\n";
        text << "------------------|----------|----------|----------|----------|----------------------------------------\n";
        text << "mean (ms)         | " << std::setw(8) << fmt_ms(b_mean)
             << " | " << std::setw(8) << fmt_ms(a_mean)
             << " | " << std::setw(8) << fmt_ms(mean_delta)
             << " | " << std::setw(8) << fmt_pct(mean_pct);
        if (noise_exceeds) {
            text << " | RUN-TO-RUN NOISE EXCEEDS DELTA";
        }
        text << "\n";
        text << "p50 (ms)          | " << std::setw(8) << fmt_ms(jnum(b_lat, "p50", 0.0))
             << " | " << std::setw(8) << fmt_ms(jnum(a_lat, "p50", 0.0))
             << " | " << std::setw(8)
             << fmt_ms(jnum(a_lat, "p50", 0.0) - jnum(b_lat, "p50", 0.0)) << " |          | \n";
        text << "p95 (ms)          | " << std::setw(8) << fmt_ms(jnum(b_lat, "p95", 0.0))
             << " | " << std::setw(8) << fmt_ms(jnum(a_lat, "p95", 0.0))
             << " | " << std::setw(8)
             << fmt_ms(jnum(a_lat, "p95", 0.0) - jnum(b_lat, "p95", 0.0)) << " |          | \n";
        text << "p99 (ms)          | " << std::setw(8) << fmt_ms(jnum(b_lat, "p99", 0.0))
             << " | " << std::setw(8) << fmt_ms(jnum(a_lat, "p99", 0.0))
             << " | " << std::setw(8)
             << fmt_ms(jnum(a_lat, "p99", 0.0) - jnum(b_lat, "p99", 0.0)) << " |          | \n";
        text << "throughput (inf/s)| " << std::setw(8) << fmt_ms(jnum(b_bench, "throughput_ips", 0.0))
             << " | " << std::setw(8) << fmt_ms(jnum(a_bench, "throughput_ips", 0.0))
             << " | " << std::setw(8)
             << fmt_ms(jnum(a_bench, "throughput_ips", 0.0) -
                       jnum(b_bench, "throughput_ips", 0.0)) << " |          | \n";

        const bool has_cv = opts.has_before_cv || opts.has_after_cv;
        const double max_cv = std::max(opts.has_before_cv ? opts.before_cv : 0.0,
                                       opts.has_after_cv ? opts.after_cv : 0.0);
        if (has_cv) {
            text << "run-to-run CV (%) | ";
            if (opts.has_before_cv) {
                text << std::setw(8) << fmt_pct(opts.before_cv);
            } else {
                text << std::setw(8) << "n/a";
            }
            text << " | ";
            if (opts.has_after_cv) {
                text << std::setw(8) << fmt_pct(opts.after_cv);
            } else {
                text << std::setw(8) << "n/a";
            }
            text << " | " << std::setw(8) << "-" << " | " << std::setw(8) << "-"
                 << " | measured across repeated separate runs\n";
        }

        std::cout << text.str();
        if (has_cv && max_cv > 0.0 && std::abs(mean_pct) < max_cv) {
            std::cout << std::fixed << std::setprecision(2)
                      << "WARNING: mean delta " << fmt_pct(mean_pct)
                      << " is smaller than run-to-run variation (max CV "
                      << fmt_pct(max_cv)
                      << "); treat as within run-to-run noise.\n";
        }

        if (!opts.export_html.empty()) {
            const std::string html = ortrace::build_html_diff(before, after);
            const std::filesystem::path out_path(opts.export_html);
            if (out_path.has_parent_path()) {
                std::filesystem::create_directories(out_path.parent_path());
            }
            std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) {
                throw std::runtime_error("Failed to open HTML output: " +
                                         opts.export_html);
            }
            out << html;
            std::cout << "\nHTML timeline diff written to: " << opts.export_html << "\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
