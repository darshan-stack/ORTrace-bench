#!/usr/bin/env python3
"""Check ortrace_diff prints run-to-run CV and warns when |delta| < max CV."""

from __future__ import annotations

import argparse
import json
import subprocess


def run_diff(diff: str, before: str, after: str, extra: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [diff, before, after, *extra], capture_output=True, text=True
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diff", required=True)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    args = parser.parse_args()

    b_mean = json.load(open(args.before))["benchmark"]["latency_ms"]["mean"]
    a_mean = json.load(open(args.after))["benchmark"]["latency_ms"]["mean"]
    delta_pct = abs((a_mean - b_mean) / b_mean * 100.0)

    high = round(delta_pct + 1.0, 2)
    low = round(max(delta_pct - 1.0, 0.0), 2)

    warned = run_diff(args.diff, args.before, args.after,
                      ["--before-cv", str(high), "--after-cv", str(high)])
    assert warned.returncode == 0, warned.stderr
    assert "run-to-run CV (%)" in warned.stdout, warned.stdout
    assert "WARNING:" in warned.stdout, warned.stdout
    assert "smaller than run-to-run variation" in warned.stdout, warned.stdout
    assert f"{high:.2f}%" in warned.stdout, warned.stdout

    quiet = run_diff(args.diff, args.before, args.after,
                     ["--before-cv", str(low), "--after-cv", str(low)])
    assert quiet.returncode == 0, quiet.stderr
    assert "run-to-run CV (%)" in quiet.stdout, quiet.stdout
    assert "WARNING:" not in quiet.stdout, quiet.stdout

    bad = run_diff(args.diff, args.before, args.after, ["--before-cv", "-1"])
    assert bad.returncode != 0, "negative CV must be rejected"

    print(f"OK: delta={delta_pct:.2f}% warned at CV={high:.2f}%, quiet at CV={low:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
