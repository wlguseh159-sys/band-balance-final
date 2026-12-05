"""CLI end-to-end smoke test: synthetic stems -> training -> single-mix inference.

No Demucs, model downloads, physical microphone, or preexisting WAV required.
Use `python -m scripts.run_demo --out outputs/demo` from repository root.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .generate_demo_audio import generate_demo_audio

ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "band_balance_analyzer_v2.py"


def run_demo(out_dir: str | Path, quiet: bool = False) -> dict:
    out_dir = Path(out_dir).resolve()
    audio_dir = out_dir / "audio"
    paths = generate_demo_audio(audio_dir)
    model = out_dir / "templates.npz"
    target = out_dir / "target_v2.json"
    report_path = out_dir / "result.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"

    commands = [
        [sys.executable, str(ANALYZER),
         "--stems-dir", str(paths["stems_dir"]),
         "--baseline", str(paths["good"]),
         "--save-templates", str(model),
         "--save-target", str(target)],
        [sys.executable, str(ANALYZER),
         "--input", str(paths["bad"]),
         "--baseline", str(paths["good"]),
         "--templates", str(model),
         "--aligned", "--suggest", "--plot",
         "--save-report", str(report_path)],
    ]
    for index, command in enumerate(commands, start=1):
        if not quiet:
            print(f"\n[Step {index}/2] {command[1]} {' '.join(command[2:])}", flush=True)
        completed = subprocess.run(
            command, cwd=out_dir, env=env,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False,
        )
        if not quiet or completed.returncode != 0:
            print(completed.stdout)
            if completed.stderr:
                print(completed.stderr, file=sys.stderr)
        if completed.returncode != 0:
            raise RuntimeError(f"CLI step {index} failed (exit {completed.returncode})")

    plot = out_dir / "band_balance_plot.png"
    if not (model.is_file() and target.is_file() and report_path.is_file() and plot.is_file()):
        raise RuntimeError("Training or inference did not produce all expected artifacts")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("aligned"):
        raise AssertionError("Result is not marked as aligned comparison")
    detected = [r for r in report.get("nnls_results", []) if r.get("instrument") == "guitar"]
    if not detected:
        raise AssertionError(
            "Expected a guitar candidate in the synthetic +6 dB example, "
            f"but found: {report.get('nnls_results', [])}"
        )
    if not any(r.get("start_sec", 1e9) < 5 and r.get("end_sec", -1) > 2 for r in detected):
        raise AssertionError("No guitar candidate overlaps the known modified section")
    summary = {
        "status": "PASS",
        "expected_change": "guitar +6 dB, 2-5 s, synthetic aligned mix",
        "detected_guitar_episodes": len(detected),
        "template_file": str(model),
        "target_file": str(target),
        "report_file": str(report_path),
        "plot_file": str(plot),
    }
    (out_dir / "smoke_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not quiet:
        print("\n✅ Synthetic end-to-end CLI smoke test PASS")
        for key, value in summary.items():
            print(f"{key}: {value}")
    return summary


def main():
    p = argparse.ArgumentParser(description="End-to-end synthetic smoke test for Codex")
    p.add_argument("--out", default="outputs/demo", help="demo output root")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    run_demo(args.out, quiet=args.quiet)


if __name__ == "__main__":
    main()
