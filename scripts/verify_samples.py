"""Check the bundled audio through the two UI-facing analysis functions."""
import json
import math
from pathlib import Path

from scripts.analyze_timeline import analyze_timeline
from scripts.compare_recordings import compare_files

ROOT = Path(__file__).resolve().parents[1]


def compare(actual, expected, path):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{path} 필드 불일치")
        for key, value in expected.items():
            compare(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{path} 항목 수 불일치")
        for index, value in enumerate(expected):
            compare(actual[index], value, f"{path}[{index}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, abs_tol=0.02):
            raise ValueError(f"{path}: {actual} (기대값 {expected})")
    elif actual != expected:
        raise ValueError(f"{path}: {actual} (기대값 {expected})")


def main():
    reference = ROOT / "reference/reference_mix.wav"
    templates = ROOT / "reference/band_templates.npz"
    fingerprints = ROOT / "reference/band_fingerprints.json"
    samples = ROOT / "samples"

    def expected(name):
        return json.loads((samples / "expected" / name).read_text(encoding="utf-8"))

    for recording, whole, runs in [
        (reference, "reference_self.json", []),
        (samples / "broken_take.mp3", "whole_file.json", expected("timeline.json")),
    ]:
        summary = compare_files(reference, recording, templates, fingerprints)
        compare(summary, expected(whole), recording.name)
        result = analyze_timeline(reference, recording, templates)
        compare(result["runs"], runs, recording.name + ".runs")
        seconds = sum(run["end_s"] - run["start_s"] for run in result["runs"])
        print(f"{recording.name} 확인 완료 · {summary['decision']} · {len(runs)}구간 / {seconds}초")


if __name__ == "__main__":
    main()
