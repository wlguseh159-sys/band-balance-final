"""Run the final report's 6 s / 10 s NNLS agreement check on a recording."""
import argparse
import json
import math
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from statistics import median

from band_balance_templates import SR, TemplateBank, load_mono
from scripts.check_candidates import level_db

ROOT = Path(__file__).resolve().parents[1]


def analyze_timeline(reference, recording, templates):
    """Return duration and listening candidates, with half-open start/end in seconds."""
    bank = TemplateBank.load(templates)
    if "drums" not in bank.names:
        raise ValueError("드럼을 포함한 템플릿이 필요합니다.")
    good, measured = (load_mono(path) for path in (reference, recording))
    if min(len(good), len(measured)) < SR or min(level_db(good), level_db(measured)) < -80:
        raise ValueError("비교할 수 있는 연주가 1초 이상 담긴 두 파일을 선택하세요.")
    features, times = bank.features_for_audio(good, SR)
    bank = replace(bank, ref_features=features, ref_times=times, ref_duration=len(good) / SR)
    features, times = bank.features_for_audio(measured, SR)
    duration = len(measured) / SR

    def scan_bins():
        # Each timestamp denotes [second, second+1). Both analysis windows must fit.
        for second in range(5, math.floor(duration - 5.5) + 1):
            center = second + 0.5
            narrow, wide = (bank.diagnose(features, times, center - width / 2,
                                          center + width / 2, aligned=False, anchor="drums")
                            for width in (6, 10))
            who = wide.get("instrument")
            if who and who == narrow.get("instrument") and wide["direction"] == narrow["direction"]:
                yield (who, wide["direction"]), second, wide["relative_db"][who]
            else:
                yield None, second, None

    runs = []
    for choice, bins in groupby(scan_bins(), key=lambda item: item[0]):
        group = list(bins)
        if choice and len(group) >= 5:
            runs.append({"start_s": group[0][1], "end_s": group[-1][1] + 1,
                         "instrument": choice[0], "direction": choice[1],
                         "median_10s_db": median(item[2] for item in group)})
    return {"duration_s": duration, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT / "reference/reference_mix.wav")
    parser.add_argument("--templates", type=Path, default=ROOT / "reference/band_templates.npz")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze_timeline(args.reference, args.recording, args.templates)
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
