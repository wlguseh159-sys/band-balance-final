"""Compare the full level, five-band STFT profile, and NNLS on controlled remixes."""
import argparse
from dataclasses import replace
from html import escape
import json
from pathlib import Path

import numpy as np

from band_balance_analyzer_v2 import compute_band_energy, score_instruments
from band_balance_templates import SR, TemplateBank, load_mono

GAIN = 10 ** (6 / 20)
LABELS = {"bass": "베이스", "vocals": "보컬", "other": "기타 및 건반",
          "drums": "드럼", "low": "저역", "low_mid": "중저역", "mid": "중역",
          "high": "고역", "air": "초고역"}


def level_db(audio):
    return 10 * np.log10(max(float(np.mean(audio.astype(float) ** 2)), 1e-16))


def band_levels(audio):
    bands, _ = compute_band_energy(audio, SR)
    return {name: float(10 * np.log10(np.mean(10 ** (series.astype(float) / 10))))
            for name, series in bands.items()}


def compare_audio(audio, reference_level, reference_bands, fingerprints, bank):
    bands = band_levels(audio)
    deviation = {key: bands[key] - reference_bands[key] for key in bands}
    # A uniform recorder gain shifts every band equally and leaves the shape intact.
    values = np.array(list(deviation.values()))
    scores, _ = score_instruments(bands, fingerprints, reference=reference_bands)
    shape_change = np.max(np.abs(values - values.mean()))
    candidates = [k for k, v in scores.items() if abs(v) >= 0.65] if shape_change >= 1 else []
    f, times = bank.features_for_audio(audio, SR)
    result = bank.diagnose(f, times, 0, len(audio) / SR, aligned=False, anchor="drums")
    if not candidates:
        decision, selected = "STFT 후보 없음", None
    elif len(candidates) == 1:
        decision, selected = "STFT 단일 후보", candidates[0]
    elif result.get("instrument") in candidates:
        decision, selected = "NNLS로 후보 선택", result["instrument"]
    else:
        decision, selected = "판단 보류", None
    return {"rms_delta_db": round(float(level_db(audio) - reference_level), 3),
            "stft_delta_db": {k: round(v, 3) for k, v in deviation.items()},
            "similarity": {k: round(float(v), 3) for k, v in scores.items()},
            "candidates": candidates, "nnls": result, "decision": decision, "selected": selected}


def diagnostic_cases(stems):
    control = sum(stems.values())
    yield "원래 합주", [], control
    yield "전체 +6 dB", [], control * GAIN
    for name in stems:
        if name != "drums":
            yield LABELS.get(name, name) + " +6 dB", [name], control + (GAIN - 1) * stems[name]
    if {"bass", "vocals"} <= stems.keys():
        yield "베이스와 보컬 모두 +6 dB", ["bass", "vocals"], control + (GAIN - 1) * (stems["bass"] + stems["vocals"])


def matches_expected(row, truth):
    if len(truth) == 1:
        return row["selected"] == truth[0]
    if len(truth) > 1:
        return set(truth).issubset(row["candidates"]) and row["decision"] == "판단 보류"
    return not row["candidates"] and row["nnls"].get("instrument") is None


def render_report(rows):
    def name(key):
        return escape(LABELS.get(key, key))
    def names(keys):
        return ", ".join(name(k) for k in keys) or "없음"
    def numbers(series, unit):
        return "　".join(f"{name(k)} {v:+.2f}{unit}" for k, v in series.items())

    content = []
    for row in rows:
        n = row["nnls"]
        content.append(f"""<details><summary><strong>{escape(row['case'])}</strong>
<span>{len(row['candidates'])}개 후보 · {escape(row['decision'])} · {names([row['selected']] if row['selected'] else [])}</span>
<b>{'일치' if row['pass'] else '불일치'}</b></summary>
<dl><dt>실제 변경 악기</dt><dd>{names(row['expected'])}</dd>
<dt>전체 RMS 편차</dt><dd>{row['rms_delta_db']:+.2f} dB</dd>
<dt>STFT 대역별 편차</dt><dd>{numbers(row['stft_delta_db'], ' dB')}</dd>
<dt>대역 지문 유사도</dt><dd>{numbers(row['similarity'], '')}</dd>
<dt>STFT 후보 목록</dt><dd>{names(row['candidates'])}</dd>
<dt>NNLS 상대 변화</dt><dd>{numbers(n['relative_db'], ' dB')}</dd>
<dt>NNLS 단독 판정</dt><dd>{escape(n['status'])} · {names([n['instrument']] if n.get('instrument') else [])}
 · 근사 오차 {n['fit_residual']:.3f} (기준 {n['reference_residual']:.3f})</dd></dl></details>""")
    return """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>합주 후보 판정 실험</title>
<style>*{box-sizing:border-box}body{max-width:1000px;margin:50px auto;padding:0 24px;color:#193e38;background:#f8faf6;font:16px/1.65 system-ui,sans-serif}h1{font-size:clamp(27px,4vw,43px);line-height:1.2}p{max-width:84ch}details{padding:15px 0;border-bottom:1px solid #aabeb4}summary{cursor:pointer}summary span{margin:0 15px;color:#36564c}summary b{font-size:14px}dt{font-weight:700}dd{margin:2px 0 10px}small{color:#49635b}</style>
<h1>합주 후보 판정 실험</h1><p>같은 연주의 분리 트랙을 다시 합쳐 만든 통제 실험입니다. 각 항목을 열어 전체 볼륨, STFT, NNLS 결과를 확인하세요.</p>
<p>탐색 기준은 평균을 뺀 대역 변화 1 dB 이상, 대역 지문 코사인 유사도 절댓값 0.65 이상입니다. 단일 후보는 바로 표시하고 복수 후보는 전체 지문 NNLS의 1순위와 대조합니다. NNLS는 별도 점검을 위해 모든 사례에서 실행했습니다.</p>""" + "".join(content) + """<p><small>원래 합주와 전체 게인 변경에서는 개별 원인 없음이 정답입니다. 실제로 두 악기가 모두 변한 사례에서는 단일 악기 선택을 오판으로 집계합니다. 전곡 대표값 기준이며 시간 지연이나 실시간 성능은 측정하지 않았습니다.</small></p></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems-dir", type=Path, required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bank = TemplateBank.load(args.templates)
    if "drums" not in bank.names:
        parser.error("드럼 기준 템플릿이 필요합니다.")
    stems = {name: load_mono(str(args.stems_dir / (name + ".wav"))) for name in bank.names}
    if len({len(a) for a in stems.values()}) != 1:
        parser.error("시간 정렬된 같은 길이의 분리본이 필요합니다.")
    reference = sum(stems.values())
    f, times = bank.features_for_audio(reference, SR)
    bank = replace(bank, ref_features=f, ref_times=times, ref_duration=len(reference) / SR)
    fps = {k: band_levels(audio) for k, audio in stems.items() if k != "drums"}
    ref_level, ref_bands = level_db(reference), band_levels(reference)
    rows = []
    for case, truth, audio in diagnostic_cases(stems):
        row = compare_audio(audio, ref_level, ref_bands, fps, bank)
        row.update(case=case, expected=truth)
        row["pass"] = matches_expected(row, truth)
        rows.append(row)
        print(case, row["candidates"], row["decision"], row["selected"], row["pass"])
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "band_fingerprints.json").write_text(json.dumps(fps, indent=2), encoding="utf-8")
    (args.out / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "index.html").write_text(render_report(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
