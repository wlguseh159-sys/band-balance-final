"""합주실 사운드 밸런싱 분석기 v2 (1-mic inference / offline HTDemucs training).

신규:
  python band_balance_analyzer_v2.py --train-demucs good.wav --other-is-guitar \
      --save-templates templates.npz --save-target target_v2.json
  python band_balance_analyzer_v2.py --input bad.wav --target target_v2.json \
      --templates templates.npz --suggest --plot --save-report result.json
  # 이미 분리한 스템을 활용하는 경우
  python band_balance_analyzer_v2.py --stems-dir demucs_output/htdemucs/good \
      --baseline good.wav --other-is-guitar --save-templates templates.npz
  # 오직 Good/Bad가 같은 연주 구간에 시간 정렬되어 있을 때만 --aligned 추가

주의: 템플릿은 악기 음향 기여도 근사이며 원인 식별을 보장하지 않습니다.
      학습엔 Demucs 분리 스템, 추론엔 마이크 한 대의 혼합음만 사용합니다.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import librosa

from band_balance_templates import TemplateBank, train_template_bank, stems_in_directory, scan_aligned

# v2: legacy five-band anomaly detection + separately trained multi-template NNLS.
# Training/source separation is offline; analyzing an input track never invokes Demucs.
REFERENCE_VERSION = 2
BAND_N_FFT = 4096
BAND_HOP = 1024

# ---------------------------------------------------------------------------
# 1. 주파수 대역 정의 (밴드 악기 구성에 맞춰 필요시 수정)
# ---------------------------------------------------------------------------
BANDS = {
    "low":       (20,    250),    # 킥, 베이스 기본음
    "low_mid":   (250,   1000),   # 스네어 바디, 기타 저음역, 베이스 배음
    "mid":       (1000,  4000),   # 보컬 명료도, 기타/신스 핵심
    "high":      (4000,  10000),  # 심벌, 보컬 sibilance, 기타 어택
    "air":       (10000, 20000),  # 공기감, 심벌 잔향
}

# 대역별 기본 타겟(상대 dB, 0 = 기준). target_curve.json으로 오버라이드 가능.
DEFAULT_TARGET_DB = {
    "low": 0.0,
    "low_mid": -2.0,
    "mid": -3.0,
    "high": -6.0,
    "air": -9.0,
}

# 이 값(dB) 이상 타겟을 벗어나면 "충돌/불균형"으로 플래그
DEVIATION_THRESHOLD_DB = 4.0

# 대역 벡터 비교(악기 지문 매칭) 시 항상 같은 순서를 쓰기 위한 고정 순서
BAND_ORDER = list(BANDS.keys())


def load_reference(path):
    """
    타겟 커브 JSON을 읽어 (target_db, thresholds, drum_anchor)를 반환.
    - 새 형식: {"target": {...}, "thresholds": {...}, "drum_anchor": {...}}
    - 구 형식(평면): {"low": ..., "low_mid": ...}  -> thresholds, drum_anchor는 None
    """
    if path is None:
        return DEFAULT_TARGET_DB, None, None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format_version") != REFERENCE_VERSION:
        raise ValueError("이전 버전 타겟 JSON은 정규화 방식이 달라 호환되지 않습니다. "
                         "--baseline good.wav --save-target target_v2.json으로 다시 생성하세요.")
    if data.get("bands") != {k: list(v) for k, v in BANDS.items()}:
        raise ValueError("타겟 JSON의 주파수 대역 설정이 현재 코드와 다릅니다.")
    if data.get("band_n_fft") != BAND_N_FFT or data.get("band_hop") != BAND_HOP:
        raise ValueError("타겟 JSON의 STFT 설정이 현재 코드와 다릅니다.")
    target = {}
    if "target" in data:
        target.update(data["target"])
        return target, data.get("thresholds"), data.get("drum_anchor")
    target.update(data)
    return target, None, None


def save_reference(path, target_db, thresholds, drum_anchor=None):
    data = {
        "format_version": REFERENCE_VERSION,
        "normalization": "per_frame_centered_band_db",
        "band_n_fft": BAND_N_FFT,
        "band_hop": BAND_HOP,
        "bands": {k: list(v) for k, v in BANDS.items()},
        "target": target_db, "thresholds": thresholds,
    }
    if drum_anchor:
        data["drum_anchor"] = drum_anchor
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[타겟 커브·임계값{'·드럼 기준' if drum_anchor else ''} 저장] {path}")


def derive_target_from_baseline(path, window_sec=0.5, percentile=95.0, floor_db=3.0):
    """
    '밸런스가 괜찮았던' 기준 녹음에서
    (1) 대역별 상대 에너지(dB, 전체 평균 대비)의 중앙값 -> 타겟 커브
        (중앙값: 솔로·드럼필 같은 순간적 튐에 덜 흔들리게 함)
    (2) 대역별 |편차|의 percentile 값 -> 그 대역의 임계값
        (정상 연주에서도 그 대역이 원래 흔들리는 폭 밖으로 벗어난 것만 불균형으로 보기 위함.
         floor_db 미만으로는 내리지 않음)
    반환: (target_db, thresholds)
    """
    print(f"[baseline 로드] {path}")
    y, sr = librosa.load(path, sr=None, mono=True)
    band_energy, times = compute_band_energy(y, sr)
    frame_hop_sec = times[1] - times[0] if len(times) > 1 else 0.01

    smoothed = {b: smooth(v, window_sec, frame_hop_sec) for b, v in band_energy.items()}
    rel_energy, _ = normalize_to_overall(smoothed)

    # Exclude near-silence: spectral ratios around silence are meaningless.
    _, frame_level = normalize_to_overall(smoothed)
    valid = frame_level > (float(np.percentile(frame_level, 95)) - 40.0)
    if not valid.any():
        raise ValueError("기준 녹음에서 유효한 연주 구간을 찾지 못했습니다.")
    target_db = {}
    thresholds = {}
    for band, v in rel_energy.items():
        good = valid & np.isfinite(v)
        if good.sum() < max(5, int(0.05 * valid.sum())):
            print(f"  [제외] {band}: 유효 신호가 충분하지 않아 기준 대역에서 제외")
            continue
        target_db[band] = float(np.median(v[good]))
        dev = np.abs(v[good] - target_db[band])
        thresholds[band] = round(float(max(floor_db, np.percentile(dev, percentile))), 1)
    if not target_db:
        raise ValueError("기준 녹음의 모든 대역이 무효입니다.")

    print(f"[baseline 기반 타겟 커브 / 대역별 임계값 (|편차| {percentile:g}퍼센타일, 최소 {floor_db:g}dB)]")
    for band in target_db:
        print(f"    {band:<8s}: 타겟 {target_db[band]:+7.2f} dB   임계값 ±{thresholds[band]:.1f} dB")

    return target_db, thresholds


def build_fingerprint(path, window_sec=0.5):
    """
    악기 솔로 녹음 1개에서 대역별 상대 에너지(dB, 전체 평균 대비)의 중앙값을 뽑아
    "지문" 벡터로 반환. {band: value} 형태.
    """
    y, sr = librosa.load(path, sr=None, mono=True)
    band_energy, times = compute_band_energy(y, sr)
    frame_hop_sec = times[1] - times[0] if len(times) > 1 else 0.01
    smoothed = {b: smooth(v, window_sec, frame_hop_sec) for b, v in band_energy.items()}
    rel_energy, _ = normalize_to_overall(smoothed)
    return {band: float(np.nanmedian(rel_energy[band])) for band in rel_energy
            if np.isfinite(rel_energy[band]).sum() >= 5}


def parse_name_path_specs(spec_str):
    """'name1=path1,name2=path2' 형태 문자열을 {name: path} 딕셔너리로 파싱"""
    specs = {}
    for pair in spec_str.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"형식 오류: '{pair}' (name=path 형태여야 함)")
        name, path = pair.split("=", 1)
        specs[name.strip()] = path.strip()
    return specs


def build_fingerprints(specs, window_sec=0.5):
    fingerprints = {}
    for name, path in specs.items():
        print(f"[지문 생성] {name}: {path}")
        fingerprints[name] = build_fingerprint(path, window_sec=window_sec)
    return fingerprints


def print_fingerprints(fingerprints):
    print("\n[악기 지문 (대역별 상대 에너지, dB)]")
    for name, vec in fingerprints.items():
        band_str = ", ".join(f"{b}:{vec.get(b, 0.0):+.1f}" for b in BAND_ORDER)
        print(f"    {name:<10s}: {band_str}")


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def score_instruments(segment_vector, fingerprints, reference=None):
    """
    segment_vector: {band: value} - 플래그된 구간의 대역별 평균 에너지(dB)
    fingerprints: {instrument_name: {band: value}}
    reference: {band: value} - 공통 기준 곡선(baseline 타겟 커브). 없으면 지문들의 평균 사용.

    음악은 대부분 저역이 높고 고역이 낮은 같은 기울기를 가져서, 그대로 비교하면
    모든 악기가 서로 비슷해 보임. 그래서 (1) 대역 평균을 빼 전체 레벨을 없애고
    (2) 공통 기준 곡선을 빼서 '평균 믹스 대비 어느 쪽으로 치우쳤는가'(편차 방향)만
    비교함. 어떤 악기가 커지면 믹스가 그 악기의 지문 쪽으로 움직이기 때문.

    반환: (scores, dirs)
      scores[name] : 부호 있는 코사인 유사도. +면 그 악기가 과다, -면 부족한 쪽의 변화
      dirs[name]   : 그 악기 지문의 편차 방향 벡터(BAND_ORDER 순서)
    """
    if not fingerprints:
        return {}, {}

    def centered(d):
        v = np.array([d.get(b, 0.0) for b in BAND_ORDER], dtype=float)
        return v - v.mean()

    seg = centered(segment_vector)
    fps = {name: centered(fp) for name, fp in fingerprints.items()}
    ref = centered(reference) if reference else np.mean(list(fps.values()), axis=0)

    seg_dir = seg - ref
    scores, dirs = {}, {}
    for name, fv in fps.items():
        d = fv - ref
        scores[name] = cosine_similarity(seg_dir, d)
        dirs[name] = d
    return scores, dirs


def guess_instrument(segment_vector, fingerprints, reference=None):
    """부호와 상관없이 |유사도|가 가장 큰 악기와 그 (부호 있는) 점수를 반환."""
    scores, _ = score_instruments(segment_vector, fingerprints, reference)
    if not scores:
        return None, None
    best = max(scores, key=lambda k: abs(scores[k]))
    return best, scores[best]


def compute_band_energy(y, sr, n_fft=BAND_N_FFT, hop_length=BAND_HOP):
    """Time-resolved band-mean POWER in dB; per-bin mean, not total band SPL.

    Frequencies above Nyquist are omitted rather than fabricated (e.g., air
    at 16 kHz input sample rate). Always train / analyze at matched sample rates.
    """
    if y.size == 0:
        raise ValueError("빈 오디오를 분석할 수 없습니다.")
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    nyquist = sr / 2
    band_energy = {}
    for name, (lo, hi) in BANDS.items():
        if lo >= nyquist:
            continue
        idx = (freqs >= lo) & (freqs < min(hi, nyquist))
        if not idx.any():
            continue
        band_power = S[idx].mean(axis=0)
        band_energy[name] = librosa.power_to_db(
            np.maximum(band_power, 1e-16), ref=1.0, amin=1e-16, top_db=None)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr,
                                  hop_length=hop_length)
    return band_energy, times


def smooth(x, window_sec, frame_hop_sec):
    """Edge-safe median smoother. Short transients do not widen into false events."""
    x = np.asarray(x, dtype=float)
    if x.size <= 1:
        return x.copy()
    win = max(1, int(round(window_sec / frame_hop_sec)))
    win = min(win, max(1, x.size))
    if win % 2 == 0:
        win = max(1, win - 1)
    if win <= 1:
        return x.copy()
    from scipy.ndimage import median_filter
    return median_filter(x, size=win, mode="nearest")


def normalize_to_overall(band_energy):
    """Remove common volume change in each frame (shape of 5-band spectrum).

    Returned second value is a TIME SERIES, not a single global scalar as in v1.
    This is NOT a measured acoustic SPL and cannot identify instrument volume alone.
    """
    names = list(band_energy)
    if not names:
        raise ValueError("계산 가능한 주파수 대역이 없습니다.")
    m = np.stack([band_energy[name] for name in names]).astype(float)
    # Very quiet bands contain numerical/noise-floor values. They must not
    # affect frame-level gain normalization nor trigger false high-band events.
    present = m >= (np.max(m, axis=0, keepdims=True) - 60.0)
    common = np.sum(np.where(present, m, 0.0), axis=0) / np.maximum(present.sum(axis=0), 1)
    relative = np.where(present, m - common[None, :], np.nan)
    return {name: relative[i] for i, name in enumerate(names)}, common


def detect_imbalance(band_energy_rel, times, target_db,
                      threshold_db=DEVIATION_THRESHOLD_DB, min_duration_sec=0.3,
                      fingerprints=None, reference_db=None, valid_frames=None,
                      time_reference=None):
    """
    타겟 커브 대비 편차가 임계값을 넘는 구간(대역별) 탐지. threshold_db는 숫자(전역) 또는 {band: dB}.
    min_duration_sec보다 짧게 지속되는 구간(드럼 히트 등 순간적 트랜지언트)은
    "일시적 다이내믹"으로 보고 무시함 — 지속적인 밸런스 문제만 플래그하기 위함.
    fingerprints가 주어지면, 플래그된 구간의 전체 대역 프로파일을 각 악기 지문과
    비교해 가장 유사한 악기를 함께 추정함.
    반환: [{band, start_t, end_t, mean_deviation, likely_instrument, similarity}]
    """
    frame_hop_sec = times[1] - times[0] if len(times) > 1 else 0.01
    min_duration_frames = max(1, int(round(min_duration_sec / frame_hop_sec)))

    events = []
    for band, series in band_energy_rel.items():
        if band not in target_db:
            continue  # no valid Good reference for this band
        target = (time_reference[band] if time_reference is not None and band in time_reference
                  else target_db[band])
        deviation = series - target
        thr = threshold_db.get(band, DEVIATION_THRESHOLD_DB) if isinstance(threshold_db, dict) else threshold_db
        over = np.abs(deviation) >= thr
        if valid_frames is not None:
            over = over & valid_frames

        # 연속 구간 묶기
        idx = np.where(over)[0]
        if len(idx) == 0:
            continue
        splits = np.where(np.diff(idx) > 1)[0] + 1
        groups = np.split(idx, splits)

        for g in groups:
            if len(g) < min_duration_frames:  # 순간적 트랜지언트는 무시
                continue
            start_t, end_t = times[g[0]], times[g[-1]]
            mean_dev = float(np.mean(deviation[g]))
            direction = "과다(마스킹 위험)" if mean_dev > 0 else "부족(묻힘)"

            # 이 구간의 전체 대역 프로파일(대역별 평균) -> 악기 지문과 비교
            segment_vector = {b: float(np.nanmean(band_energy_rel[b][g]))
                              for b in BAND_ORDER if b in band_energy_rel
                              and np.isfinite(band_energy_rel[b][g]).any()}
            scores, dirs = score_instruments(segment_vector, fingerprints, reference_db)
            if scores:
                ranked = sorted(scores, key=lambda k: abs(scores[k]), reverse=True)
                best = ranked[0]
                gap = abs(scores[best]) - (abs(scores[ranked[1]]) if len(ranked) > 1 else 0)
                if abs(scores[best]) >= 0.80 and gap >= 0.15:
                    likely_instrument = best
                    similarity = scores[best]
                    band_dir = float(dirs[best][BAND_ORDER.index(band)])
                else:
                    likely_instrument, similarity, band_dir = None, None, None
            else:
                likely_instrument, similarity, band_dir = None, None, None

            events.append({
                "band": band,
                "start_sec": round(float(start_t), 2),
                "end_sec": round(float(end_t), 2),
                "mean_deviation_db": round(mean_dev, 2),
                "diagnosis": direction,
                "likely_instrument": likely_instrument,
                "similarity": round(similarity, 2) if similarity is not None else None,
                "instrument_scores": {k: round(v, 2) for k, v in scores.items()},
                "instrument_band_dir": round(band_dir, 2) if band_dir is not None else None,
            })
    events.sort(key=lambda e: e["start_sec"])
    return events


BAND_KOR = {"low": "저역", "low_mid": "중저역", "mid": "중역", "high": "고역", "air": "초고역"}


def fmt_range(band):
    lo, hi = BANDS[band]
    f = lambda x: f"{x / 1000:g}kHz" if x >= 1000 else f"{x:g}Hz"
    return f"{f(lo)}~{f(hi)}"


def merge_into_episodes(events, gap_sec=0.5):
    """같은 시간대에 여러 대역에서 따로 잡힌 이벤트를 하나의 '구간'으로 묶음."""
    episodes = []
    for e in sorted(events, key=lambda x: x["start_sec"]):
        if episodes and e["start_sec"] <= episodes[-1]["end"] + gap_sec:
            episodes[-1]["events"].append(e)
            episodes[-1]["end"] = max(episodes[-1]["end"], e["end_sec"])
        else:
            episodes.append({"start": e["start_sec"], "end": e["end_sec"], "events": [e]})
    return episodes


def _gain_range(dev_db):
    """편차 크기에서 '먼저 이 정도 조절해보라'는 범위를 정함 (휴리스틱, 재측정으로 보정)."""
    d = abs(dev_db)
    hi = min(6, max(2, round(d)))
    lo = max(1, min(hi - 1, round(d * 0.5)))
    return lo, hi


def build_suggestions(events, ambiguity_gap=0.15, anchor=None):
    """
    1단계(규칙 기반) 교정 제안 생성.
    - 같은 시간대의 이벤트는 구간으로 묶고, 대역별로 가장 큰 편차만 남김
    - 추정 악기와 방향(과다/부족)이 모순되지 않을 때만 악기를 지목하고, 아니면 대역 단위 제안으로 낮춤
    - 여러 대역이 그 악기 지문 방향으로 함께 움직였으면(|유사도|>=0.7) 볼륨, 한 대역만이면 EQ를 제안
    - '악기 A 과다'와 '악기 B 부족'은 상대 균형만 보면 구분이 안 되므로, 점수 차가 작으면 대안으로 함께 제시
    - anchor(예: "drums")를 주면 그 악기는 고정된 기준으로 보고, 조절 대상을 나머지 악기로 바꿔서 제안
      (기준 악기가 과다 -> 가장 묻힌 다른 악기를 올리기, 기준 악기가 부족 -> 가장 튀는 다른 악기를 낮추기)
    """
    out = []
    for ep in merge_into_episodes(events):
        by_band = {}
        for e in ep["events"]:
            b = e["band"]
            if b not in by_band or abs(e["mean_deviation_db"]) > abs(by_band[b]["mean_deviation_db"]):
                by_band[b] = e
        lead = max(by_band.values(), key=lambda e: abs(e["mean_deviation_db"]))
        dev = lead["mean_deviation_db"]
        over = dev > 0
        lo, hi = _gain_range(dev)

        head = (f"[{ep['start']:.1f}s~{ep['end']:.1f}s] "
                f"{BAND_KOR[lead['band']]}({fmt_range(lead['band'])}) {dev:+.1f}dB "
                f"{'과다' if over else '부족'}")
        others_txt = [f"{BAND_KOR[b]} {e['mean_deviation_db']:+.1f}dB"
                      for b, e in by_band.items() if e is not lead]
        if others_txt:
            head += " (함께: " + ", ".join(others_txt) + ")"

        inst = lead.get("likely_instrument")
        sc = lead.get("similarity")
        bdir = lead.get("instrument_band_dir")
        scores = lead.get("instrument_scores") or {}
        consistent = (inst is not None and sc is not None and bdir not in (None, 0)
                      and ((sc * bdir) > 0) == over)

        if not consistent:
            action = (f"원인 악기 특정 불가 → {BAND_KOR[lead['band']]} 편차 재확인, "
                      "구간을 반복 연주하며 악기 하나씩 조절해 원인을 확인")
            confidence = "낮음"

        elif anchor and inst == anchor and len(scores) > 1:
            # 기준 악기는 조절하지 않고, 나머지 악기를 기준에 맞춤
            want_raise = sc > 0          # 기준 악기가 과다 -> 다른 악기를 올려야 균형이 맞음
            verb = "올리기" if want_raise else "낮추기"
            aligned = {k: (-v if want_raise else v) for k, v in scores.items() if k != anchor}
            ranked = sorted(aligned.items(), key=lambda kv: kv[1], reverse=True)
            cand, a = ranked[0]
            if a >= 0.3:
                action = f"{cand} 볼륨을 약 {lo}~{hi}dB {verb}  ({anchor}은(는) 기준으로 고정)"
                if len(ranked) > 1 and ranked[1][1] >= 0.3 and a - ranked[1][1] < ambiguity_gap:
                    action += f"  또는 {ranked[1][0]} 볼륨을 약 {lo}~{hi}dB {verb}"
                confidence = "높음" if a >= 0.7 else "보통" if a >= 0.5 else "낮음"
            else:
                action = (f"{anchor}은(는) 기준으로 고정하고 나머지 악기를 약 {lo}~{hi}dB {verb} "
                          f"(어느 악기인지는 불명확)")
                confidence = "낮음"
                cand = None
            if confidence == "낮음" and cand:
                action = f"{cand}일 가능성이 있으나 불확실 -> " + action

        else:
            verb = "낮추기" if sc > 0 else "올리기"
            a = abs(sc)
            # EQ는 '그 악기가 이 대역에 평균 믹스보다 많이 가진 경우(bdir>0)'이고 한 대역만 튈 때만.
            # 그 외(여러 대역이 함께 움직이거나, 그 악기가 이 대역에 원래 적은 경우)는 볼륨으로 해결.
            use_eq = bdir > 0 and (len(by_band) < 2 or a < 0.7)
            if use_eq:
                action = (f"{inst}의 {fmt_range(lead['band'])} 대역을 약 {lo}~{hi}dB {verb} "
                          f"(EQ 또는 톤 조절)")
            else:
                action = f"{inst} 볼륨을 약 {lo}~{hi}dB {verb}"
            ranked = sorted(((k, v) for k, v in scores.items() if k != anchor),
                            key=lambda kv: abs(kv[1]), reverse=True)
            if len(ranked) > 1 and abs(ranked[0][1]) - abs(ranked[1][1]) < ambiguity_gap:
                alt_name, alt_sc = ranked[1]
                alt_verb = "낮추기" if alt_sc > 0 else "올리기"
                action += f"  또는 {alt_name} 볼륨을 약 {lo}~{hi}dB {alt_verb} (상대 균형만으로는 구분 불가)"
            confidence = "높음" if a >= 0.7 else "보통" if a >= 0.5 else "낮음"
            if confidence == "낮음":
                action = f"{inst}일 가능성이 있으나 불확실 -> " + action

        out.append({
            "start_sec": ep["start"], "end_sec": ep["end"],
            "text": f"{head}\n      -> {action}  [확신: {confidence}]",
            "confidence": confidence,
        })
    return out


def print_suggestions(suggestions, anchor=None):
    if not suggestions:
        print("\n[교정 제안] 제안할 항목이 없습니다.")
        return
    tag = f", 기준 악기: {anchor}" if anchor else ""
    print(f"\n[교정 제안 (규칙 기반 1단계{tag})] 총 {len(suggestions)}건")
    for sgg in suggestions:
        print("  " + sgg["text"])
    print("\n  ※ 규칙기반 지문 점수/확신은 통계적으로 검증된 정확도나 확률이 아닙니다.")
    print("  ※ 조절량은 임의의 시도 범위입니다. 작은 변경부터 재녹음하여 효과를 검증하세요.")


# ---------------------------------------------------------------------------
# 드럼 기준(anchor): 드럼 타격 레벨 vs 나머지(지속음) 레벨
#   - HPSS로 타악기(퍼커시브) / 지속음(하모닉) 성분을 분리
#   - 드럼 타격 레벨 = 타격 직후 퍼커시브 성분 피크의 상위 25% 지점(킥·스네어 중심의 큰 타격)
#   - 나머지 레벨   = 하모닉 성분 RMS의 중앙값
#   - 드럼 대비 균형 = 나머지 - 드럼. 마이크 게인이 달라도 변하지 않는 값이라
#     '전체가 같이 커졌는지'와 '나머지만 커졌는지'를 가를 수 있음.
# ---------------------------------------------------------------------------
DRUM_SR = 22050
DRUM_HOP = 512


def _rms_db(x, frame_length=2048, hop_length=DRUM_HOP):
    rms = librosa.feature.rms(y=x, frame_length=frame_length, hop_length=hop_length)[0]
    return 20.0 * np.log10(rms + 1e-10)


def extract_drum_series(path):
    y, sr = librosa.load(path, sr=DRUM_SR, mono=True)
    return drum_series_from_audio(y)


def drum_series_from_audio(y):
    sr = DRUM_SR
    y_h, y_p = librosa.effects.hpss(y, margin=2.0)
    all_db, h_db, p_db = _rms_db(y), _rms_db(y_h), _rms_db(y_p)
    n = min(len(all_db), len(h_db), len(p_db))
    all_db, h_db, p_db = all_db[:n], h_db[:n], p_db[:n]
    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=DRUM_HOP)
    active = all_db > (all_db.max() - 60.0)  # 무음 구간 제외

    onsets = librosa.onset.onset_detect(y=y_p, sr=sr, hop_length=DRUM_HOP, units="frames")
    span = max(1, int(round(0.08 * sr / DRUM_HOP)))
    hit_t, hit_db = [], []
    for f in onsets:
        if f >= n or not active[f]:
            continue
        hit_t.append(times[f])
        hit_db.append(float(p_db[f:f + span + 1].max()))
    return {"times": times, "h_db": h_db, "active": active,
            "hit_t": np.array(hit_t), "hit_db": np.array(hit_db), "duration": len(y) / sr}


def _window_stats(series, t0, t1, min_hits=3):
    hm = (series["hit_t"] >= t0) & (series["hit_t"] < t1)
    fm = (series["times"] >= t0) & (series["times"] < t1) & series["active"]
    if hm.sum() < min_hits or fm.sum() < 5:
        return None
    hit = float(np.percentile(series["hit_db"][hm], 75))
    rest = float(np.median(series["h_db"][fm]))
    return {"hit_db": hit, "rest_db": rest, "ratio_db": rest - hit}


def _drum_summary(series, window_sec, hop_sec):
    g = _window_stats(series, 0.0, series["duration"] + 1.0)
    if g is None:
        return None
    wins = []
    t = 0.0
    while t + window_sec <= series["duration"] + 1e-9:
        st = _window_stats(series, t, t + window_sec)
        if st:
            wins.append((t, t + window_sec, st))
        t += hop_sec
    ratio = float(np.median([w[2]["ratio_db"] for w in wins])) if len(wins) >= 3 else g["ratio_db"]
    return {"hit_db": g["hit_db"], "rest_db": g["rest_db"], "ratio_db": ratio, "wins": wins,
            "n_hits": int(len(series["hit_db"])), "duration": series["duration"]}


def derive_drum_anchor(path, window_sec=8.0, hop_sec=4.0, floor_db=3.0, percentile=95.0):
    """baseline 녹음에서 드럼 타격 레벨, 드럼 대비 균형, 그 균형의 정상 흔들림 폭(임계값)을 구함."""
    print(f"[드럼 기준 학습] {path}")
    series = extract_drum_series(path)
    summ = _drum_summary(series, window_sec, hop_sec)
    if summ is None:
        print("  [경고] 드럼 타격이 너무 적거나 무음이라 드럼 기준을 만들 수 없습니다.")
        return None
    ratios = np.array([w[2]["ratio_db"] for w in summ["wins"]])
    thr = floor_db
    if len(ratios) >= 3:
        thr = max(floor_db, float(np.percentile(np.abs(ratios - summ["ratio_db"]), percentile)))
    anchor = {
        "hit_db": round(summ["hit_db"], 1), "rest_db": round(summ["rest_db"], 1),
        "ratio_db": round(summ["ratio_db"], 1), "n_hits": summ["n_hits"],
        "hits_per_min": round(summ["n_hits"] / (summ["duration"] / 60.0), 1),
        "ratio_threshold_db": round(thr, 1), "window_sec": window_sec, "hop_sec": hop_sec,
    }
    print(f"  드럼 타격 레벨 {anchor['hit_db']:+.1f} dB / 나머지(지속음) {anchor['rest_db']:+.1f} dB / "
          f"나머지-드럼 {anchor['ratio_db']:+.1f} dB")
    print(f"  타격 {anchor['n_hits']}회 ({anchor['hits_per_min']}회/분), 균형 임계값 ±{anchor['ratio_threshold_db']} dB")
    return anchor


def _interpret_drum_anchor(d_hit, d_ratio, thr):
    if abs(d_ratio) < thr and abs(d_hit) < thr:
        return "기준 녹음과 음량·드럼 대비 균형이 비슷합니다."
    if abs(d_ratio) < thr:
        word = "커졌" if d_hit > 0 else "작아졌"
        return (f"드럼 대비 균형은 유지되고 합주 전체 음량이 {abs(d_hit):.1f}dB {word}습니다 "
                f"(마이크·게인이 같을 때만 의미가 있습니다).")
    lo, hi = _gain_range(d_ratio)
    if d_ratio > 0:
        return (f"드럼에 비해 나머지 악기가 {d_ratio:.1f}dB 큽니다 -> 드럼을 기준으로 나머지를 약 {lo}~{hi}dB 낮추세요 "
                f"(드럼이 약해졌는지도 확인).")
    return (f"드럼에 비해 나머지 악기가 {abs(d_ratio):.1f}dB 작습니다 -> 나머지를 약 {lo}~{hi}dB 올리세요 "
            f"(드럼이 세게 연주됐는지도 확인).")


def compare_drum_anchor(path, ref):
    """비교 녹음의 드럼 타격 레벨·드럼 대비 균형을 baseline 기준과 비교해 출력."""
    print(f"\n[드럼 기준(anchor) 분석] {path}")
    series = extract_drum_series(path)
    summ = _drum_summary(series, ref.get("window_sec", 8.0), ref.get("hop_sec", 4.0))
    if summ is None:
        print("  [경고] 드럼 타격이 너무 적거나 무음이라 분석할 수 없습니다.")
        return []
    thr = ref.get("ratio_threshold_db", 3.0)
    d_hit = summ["hit_db"] - ref["hit_db"]
    d_ratio = summ["ratio_db"] - ref["ratio_db"]
    print(f"  드럼 타격 레벨      : 기준 {ref['hit_db']:+.1f} dB -> 이번 {summ['hit_db']:+.1f} dB  (Δ {d_hit:+.1f})")
    print(f"  나머지 - 드럼 균형  : 기준 {ref['ratio_db']:+.1f} dB -> 이번 {summ['ratio_db']:+.1f} dB  (Δ {d_ratio:+.1f})")
    print(f"  해석: {_interpret_drum_anchor(d_hit, d_ratio, thr)}")

    segs = []
    for t0, t1, st in summ["wins"]:
        delta = st["ratio_db"] - ref["ratio_db"]
        if abs(delta) < thr:
            continue
        if segs and t0 <= segs[-1]["end"] + 1e-6 and (delta > 0) == (segs[-1]["deltas"][-1] > 0):
            segs[-1]["end"] = t1
            segs[-1]["deltas"].append(delta)
        else:
            segs.append({"start": t0, "end": t1, "deltas": [delta]})
    if segs:
        print(f"  [구간별] 드럼 대비 균형이 기준과 다른 구간 (±{thr:g}dB 이상)")
        for sg in segs:
            m = float(np.mean(sg["deltas"]))
            lo, hi = _gain_range(m)
            what = (f"나머지 악기가 드럼보다 {m:+.1f}dB 큼 -> 나머지를 약 {lo}~{hi}dB 낮추기" if m > 0 else
                    f"나머지 악기가 드럼보다 {abs(m):.1f}dB 작음 -> 나머지를 약 {lo}~{hi}dB 올리기")
            print(f"    {sg['start']:6.1f}s ~ {sg['end']:6.1f}s | {what}")
    else:
        print("  [구간별] 기준과 다른 구간이 없습니다.")
    print("  ※ 드럼 타격 레벨의 절대 비교는 baseline과 같은 마이크 위치·게인일 때만 의미가 있습니다.")
    return segs


def print_report(events, threshold_label=None):
    if not events:
        print("\n[결과] 임계값을 넘는 대역 불균형이 탐지되지 않았습니다.")
        return
    print(f"\n[타임라인 리포트] 총 {len(events)}건의 불균형 구간 탐지 ({threshold_label})\n")
    band_kor = {"low": "저역", "low_mid": "중저역", "mid": "중역", "high": "고역", "air": "초고역"}
    for e in events:
        line = (f"  {e['start_sec']:>6.2f}s ~ {e['end_sec']:>6.2f}s | "
                f"{band_kor.get(e['band'], e['band']):>4s} | "
                f"{e['diagnosis']:<14s} | 편차 {e['mean_deviation_db']:+.1f} dB")
        if e.get("likely_instrument"):
            line += f" | 추정 악기: {e['likely_instrument']} (유사도 {e['similarity']:+.2f})"
        print(line)


def plot_bands(band_energy_rel, times, target_db, events, out_path="band_balance_plot.png",
               model_results=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    for band, series in band_energy_rel.items():
        ax.plot(times, series, label=band)
        if band in target_db:
            ax.axhline(target_db[band], linestyle="--", alpha=0.3)

    for e in events:
        ax.axvspan(e["start_sec"], e["end_sec"], color="red", alpha=0.08)
    if model_results:
        for e in model_results:
            if e.get('instrument'):
                ax.axvspan(e['start_sec'], e['end_sec'], color="orange", alpha=0.08)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Relative Energy (dB, vs overall mean)")
    ax.set_title("Band balance (red: band alarms, orange: tentative template attribution)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\n[그래프 저장] {out_path}")


def analyze_drum_intro(path, intro_sec, bank=None):
    """Calibrate on isolated drums, then measure only the ensemble section."""
    if not np.isfinite(intro_sec) or intro_sec <= 0:
        raise ValueError("드럼 단독 구간의 길이는 양수여야 합니다.")
    y, sr = librosa.load(path, sr=None, mono=True)
    split = round(intro_sec * sr)
    if split >= len(y) or split < 2048 or len(y) - split < 2048:
        raise ValueError("드럼 단독 구간과 합주 구간이 모두 필요합니다.")
    def drum_stats(audio):
        signal = librosa.resample(audio, orig_sr=sr, target_sr=DRUM_SR)
        series = drum_series_from_audio(signal)
        return _window_stats(series, 0, series["duration"] + 1)

    solo = drum_stats(y[:split])
    if solo is None:
        raise ValueError("드럼 단독 구간에서 유효한 타격을 3회 이상 녹음하세요.")
    ensemble = y[split:]
    mix = drum_stats(ensemble)
    report = {"input": path, "drum_intro_sec": intro_sec,
              "solo_hit_db": round(solo["hit_db"], 2),
              "ensemble_sustain_minus_solo_hit_db":
                  round(mix["rest_db"] - solo["hit_db"], 2) if mix else None,
              "windows": []}
    if bank is None:
        report["status"] = "악기별 피드백 보류: 이 밴드의 정상 합주로 학습한 템플릿이 필요합니다."
        return report
    if "drums" not in bank.names:
        raise ValueError("드럼 기준 비교에는 drums가 포함된 템플릿이 필요합니다.")
    ref, ref_error = bank.fit(bank.ref_features.mean(axis=1))
    features, _ = bank.features_for_audio(y[:split], sr)
    anchor, solo_error = bank.fit(features.mean(axis=1))
    if (max(ref_error, solo_error) > 0.45 or ref["drums"] <= sum(ref.values()) * 0.01
            or anchor["drums"] <= sum(anchor.values()) * 0.5):
        report["status"] = "판단 보류: 기준 합주 또는 단독 드럼을 템플릿으로 설명하기 어렵습니다."
        return report
    report["status"] = "드럼 단독 연주 세기를 기준으로 한 악기별 잠정 피드백"
    for start in range(0, len(ensemble), 4 * sr):
        audio = ensemble[start:start + 4 * sr]
        if len(audio) < sr:
            if not report["windows"]:
                report["status"] = "판단 보류: 합주 구간을 1초 이상 녹음하세요."
            break
        features, _ = bank.features_for_audio(audio, sr)
        current, error = bank.fit(features.mean(axis=1))
        window = {"start_sec": round(intro_sec + start / sr, 2),
                  "end_sec": round(intro_sec + (start + len(audio)) / sr, 2),
                  "feedback": {}}
        for name in bank.names:
            if name == "drums":
                continue
            feedback = {"status": "판단 보류"}
            if (error <= 0.45 and current["drums"] >= anchor["drums"] * 0.25
                    and ref[name] > sum(ref.values()) * 0.01
                    and current[name] > max(sum(current.values()) * 0.01, 2 * anchor[name])):
                ratio = (current[name] / anchor["drums"]) / (ref[name] / ref["drums"])
                delta = float(20 * np.log10(ratio))
                feedback = {"relative_db": round(delta, 2),
                            "status": "유지" if abs(delta) < 3 else
                                      ("줄여서 비교" if delta > 0 else "연주 중이면 올려서 비교")}
            window["feedback"][name] = feedback
        report["windows"].append(window)
    return report


def main():
    parser = argparse.ArgumentParser(description="합주 녹음 대역별 밸런스 분석기")
    parser.add_argument("--input", default=None,
                         help="분석할 wav/mp3 파일 경로. --baseline과 --save-target만 쓰고 --input을 생략하면 "
                              "타겟 커브 산출만 하고 종료")
    parser.add_argument("--target", default=None, help="타겟 커브 JSON 경로 (생략 시 기본값 사용)")
    parser.add_argument("--baseline", default=None,
                         help="밸런스가 괜찮았던 기준 녹음 파일. 지정하면 이 파일에서 타겟 커브를 자동 산출하고 "
                              "--target은 무시됨")
    parser.add_argument("--save-target", default=None,
                         help="--baseline으로 산출한 타겟 커브를 이 경로에 JSON으로 저장")
    parser.add_argument("--window", type=float, default=0.5, help="스무딩 윈도우(초), 기본 0.5")
    parser.add_argument("--threshold", type=float, default=None,
                         help="모든 대역에 공통으로 쓸 임계값(dB). 지정하면 baseline에서 구한 대역별 임계값보다 우선")
    parser.add_argument("--threshold-percentile", type=float, default=95.0,
                         help="baseline에서 대역별 임계값을 구할 |편차| 퍼센타일, 기본 95")
    parser.add_argument("--threshold-floor", type=float, default=3.0,
                         help="대역별 임계값의 최소값(dB), 기본 3")
    parser.add_argument("--min-duration", type=float, default=0.3,
                         help="이 시간(초)보다 짧게 지속되는 편차는 순간적 다이내믹으로 보고 무시, 기본 0.3초")
    parser.add_argument("--build-fingerprints", default=None,
                         help='악기 솔로 녹음으로 지문 생성. "name1=path1,name2=path2" 형태')
    parser.add_argument("--save-fingerprints", default=None,
                         help="--build-fingerprints 결과를 저장할 JSON 경로")
    parser.add_argument("--fingerprints", default=None,
                         help="미리 저장해둔 지문 JSON 경로. 불균형 구간의 원인 악기 추정에 사용")
    parser.add_argument("--suggest", action="store_true", help="탐지된 불균형에 대해 교정 제안을 출력")
    parser.add_argument("--anchor", default=None,
                         help="기준(고정) 악기 이름, 예: drums. 이 악기는 조절 대상에서 빼고 나머지를 맞추도록 제안")
    parser.add_argument("--drum-anchor", action="store_true",
                         help="드럼 타격 레벨을 기준으로 한 '드럼 대비 균형' 분석. baseline 생성 시 함께 저장하고, 분석 시 비교")
    parser.add_argument("--plot", action="store_true", help="그래프 이미지로 저장")
    parser.add_argument("--train-demucs", default=None,
                        help="Good 합주 WAV를 HTDemucs로 오프라인 분리하고 템플릿 학습")
    parser.add_argument("--demucs-model", default="htdemucs", help="Demucs 모델 이름 (기본 htdemucs)")
    parser.add_argument("--demucs-output", default="demucs_output", help="Demucs 스템 출력 상위 폴더")
    parser.add_argument("--stems-dir", default=None, help="이미 Demucs로 분리된 스템 폴더")
    parser.add_argument("--other-is-guitar", action="store_true",
                        help="4스템 Demucs의 other를 기타로 간주 (실제 기타 외 반주가 없을 때만)")
    parser.add_argument("--save-templates", default=None, help="학습한 스펙트럼·배음 템플릿을 NPZ로 저장")
    parser.add_argument("--templates", default=None, help="저장된 템플릿 NPZ로 원인 악기 추정")
    parser.add_argument("--aligned", action="store_true",
                        help="같은 곡·같은 시간에 정렬된 Good/Bad 대역별 차이 비교 (--baseline 필요)")
    parser.add_argument("--save-report", default=None, help="탐지 및 추정 결과를 JSON으로 저장")
    parser.add_argument("--drum-intro-sec", type=float,
                        help="드럼 단독으로 시작한 녹음에서 전원이 합류하는 시각(초)")
    args = parser.parse_args()
    if args.drum_intro_sec is not None:
        if not args.input:
            parser.error("--drum-intro-sec에는 --input 합주녹음이 필요합니다.")
        allowed = {"input", "drum_intro_sec", "templates", "save_report"}
        if any(k not in allowed and v != parser.get_default(k) for k, v in vars(args).items()):
            parser.error("드럼 단독 시작 모드는 --input, --templates, --save-report와 함께 사용하세요.")
        try:
            bank = TemplateBank.load(args.templates) if args.templates else None
            result = analyze_drum_intro(args.input, args.drum_intro_sec, bank)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        output = json.dumps(result, ensure_ascii=False, indent=2)
        print(output)
        if args.save_report:
            Path(args.save_report).write_text(output + "\n", encoding="utf-8")
        return

    # Offline learning. Demucs is NEVER invoked during normal microphone inference.
    bank = None
    if args.train_demucs or args.stems_dir:
        if args.train_demucs and args.stems_dir:
            parser.error("--train-demucs와 --stems-dir은 둘 중 하나만 지정하세요.")
        if not args.save_templates:
            parser.error("템플릿 학습 시 --save-templates templates.npz가 필요합니다.")
        if args.train_demucs:
            wav = Path(args.train_demucs)
            if not wav.is_file():
                parser.error(f"Good WAV 파일이 없습니다: {wav}")
            print("[오프라인 Demucs 분리] 시작 (최초 실행 시 모델 다운로드 필요)")
            command = [sys.executable, "-m", "demucs", "-n", args.demucs_model,
                       "-o", args.demucs_output, str(wav)]
            subprocess.run(command, check=True)
            stems_dir = Path(args.demucs_output) / args.demucs_model / wav.stem
            good_path = str(wav)
        else:
            stems_dir = Path(args.stems_dir)
            good_path = args.baseline
            if not good_path:
                parser.error("--stems-dir 사용 시 --baseline good.wav가 필요합니다.")
        stems = stems_in_directory(str(stems_dir))
        if 'guitar' not in stems and 'other' in stems and args.other_is_guitar:
            stems['guitar'] = stems.pop('other')
            print("[주의] Demucs other 스템을 guitar로 취급합니다. 다른 반주 악기가 섞이면 부정확합니다.")
        elif 'other' in stems:
            print("[주의] other 스템은 기타 전용이 아닙니다. 기타로 분류하려면 --other-is-guitar를 명시하세요.")
        if not stems:
            parser.error(f"스템 파일(drums/bass/vocals/other/guitar)을 찾지 못했습니다: {stems_dir}")
        print(f"[템플릿 학습] {list(stems)} / Good: {good_path}")
        bank = train_template_bank(stems, good_path)
        bank.save(args.save_templates)
        print(f"[템플릿 저장] {args.save_templates} / 특징 {bank.templates.shape[0]}차원, "
              f"템플릿 {bank.templates.shape[1]}개")
        if args.save_target:
            td, th = derive_target_from_baseline(good_path,
                          window_sec=args.window, percentile=args.threshold_percentile,
                          floor_db=args.threshold_floor)
            save_reference(args.save_target, td, th)
    if args.templates:
        if bank is not None:
            parser.error("학습과 추론을 동시에 할 때는 --templates를 생략하세요.")
        bank = TemplateBank.load(args.templates)
        print(f"[템플릿 로드] {args.templates} / 악기: {', '.join(bank.names)}")

    # 지문 준비: 새로 만들거나(--build-fingerprints) 저장된 걸 불러오거나(--fingerprints)
    fingerprints = None
    if args.build_fingerprints:
        specs = parse_name_path_specs(args.build_fingerprints)
        fingerprints = build_fingerprints(specs, window_sec=args.window)
        print_fingerprints(fingerprints)
        if args.save_fingerprints:
            with open(args.save_fingerprints, "w", encoding="utf-8") as f:
                json.dump(fingerprints, f, ensure_ascii=False, indent=2)
            print(f"[지문 저장] {args.save_fingerprints}")
    elif args.fingerprints:
        with open(args.fingerprints, "r", encoding="utf-8") as f:
            fingerprints = json.load(f)

    if args.anchor and fingerprints is not None and args.anchor not in fingerprints:
        parser.error(f"--anchor '{args.anchor}'가 지문에 없습니다. 지문 목록: {', '.join(fingerprints)}")

    # --input 없이 학습만 요청한 경우 추가 분석 없이 종료.
    if args.input is None and (args.train_demucs or args.stems_dir):
        return

    # --input 없이 --baseline / --build-fingerprints만 준 경우: 산출물만 만들고 종료
    if args.input is None:
        if args.baseline:
            target_db, thresholds = derive_target_from_baseline(
                args.baseline, window_sec=args.window,
                percentile=args.threshold_percentile, floor_db=args.threshold_floor)
            drum_ref = derive_drum_anchor(args.baseline, floor_db=args.threshold_floor,
                                          percentile=args.threshold_percentile) if args.drum_anchor else None
            if args.save_target:
                save_reference(args.save_target, target_db, thresholds, drum_ref)
            else:
                print("[안내] --save-target을 지정하지 않아 파일로 저장하지 않았습니다. 위 값을 참고하세요.")
        elif not (args.build_fingerprints or args.train_demucs or args.stems_dir):
            parser.error("--input, --baseline, --build-fingerprints 또는 템플릿 학습 모드를 지정하세요.")
        return

    print(f"[로드] {args.input}")
    y, sr = librosa.load(args.input, sr=None, mono=True)
    if sr < 40000:
        print("[주의] 샘플레이트가 40kHz 미만: 일부 고주파 대역은 분석하지 않습니다. "
              "Good/Bad를 동일한 녹음 설정으로 준비하세요.")
    print(f"  sr={sr}Hz, duration={len(y)/sr:.1f}s")

    band_energy, times = compute_band_energy(y, sr)
    frame_hop_sec = times[1] - times[0] if len(times) > 1 else 0.01

    smoothed = {b: smooth(v, args.window, frame_hop_sec) for b, v in band_energy.items()}
    rel_energy, overall_mean = normalize_to_overall(smoothed)
    valid_frames = overall_mean > (float(np.percentile(overall_mean, 95)) - 40.0)

    if args.baseline:
        if args.target:
            print("[안내] --baseline이 지정되어 --target은 무시합니다.")
        target_db, thresholds = derive_target_from_baseline(
            args.baseline, window_sec=args.window,
            percentile=args.threshold_percentile, floor_db=args.threshold_floor)
        drum_ref = derive_drum_anchor(args.baseline, floor_db=args.threshold_floor,
                                      percentile=args.threshold_percentile) if args.drum_anchor else None
        if args.save_target:
            save_reference(args.save_target, target_db, thresholds, drum_ref)
    else:
        target_db, thresholds, drum_ref = load_reference(args.target)

    if args.target is None and args.baseline is None:
        print("[주의] 기본 타겟은 임의의 숫자입니다. --baseline으로 실제 Good 합주 기준을 만드세요.")

    time_reference = None
    if args.aligned:
        if not args.baseline:
            parser.error("--aligned에는 --baseline good.wav가 필요합니다. "
                         "--target JSON만으로는 시간별 레퍼런스를 복원할 수 없습니다.")
        good_y, good_sr = librosa.load(args.baseline, sr=None, mono=True)
        if good_sr != sr:
            parser.error("--aligned 비교 시 Good/Bad의 샘플레이트가 동일해야 합니다.")
        if abs(len(good_y) - len(y)) / sr > 2.0:
            parser.error("--aligned 비교 시 Good/Bad의 길이가 2초 이상 다릅니다. "
                         "곡/시간 동기화를 확인하세요.")
        good_bands, good_times = compute_band_energy(good_y, good_sr)
        good_hop = good_times[1] - good_times[0] if len(good_times) > 1 else 0.01
        good_smoothed = {b: smooth(v, args.window, good_hop) for b, v in good_bands.items()}
        good_rel, good_level = normalize_to_overall(good_smoothed)
        time_reference = {b: np.interp(times, good_times, good_rel[b])
                          for b in rel_energy if b in good_rel}
        good_valid = np.interp(times, good_times, good_level) > (
            float(np.percentile(good_level, 95)) - 40.0)
        valid_frames &= good_valid
        print("[시간 정렬 비교] 동일 시점의 Good/Bad 대역 형상을 직접 대조합니다.")

    if args.threshold is not None:
        effective_threshold = args.threshold
        threshold_label = f"전 대역 ±{args.threshold:g}dB"
    elif args.aligned:
        # The baseline's temporal 95th percentile describes variation across
        # a song and must not be reused for matched-time frame differences.
        # Experimental default, not a validated physical correction threshold.
        effective_threshold = 2.0
        threshold_label = "동일 시점 Good/Bad ±2dB (초깃값, 검증 필요)"
    elif thresholds:
        effective_threshold = thresholds
        threshold_label = "대역별 임계값 " + ", ".join(f"{b} ±{v:g}" for b, v in thresholds.items()) + " dB"
    else:
        effective_threshold = DEVIATION_THRESHOLD_DB
        threshold_label = f"전 대역 ±{DEVIATION_THRESHOLD_DB:g}dB"
        if args.target:
            print("[안내] 이 타겟 파일에는 대역별 임계값이 없습니다(구 형식). 기본값을 씁니다. "
                  "--baseline으로 다시 만들면 임계값이 함께 저장됩니다.")

    events = detect_imbalance(rel_energy, times, target_db,
                               threshold_db=effective_threshold, min_duration_sec=args.min_duration,
                                fingerprints=(None if bank is not None else fingerprints),
                                reference_db=(target_db if (args.baseline or args.target) else None),
                                valid_frames=valid_frames,
                               time_reference=time_reference)

    print_report(events, threshold_label)
    model_results = []
    if bank is not None:
        features, feature_times = bank.features_for_audio(y, sr)
        if args.anchor and args.anchor not in bank.names:
            parser.error(f"템플릿에 기준 악기 {args.anchor}이(가) 없습니다: {bank.names}")
        anchor_name = args.anchor or ('drums' if 'drums' in bank.names else '')
        if args.aligned:
            # The five broad bands may not move enough to raise an alarm even
            # when a single source gains 6 dB. Scan NNLS independently.
            model_results = scan_aligned(bank, features, feature_times,
                                         anchor=anchor_name)
        else:
            for episode in merge_into_episodes(events):
                item = bank.diagnose(features, feature_times,
                             episode['start'], episode['end'],
                             aligned=False, anchor=anchor_name)
                item['start_sec'] = episode['start']
                item['end_sec'] = episode['end']
                model_results.append(item)
        print("\n[단일 마이크 / 다중 배음 템플릿 기반 NNLS - 잠정 추정]")
        if not model_results:
            print("  확실한 악기 기여도 변화 후보가 없습니다. (원인 미확정)")
        for m in model_results:
            print(f"  {m['start_sec']:.1f}~{m['end_sec']:.1f}s | {m['status']}")
            if 'fit_residual' in m:
                print(f"    기여도 변화(dB, 기준 {anchor_name or '악기간 중앙값'}): {m['relative_db']}")
                print(f"    스펙트럼 근사 오차: 현재 {m['fit_residual']:.2f}, Good {m['reference_residual']:.2f}")
        if args.suggest:
            print("\n[보수적인 교정 제안 / 작은 변화 후 반드시 재측정]")
            for m in model_results:
                if m.get('instrument'):
                    inst = m['instrument']
                    action = '소폭 낮춰' if m['relative_db'][inst] > 0 else '소폭 올려'
                    print(f"  {m['start_sec']:.1f}~{m['end_sec']:.1f}s | {inst} 볼륨을 1~2dB 정도 "
                          f"{action}보고 재녹음 (지문 추정이며 실제 앰프 조절량으로 보정된 값 아님)")
                else:
                    print(f"  {m['start_sec']:.1f}~{m['end_sec']:.1f}s | 원인 악기 지목 보류: {m['status']}")
    elif args.suggest:
        print_suggestions(build_suggestions(events, anchor=args.anchor), anchor=args.anchor)
    if args.save_report:
        report = {
            'input': args.input,
            'baseline': args.baseline,
            'reference': args.target,
            'templates': args.templates or args.save_templates,
            'aligned': args.aligned,
            'events': events,
            'nnls_results': model_results,
            'notes': ['스펙트럼 기여도는 물리적 dB SPL이 아닙니다.',
                      'HTDemucs는 학습 때만 쓰고 추론에서는 쓰지 않습니다.'],
        }
        with open(args.save_report, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[분석 리포트 저장] {args.save_report}")

    if args.drum_anchor:
        print("[주의] HPSS 타격성/지속성 성분의 상대 지표입니다. "
              "드럼과 나머지 악기를 정확히 분리한 실제 음량 측정은 아닙니다.")
        if drum_ref:
            compare_drum_anchor(args.input, drum_ref)
        else:
            print("\n[안내] 이 기준 파일에는 드럼 기준이 없습니다. "
                  "--baseline ... --drum-anchor --save-target ...으로 다시 만들어주세요.")

    if args.plot:
        plot_bands(rel_energy, times, target_db, events, model_results=model_results)


if __name__ == "__main__":
    main()
