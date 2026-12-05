"""Offline Demucs-stem template learning and single-microphone spectral attribution.

The output is an approximate *spectral contribution estimate*, NOT separated audio,
not a calibrated SPL estimate, and not a guaranteed source identification.

Training: separated stems (Demucs or measured solo stems) and their good/reference mix.
Inference: one mono recording, using only STFT-derived linear spectral features.

Requires numpy, scipy, librosa. Demucs is optional and only used offline by caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional
import numpy as np
import librosa
from scipy.optimize import nnls

MODEL_VERSION = 2
SR = 44100
FFT = 8192
HOP = 2048
N_MELS = 96
LOW_FMIN = 45.0
LOW_FMAX = 1800.0


def load_mono(path: str, sr: int = SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    if not y.size:
        raise ValueError(f"빈 오디오 파일: {path}")
    if not np.isfinite(y).all():
        raise ValueError(f"NaN 또는 Inf가 포함된 음원: {path}")
    return y


def _spectral_features(y: np.ndarray, sr: int = SR):
    """Linear, nonnegative filterbank output. Narrow low bins retain harmonics.

    Magnitudes only add approximately for a mixture. The model's residual check
    and abstention reflect that limitation.
    """
    y = np.asarray(y, dtype=np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    if y.size < FFT:
        y = np.pad(y, (0, FFT - y.size))
    mag = np.abs(librosa.stft(y, n_fft=FFT, hop_length=HOP, center=False))
    mel_filter = librosa.filters.mel(sr=SR, n_fft=FFT, n_mels=N_MELS,
                                     fmin=40.0, fmax=12000.0, norm=None)
    mel = mel_filter @ mag
    freqs = librosa.fft_frequencies(sr=SR, n_fft=FFT)
    low_indices = np.flatnonzero((freqs >= LOW_FMIN) & (freqs <= LOW_FMAX))
    low = mag[low_indices]
    times = (np.arange(mag.shape[1], dtype=float) * HOP + FFT / 2) / SR
    return mel.astype(np.float32), low.astype(np.float32), times


def _make_features(mel, low, low_scale: float, weights=None):
    f = np.vstack((mel, low_scale * low)).astype(np.float32)
    if weights is not None:
        f = f * np.asarray(weights, dtype=np.float32)[:, None]
    return f


def _median_positive(a):
    p = a[np.isfinite(a) & (a > 0)]
    return float(np.median(p)) if p.size else 1.0


def _kmeans_templates(x, count: int = 5, seed: int = 0):
    """Deterministic, small cosine-like K-means over active, unit-norm frames."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=0)
    good = np.flatnonzero(norms > 1e-9)
    if good.size == 0:
        return np.zeros((x.shape[0], 0), dtype=np.float32)
    # Avoid training dominated by very quiet bleed / extraction artifacts.
    threshold = max(float(np.max(norms)) * 0.035, float(np.percentile(norms[good], 25)))
    good = good[norms[good] >= threshold]
    if good.size == 0:
        good = np.array([int(np.argmax(norms))])
    if good.size > 1000:
        good = good[np.linspace(0, good.size - 1, 1000).astype(int)]
    data = x[:, good] / np.maximum(norms[good][None, :], 1e-9)
    k = min(max(1, int(count)), data.shape[1])
    rng = np.random.default_rng(seed)
    # K-means++ initialization with nonnegative Euclidean distance.
    centers = [data[:, int(np.argmax(norms[good]))]]
    for _ in range(1, k):
        distances = np.min(np.stack([np.sum((data - c[:, None]) ** 2, axis=0) for c in centers]), axis=0)
        total = float(distances.sum())
        if total <= 1e-12:
            centers.append(data[:, int(rng.integers(0, data.shape[1]))])
        else:
            centers.append(data[:, int(rng.choice(data.shape[1], p=distances / total))])
    centers = np.stack(centers, axis=1)
    for _ in range(15):
        distances = np.sum((data[:, :, None] - centers[:, None, :]) ** 2, axis=0)
        labels = np.argmin(distances, axis=1)
        updated = np.stack([data[:, labels == i].mean(axis=1) if np.any(labels == i)
                            else centers[:, i] for i in range(k)], axis=1)
        updated /= np.maximum(np.linalg.norm(updated, axis=0, keepdims=True), 1e-9)
        if np.linalg.norm(updated - centers) < 1e-5:
            centers = updated
            break
        centers = updated
    return centers.astype(np.float32)


@dataclass
class TemplateBank:
    names: list[str]
    templates: np.ndarray                 # features × total templates, unit-norm
    template_instrument_index: np.ndarray # length total templates
    weights: np.ndarray                   # feature whitening, trained from good take
    low_scale: float
    ref_features: np.ndarray              # features × reference frames
    ref_times: np.ndarray
    ref_duration: float

    def save(self, path):
        path = Path(path)
        np.savez_compressed(
            path, version=np.array(MODEL_VERSION),
            names=np.asarray(self.names, dtype=str),
            templates=self.templates.astype(np.float32),
            instrument_indices=self.template_instrument_index.astype(np.int16),
            weights=self.weights.astype(np.float32),
            low_scale=np.array(self.low_scale, dtype=np.float32),
            reference=self.ref_features.astype(np.float32),
            reference_times=self.ref_times.astype(np.float64),
            reference_duration=np.array(self.ref_duration, dtype=float),
        )
        return str(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            if int(d['version']) != MODEL_VERSION:
                raise ValueError('템플릿 버전이 다릅니다. 새 코드로 다시 학습하세요.')
            return cls(
                names=d['names'].astype(str).tolist(),
                templates=d['templates'].astype(np.float32),
                template_instrument_index=d['instrument_indices'].astype(int),
                weights=d['weights'].astype(np.float32),
                low_scale=float(d['low_scale']),
                ref_features=d['reference'].astype(np.float32),
                ref_times=d['reference_times'].astype(float),
                ref_duration=float(d['reference_duration']),
            )

    def features_for_audio(self, y, sr=SR):
        m, low, t = _spectral_features(y, sr)
        return _make_features(m, low, self.low_scale, self.weights), t

    def fit(self, vector: np.ndarray):
        vector = np.asarray(vector, dtype=np.float64)
        if np.linalg.norm(vector) < 1e-7:
            return {n: 0.0 for n in self.names}, 1.0
        coeffs, _ = nnls(self.templates.astype(np.float64), vector)
        contributions = np.bincount(self.template_instrument_index, weights=coeffs,
                                    minlength=len(self.names))
        residual = float(np.linalg.norm(vector - self.templates @ coeffs) / max(np.linalg.norm(vector), 1e-9))
        return dict(zip(self.names, map(float, contributions))), residual

    def _vector_for_window(self, features, times, start, end):
        mask = (times >= start) & (times < end)
        if not np.any(mask):
            return None
        # Mean (NOT median): percussive drums occupy a small fraction of frames.
        # A median would remove most drum hits and make drum-anchored ratios unstable.
        return np.mean(features[:, mask], axis=1)

    def diagnose(self, measured_features, measured_times, start_sec, end_sec,
                 aligned=False, anchor='drums', min_change_db=3.0,
                 min_separation_db=1.5, max_residual=0.45):
        """Estimate differences in *relative spectral contribution* from good take.

        A high NNLS coefficient is not proof that that instrument is audible;
        the estimate is withheld if the spectral fit or candidate gap is poor.
        """
        current = self._vector_for_window(measured_features, measured_times,
                                          start_sec, end_sec)
        if current is None:
            return {'status': '분석 불가: 해당 구간에 프레임 없음'}
        if aligned:
            if abs(float(measured_times[-1]) - float(self.ref_times[-1])) > 2.0:
                return {'status': '비교 보류: 같은 길이의 시간 정렬된 Good/Bad 녹음이 아님'}
            baseline = self._vector_for_window(self.ref_features, self.ref_times,
                                               start_sec, end_sec)
        else:
            baseline = np.mean(self.ref_features, axis=1)
        if baseline is None:
            return {'status': '비교 보류: 레퍼런스 대응 구간 없음'}

        curr, curr_res = self.fit(current)
        base, base_res = self.fit(baseline)
        # Relative to anchored drums OR to median across instruments. This
        # removes a common gain shift; absolute speaker volume is not observed.
        eps = max(sum(base.values()), sum(curr.values())) * 1e-5 + 1e-8
        raw_delta = {n: float(20.0 * np.log10((curr[n] + eps) / (base[n] + eps)))
                     for n in self.names}
        if anchor in self.names:
            common_shift = raw_delta[anchor]
        else:
            common_shift = float(np.median(list(raw_delta.values())))
        relative_delta = {n: round(v - common_shift, 2) for n, v in raw_delta.items()}
        ranked = sorted(((n, abs(d)) for n, d in relative_delta.items() if n != anchor),
                        key=lambda item: item[1], reverse=True)
        best = ranked[0] if ranked else None
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        result = {
            'status': '판단 보류',
            'relative_db': relative_delta,
            'fit_residual': round(curr_res, 3),
            'reference_residual': round(base_res, 3),
            'comparison': '같은 시간 구간' if aligned else 'Good 전체 대표값 (곡/편곡 차이에 민감)',
            'instrument': None,
        }
        if curr_res > max_residual or base_res > max_residual:
            result['status'] = '판단 보류: 스펙트럼 모델 설명력 부족'
            return result
        if best is None or best[1] < min_change_db:
            result['status'] = '유의한 상대 레벨 변화 없음'
            return result
        if best[1] - second < min_separation_db:
            result['status'] = '판단 보류: 악기 후보 간 차이 부족'
            return result
        result['instrument'] = best[0]
        result['status'] = '잠정 원인 추정 (실험 검증 필요)'
        result['direction'] = '과다' if relative_delta[best[0]] > 0 else '부족'
        return result


def train_template_bank(stems: Mapping[str, str], good_path: str,
                        templates_per_instrument: int = 6) -> TemplateBank:
    if len(stems) < 2:
        raise ValueError('최소 2개의 악기 스템이 필요합니다.')
    y_good = load_mono(good_path)
    good_mel, good_low, good_times = _spectral_features(y_good)
    low_scale = _median_positive(np.linalg.norm(good_mel, axis=0)) / max(
        _median_positive(np.linalg.norm(good_low, axis=0)), 1e-8)
    # The two feature groups each have comparable overall magnitude.
    good_f = _make_features(good_mel, good_low, low_scale)
    per_feature = np.mean(good_f, axis=1)
    positive = per_feature[per_feature > 1e-9]
    base = float(np.median(positive)) if positive.size else 1.0
    weights = np.clip((base / np.maximum(per_feature, base * 1e-3)) ** 0.35,
                      0.3, 3.0).astype(np.float32)
    good_f *= weights[:, None]

    names, columns, indexes = [], [], []
    for name, path in stems.items():
        y = load_mono(path)
        if abs(len(y) / SR - len(y_good) / SR) > 2.0:
            raise ValueError(f'{name} 스템 길이와 Good 녹음 길이가 크게 다릅니다.')
        m, low, _ = _spectral_features(y)
        f = _make_features(m, low, low_scale, weights)
        c = _kmeans_templates(f, templates_per_instrument, seed=len(names) + 3)
        if c.shape[1] == 0:
            raise ValueError(f'{name} 스템에 유효한 소리 프레임이 없습니다: {path}')
        columns.append(c)
        indexes.extend([len(names)] * c.shape[1])
        names.append(name)
    return TemplateBank(names, np.concatenate(columns, axis=1),
                        np.asarray(indexes, dtype=int), weights, low_scale,
                        good_f, good_times, len(y_good) / SR)


def stems_in_directory(folder: str):
    """Known Demucs four/six-stem file conventions.

    `other` is not *necessarily* guitar; the caller must opt in to this
    assumption when the ensemble truly contains only drums+bass+vocal+guitar.
    """
    folder = Path(folder)
    candidates = {}
    for name in ['drums', 'bass', 'vocals', 'guitar', 'piano', 'other']:
        for extension in ('.wav', '.flac', '.mp3'):
            p = folder / (name + extension)
            if p.exists():
                candidates[name] = str(p)
                break
    return candidates


def scan_aligned(bank: TemplateBank, measured_features, measured_times,
                 anchor='drums', window_sec=2.0, hop_sec=1.0, min_hits=2):
    """Inspect whole aligned Good/Bad, even if five-band alarm did not trigger.

    Averages spectral features over multi-second windows; this is an OFFLINE
    diagnostic, not a 300-ms real-time detector. Require repeated, overlapping
    detections to avoid one-frame guesses.
    """
    duration = min(float(measured_times[-1]), float(bank.ref_times[-1]))
    if duration < window_sec:
        return []
    starts = list(np.arange(0.0, duration - window_sec + 1e-6, hop_sec))
    hits = []
    for start in starts:
        end = float(start + window_sec)
        d = bank.diagnose(measured_features, measured_times,
                          float(start), end, aligned=True, anchor=anchor)
        if d.get('instrument'):
            d['start_sec'] = round(float(start), 2)
            d['end_sec'] = round(end, 2)
            hits.append(d)
    merged = []
    for hit in hits:
        key = (hit['instrument'], hit.get('direction'))
        if merged and merged[-1]['key'] == key and hit['start_sec'] <= merged[-1]['end_sec'] + 1e-6:
            ep = merged[-1]
            ep['end_sec'] = max(ep['end_sec'], hit['end_sec'])
            ep['hits'].append(hit)
        else:
            merged.append({'key': key, 'start_sec': hit['start_sec'],
                           'end_sec': hit['end_sec'], 'hits': [hit]})
    out = []
    for episode in merged:
        if len(episode['hits']) < min_hits:
            continue
        hits_ep = episode['hits']
        def avg(k):
            return round(float(np.mean([h[k] for h in hits_ep])), 3)
        relative = {n: round(float(np.median([h['relative_db'][n] for h in hits_ep])), 2)
                    for n in bank.names}
        out.append({
            'status': '반복 구간에서 잠정 원인 추정 (실험 검증 필요)',
            'source': '시간정렬 NNLS 독립 스캔',
            'instrument': hits_ep[0]['instrument'],
            'direction': hits_ep[0]['direction'],
            'start_sec': episode['start_sec'],
            'end_sec': episode['end_sec'],
            'relative_db': relative,
            'fit_residual': avg('fit_residual'),
            'reference_residual': avg('reference_residual'),
            'comparison': '같은 시간 구간',
            'supporting_windows': len(hits_ep),
        })
    return out
