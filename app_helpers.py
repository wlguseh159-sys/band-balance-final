"""Presentation-only helpers around the supplied acoustic analysis engine.

The NNLS algorithm and source measurements remain in the handoff modules.
These utilities do not label anomalies as verified equipment faults.
"""
from __future__ import annotations
import io
import json
from pathlib import Path

import librosa
import numpy as np
import plotly.graph_objects as go
import soundfile as sf

from band_balance_analyzer_v2 import BANDS, compute_band_energy, normalize_to_overall
from band_balance_templates import SR

INSTRUMENTS = {'drums': '드럼', 'bass': '베이스', 'vocals': '보컬', 'other': '기타 및 건반', 'guitar':'기타', 'piano':'건반'}
BAND_LABELS = {'low':'저역 · 20–250 Hz', 'low_mid':'저중역 · 250–1k Hz', 'mid':'중역 · 1–4k Hz', 'high':'고역 · 4–10k Hz', 'air':'초고역 · 10–20k Hz'}
COLORS = {'drums':'#72899B','bass':'#2B9B87','vocals':'#C7964F','other':'#A17BD3','guitar':'#A17BD3','piano':'#DC8F96'}


def display_name(code):
    return INSTRUMENTS.get(code, code or '판단 보류')


def format_timestamp(seconds):
    seconds = max(0, int(round(seconds)))
    return f'{seconds//60:02d}:{seconds%60:02d}'


def clip_audio(path: str | Path, start: float, end: float, sr: int = SR) -> tuple[np.ndarray, int]:
    if end <= start:
        raise ValueError('끝 시간이 시작 시간보다 커야 합니다.')
    y, fs = librosa.load(str(path), sr=sr, mono=True, offset=max(0.0, float(start)), duration=end-start)
    if len(y) == 0:
        raise ValueError('해당 구간에 음원이 없습니다.')
    return y, fs


def wav_bytes(y: np.ndarray, sr: int = SR):
    buf = io.BytesIO()
    sf.write(buf, np.clip(np.asarray(y, dtype=float), -1., 1.), sr, subtype='PCM_16', format='WAV')
    return buf.getvalue()


def relative_band_features(y: np.ndarray, sr: int = SR):
    energies, times = compute_band_energy(y, sr)
    relative, _ = normalize_to_overall(energies)
    return relative, times


def frequency_comparison(good: np.ndarray, bad: np.ndarray, sr: int = SR, max_points=380):
    """STFT band dB after common gain removal. Avoid a false claim of aligned takes."""
    g, _ = relative_band_features(good, sr)
    b, _ = relative_band_features(bad, sr)
    output = {}
    for name in BANDS:
        if name not in g or name not in b:
            continue
        def sampled(series):
            arr = np.asarray(series, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size > max_points:
                arr = arr[np.linspace(0, arr.size - 1, max_points).astype(int)]
            return arr
        a, c = sampled(g[name]), sampled(b[name])
        if a.size and c.size:
            output[name] = {'good': a, 'bad': c, 'delta': float(np.median(c)-np.median(a))}
    return output


def make_violin(comp: dict):
    fig = go.Figure()
    for name, series in comp.items():
        label = BAND_LABELS.get(name, name)
        for key, side, color in [('good', 'negative', '#29798b'), ('bad', 'positive', '#E07B59')]:
            v=series[key]
            fig.add_trace(go.Violin(x=[label]*len(v), y=v, name='정상 기준' if key=='good' else '검사 음원',
                                    legendgroup=key, scalegroup=key, side=side, line_color=color,
                                    fillcolor=color, opacity=0.65, points=False,
                                    meanline_visible=True, box_visible=True,
                                    showlegend=name == next(iter(comp)), hovertemplate='%{y:.2f} dB<extra></extra>'))
    fig.update_layout(violinmode='overlay', violingap=0.04, plot_bgcolor='white', paper_bgcolor='white',
                      margin=dict(l=12,r=12,t=20,b=10), height=370,
                      xaxis_title='주파수 대역',yaxis_title='전체 음량 영향을 줄인 상대 대역 에너지 (dB)',
                      legend=dict(orientation='h', y=1.13, x=0))
    fig.update_yaxes(gridcolor='#eef1f3', zeroline=False)
    return fig


def make_spectrogram(audio: np.ndarray, sr: int = SR, time_offset=0.0):
    n_fft=4096
    hop=1024
    s=np.abs(librosa.stft(audio,n_fft=n_fft,hop_length=hop))
    db=librosa.amplitude_to_db(s,ref=np.max)
    f=librosa.fft_frequencies(sr=sr,n_fft=n_fft)
    times=librosa.frames_to_time(np.arange(s.shape[1]),sr=sr,hop_length=hop)+time_offset
    mask=f<=20000
    fig=go.Figure(go.Heatmap(x=times,y=f[mask],z=np.clip(db[mask],-85,0),
                             colorscale='Viridis', zmin=-85,zmax=0,
                             colorbar=dict(title='상대 dB'), hovertemplate='시간 %{x:.2f}초<br>주파수 %{y:.0f}Hz<br>%{z:.1f}dB<extra></extra>'))
    fig.update_layout(height=430, plot_bgcolor='white', paper_bgcolor='white',
                      margin=dict(l=12,r=12,t=10,b=10),
                      xaxis_title='원본 녹음 시간 (초)',yaxis_title='주파수 (Hz)')
    return fig


def make_timeline(runs: list[dict], duration: float):
    fig=go.Figure()
    instruments=['vocals','bass','other','drums']
    for i,name in enumerate(instruments):
        matching=[r for r in runs if r['instrument']==name]
        for j,r in enumerate(matching):
            a,b=float(r['start_s']),float(r['end_s'])
            col=COLORS[name]
            fig.add_trace(go.Bar(x=[b-a],y=[display_name(name)],base=[a],orientation='h',
                                 marker_color=col, name=display_name(name),
                                 showlegend=j==0,
                                 customdata=[[format_timestamp(a),format_timestamp(b),float(r['median_10s_db']),r['direction']]],
                                 hovertemplate='%{y}<br>%{customdata[0]}–%{customdata[1]}<br>%{customdata[3]} · %{customdata[2]:+.2f} dB<extra></extra>'))
    fig.update_layout(barmode='overlay',xaxis=dict(range=[0,duration],title='원본 녹음 시간 (초)',gridcolor='#edf0f1'),
                      yaxis=dict(title='',categoryorder='array',categoryarray=[display_name(n) for n in instruments[::-1]]),
                      height=270,margin=dict(t=20,b=35,l=8,r=8),showlegend=False,
                      plot_bgcolor='white',paper_bgcolor='white')
    return fig


def make_report_png(audio: np.ndarray, good: np.ndarray, sr: int, offset: float, comp: dict, title: str):
    """Export reproducible graph for slides, without requiring kaleido."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax1,ax2,ax3)=plt.subplots(3,1,figsize=(12,12),gridspec_kw={'height_ratios':[1,1.55,1.3]})
    xs=np.arange(len(audio))/sr+offset
    ax1.plot(xs[::max(1,len(xs)//7000)],audio[::max(1,len(xs)//7000)],color='#29798b',linewidth=.65)
    ax1.set_ylabel('Amplitude'); ax1.set_xlabel('Original recording time (s)'); ax1.set_title('1 · Selected segment waveform')
    n_fft=4096; hop=1024
    S=np.abs(librosa.stft(audio,n_fft=n_fft,hop_length=hop))
    Sdb=librosa.amplitude_to_db(S,ref=np.max)
    freqs=librosa.fft_frequencies(sr=sr,n_fft=n_fft)
    tt=librosa.frames_to_time(np.arange(S.shape[1]),sr=sr,hop_length=hop)+offset
    ind=freqs<=20000
    im=ax2.pcolormesh(tt,freqs[ind],Sdb[ind],shading='auto',cmap='viridis',vmin=-85,vmax=0)
    fig.colorbar(im,ax=ax2,label='Relative dB')
    ax2.set_ylabel('Frequency (Hz)'); ax2.set_xlabel('Original recording time (s)'); ax2.set_title('2 · STFT of selected candidate')
    keys=list(comp); xs0=np.arange(len(keys))
    for side,offset_x,col in [('good',-.19,'#29798b'),('bad',.19,'#E07B59')]:
        data=[comp[k][side] for k in keys]
        viol=ax3.violinplot(data,positions=xs0+offset_x,widths=.32,showmedians=True,showextrema=False)
        for body in viol['bodies']:
            body.set_facecolor(col);body.set_alpha(.65);body.set_edgecolor(col)
        viol['cmedians'].set_color(col)
    ax3.set_xticks(xs0)
    ax3.set_xticklabels(['20-250','250-1k','1k-4k','4k-10k','10k-20k'][:len(keys)])
    ax3.set_ylabel('Level after common-gain normalization (dB)')
    ax3.set_xlabel('Frequency band (Hz)'); ax3.set_title('3 · STFT violin distribution: Good (blue) vs recording (orange)')
    ax3.grid(alpha=.2,axis='y')
    fig.suptitle(title,fontsize=15,y=.995)
    fig.tight_layout(rect=[0,.0,1,.98])
    out=io.BytesIO(); fig.savefig(out,format='png',dpi=145,bbox_inches='tight'); plt.close(fig)
    return out.getvalue()


def json_report(summary, timeline):
    return json.dumps({'summary':summary,'timeline':timeline},ensure_ascii=False,indent=2).encode('utf-8')


def choose_alignment(mode: str, verified: bool, good_len: float, bad_len: float) -> bool:
    """Only use frame-matched NNLS if a human checked corresponding musical passages.

    Equal file durations are insufficient to establish alignment.
    """
    if mode == '비정렬 (Good 구간의 대표값과 비교)':
        return False
    if mode != '같은 악절 정렬 (직접 확인한 경우만)':
        raise ValueError('알 수 없는 비교 방식입니다.')
    if not verified:
        raise ValueError('같은 곡의 같은 악절 및 시작 박자를 확인한 뒤 체크해 주세요.')
    if abs(float(good_len)-float(bad_len)) > 0.12:
        raise ValueError('같은 악절 정렬 모드에서는 Good와 검사 구간의 길이를 같게 설정해야 합니다.')
    return True


def candidate_assessment(summary: dict):
    """Keep a screen-level spectral candidate separate from a strict NNLS decision."""
    candidates = list(summary.get('candidates') or [])
    nn = summary.get('nnls') or {}
    strict = nn.get('instrument')
    visual = summary.get('selected')
    if strict and visual == strict:
        return '일치', '화면 후보와 NNLS 독립 판정이 같은 악기를 가리킵니다. 청취로 확인하세요.'
    if visual and not strict:
        return '판정 불일치', 'STFT 기반 화면 후보는 있지만, NNLS 독립 판정은 보류했습니다. 단일 악기라고 확정하지 마세요.'
    if not visual and strict:
        return 'NNLS만 검출', 'NNLS에서 상대 음량 변화가 추정됐지만 STFT 화면 후보 조건을 만족하지 못했습니다. 화면 후보가 없다고 변화가 없다는 뜻은 아닙니다.'
    if visual and strict and visual != strict:
        return '판정 불일치', '화면 후보와 NNLS 독립 판정의 악기가 다릅니다. 구간 청취와 추가 시험이 필요합니다.'
    return '단일 악기 미확정', '현재 기준에서 단일 원인 악기를 확정하지 않았습니다.'
