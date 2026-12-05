"""합주 밸런스 최종 웹 앱.

Source engine: supplied final design handoff, STFT + instrument fingerprints + NNLS.
This is an OFFLINE analysis tool, NOT real-time control or automatic mixing.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import librosa
import numpy as np
import pandas as pd
import streamlit as st

from band_balance_templates import SR, TemplateBank
from scripts.analyze_timeline import analyze_timeline
from scripts.compare_recordings import compare_files
from app_helpers import (
    BAND_LABELS, COLORS, display_name, format_timestamp, clip_audio,
    wav_bytes, frequency_comparison, make_violin, make_spectrogram,
    make_timeline, make_report_png, json_report,
)

ROOT=Path(__file__).resolve().parent
DEFAULT_GOOD=ROOT/'reference/reference_mix.wav'
DEFAULT_TEMPLATES=ROOT/'reference/band_templates.npz'
DEFAULT_FPS=ROOT/'reference/band_fingerprints.json'

st.set_page_config(page_title='Sound Balance Lab | 합주 밸런스 분석',page_icon='🎚️',layout='wide',initial_sidebar_state='expanded')
st.markdown('''
<style>
@import url('https://fonts.googleapis.com/css2?family=Nanum+Gothic:wght@400;700;800&display=swap');
html,body,[class*="css"], .stApp { font-family:'Nanum Gothic', 'Malgun Gothic', sans-serif; }
.stApp { background: #F7FAF9; color:#1c3330; }
.block-container { padding-top: 2.4rem; padding-bottom:4.8rem; max-width: 1450px; }
[data-testid="stSidebar"] { background: #ECF3F0; }
h1,h2,h3 { letter-spacing:-.035em; }
.hero { border-radius:20px; padding:28px 31px; background:linear-gradient(116deg,#123D37,#1D6358); color:white; margin-bottom:22px; }
.hero .kicker { font-size:.79rem; color:#ADD7C9; letter-spacing:.13em; font-weight:700; }
.hero h1 { font-weight:800; margin:7px 0 9px; color:#fff; font-size:2.16rem; }
.hero p { color:#D9E8E1; line-height:1.65; max-width:850px; margin:0; }
.micro {font-size:.83rem;color:#58716A;}
.section-card {background:white;border:1px solid #DDE8E2;border-radius:14px;padding:19px 22px;margin:8px 0 16px;}
.metric-big {font-size:1.8rem;font-weight:800;}
[data-testid="stMetric"] {background:white;border:1px solid #E1EAE4;border-radius:13px;padding:17px;}
div.stButton > button[kind="primary"] {background:#176858;border-color:#176858;border-radius:11px;font-weight:700;}
[data-testid="stFileUploader"] {background:#fff;border-radius:10px;}
[data-testid="stTabs"] [data-baseweb="tab"] {font-weight:700;}
</style>
''',unsafe_allow_html=True)


def named_audio_info(path):
    return {'name':Path(path).name, 'duration_s':float(librosa.get_duration(path=str(path))), 'sr':SR}

@contextmanager
def uploaded_sources(bad_bytes: bytes|None, bad_name:str, good_bytes:bytes|None=None,
                     model_bytes:bytes|None=None,fingerprint_bytes:bytes|None=None):
    with tempfile.TemporaryDirectory(prefix='band_balance_') as td:
        p=Path(td)
        if bad_bytes is None:
            raise ValueError('분석할 합주 파일을 직접 업로드하거나 마이크로 녹음해 주세요.')
        suffix=Path(bad_name).suffix.lower()
        if suffix not in {'.wav','.mp3','.flac','.ogg'}:
            raise ValueError('WAV, MP3, FLAC 또는 OGG 음원만 지원합니다.')
        bad=p/('recording'+suffix)
        bad.write_bytes(bad_bytes)
        if good_bytes is None:
            good=DEFAULT_GOOD; bank=DEFAULT_TEMPLATES; fps=DEFAULT_FPS
        else:
            if not model_bytes or not fingerprint_bytes:
                raise ValueError('새 Good 기준을 사용할 때는 해당 Good로 만든 NPZ 악기 지문과 JSON 대역 지문도 필요합니다.')
            good=p/'good.wav';good.write_bytes(good_bytes)
            bank=p/'templates.npz';bank.write_bytes(model_bytes)
            fps=p/'fingerprints.json';fps.write_bytes(fingerprint_bytes)
        yield good,bad,bank,fps


@st.cache_data(show_spinner=False,ttl=3600,max_entries=6)
def perform_summary(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes):
    with uploaded_sources(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes) as (good,bad,bank,fps):
        return compare_files(good,bad,bank,fps)


@st.cache_data(show_spinner=False,ttl=3600,max_entries=5)
def perform_timeline(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes):
    with uploaded_sources(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes) as (good,bad,bank,fps):
        return analyze_timeline(good,bad,bank)


@st.cache_data(show_spinner=False,ttl=3600,max_entries=10)
def perform_detail(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes,good_start,good_length,bad_start,bad_length):
    with uploaded_sources(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes) as (good_path,bad_path,bank_path,_):
        good,_=clip_audio(good_path,good_start,good_start+good_length)
        bad,_=clip_audio(bad_path,bad_start,bad_start+bad_length)
        bank=TemplateBank.load(bank_path)
        gf,gt=bank.features_for_audio(good,SR)
        bf,bt=bank.features_for_audio(bad,SR)
        bank=replace(bank,ref_features=gf,ref_times=gt,ref_duration=len(good)/SR)
        # Both clips start at t=0; equal-length comparison is treated as aligned,
        # and the UI explicitly warns that musical alignment must be verified.
        aligned=(abs(len(good)-len(bad))/SR<0.12)
        diagnosis=bank.diagnose(bf,bt,0.0,len(bad)/SR,aligned=aligned,anchor='drums')
        return good,bad,diagnosis


def format_direction(row):
    return '증가' if row.get('direction')=='과다' else '감소'


def recording_bytes_and_token(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes):
    h=hashlib.sha256()
    for data in (bad_bytes or b'DEFAULT',bad_name.encode(),good_bytes or b'DEFAULT_GOOD',model_bytes or b'DEFAULT_MODEL',fps_bytes or b'DEFAULT_FPS'):
        h.update(data)
    return h.hexdigest()[:20]


st.markdown('''<div class="hero"><div class="kicker">ENGINEERING DESIGN II · FINAL SYSTEM</div>
<h1>Sound Balance Lab <span style="font-size:.5em;opacity:.75">/ 합주 밸런스 분석</span></h1>
<p>한 대의 마이크로 녹음한 합주에서 <b>어느 악기의 상대 음량이 달라졌는지</b> 추정합니다. 기준 합주의 24개 악기 지문을 재사용하고, STFT · NNLS로 검토할 구간과 변화를 표시합니다.</p></div>''',unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### 🎛️ 분석 입력')
    source=st.radio('검사할 녹음', ['파일 직접 업로드', '브라우저 마이크로 녹음'],label_visibility='collapsed')
    st.caption('기본 검사 음원은 자동으로 넣지 않습니다. ① 분석 데이터에서 직접 선택하세요.')
    st.caption('기본 기준: 21.5초 정상 합주 · 4개 악기 그룹 × 6개 지문')
    with st.expander('고급: 기준 음원·지문 변경'):
        st.warning('기준 음원만 교체하면 악기 지문과 불일치합니다. 새 Good에 맞춘 NPZ와 JSON도 함께 입력하세요.')
        good_up=st.file_uploader('Good WAV (기준)',type=['wav'],key='good_src')
        model_up=st.file_uploader('Good에서 학습한 NNLS 지문 (.npz)',type=['npz'],key='templates_src')
        fps_up=st.file_uploader('대역 지문 (.json)',type=['json'],key='fingerprints_src')
    good_bytes=good_up.getvalue() if good_up else None
    model_bytes=model_up.getvalue() if model_up else None
    fps_bytes=fps_up.getvalue() if fps_up else None
    st.divider()
    st.markdown('### 분석 기준')
    st.markdown('''**주파수** · 20 Hz ~ 20 kHz, 5대역  
**악기 지문** · 422차원 × 24개  
**NNLS 상대 변화** · |Δ| ≥ 3 dB  
**1·2위 후보 차이** · ≥ 1.5 dB  
**모델 잔차 비율** · ≤ 0.45''')
    st.caption('기준 악기: 드럼. 새 음원 분리 모델(Demucs)은 반복 실행하지 않습니다.')
    st.divider()
    st.info('⚠️ 이 시스템은 음량 밸런스 변화의 **후보를 찾는 도구**입니다. 실제 음질 손상 여부나 자동 게인 보정값을 확정하지 않습니다.')

if (good_bytes is not None) != (model_bytes is not None and fps_bytes is not None):
    st.warning('새 Good, 지문 NPZ, 대역 지문 JSON을 모두 넣어야 사용자 기준으로 분석할 수 있습니다.')
    st.stop()

st.markdown('### ① 분석 데이터')
c1,c2,c3=st.columns([1.1,1.1,1])
with c1:
    st.markdown('**정상 합주 · Good 기준**')
    st.caption('기본 학습 기준 녹음과 악기 지문을 사용합니다.')
    if good_bytes is None:
        st.audio(str(DEFAULT_GOOD),format='audio/wav')
    else:
        st.audio(good_bytes,format='audio/wav')
with c2:
    st.markdown('**검사 합주 · 직접 입력**')
    bad_bytes=None
    bad_name='업로드 전'
    if source=='파일 직접 업로드':
        uploaded=st.file_uploader('분석할 합주 음원',type=['wav','mp3','flac','ogg'],key='bad_manual_upload')
        if uploaded is not None:
            bad_bytes=uploaded.getvalue()
            bad_name=uploaded.name
    elif source=='브라우저 마이크로 녹음':
        if hasattr(st,'audio_input'):
            recording=st.audio_input('합주를 녹음하세요',sample_rate=44100,key='bad_manual_recording')
            if recording is not None:
                bad_bytes=recording.getvalue()
                bad_name='browser_recording.wav'
        else:
            st.warning('현재 버전은 마이크 녹음을 지원하지 않습니다. 파일 업로드를 선택해 주세요.')
    if bad_bytes is not None:
        st.caption(f'검사 파일: {bad_name}')
        st.audio(bad_bytes)
    else:
        st.info('검사할 MP3 / WAV 파일을 선택해 주세요.')
with c3:
    st.markdown('**처리 모드**')
    st.success('기준 지문 재사용 · 실측 합주 NNLS 분석')
    st.caption('Good 21.5초 · 기본 44.1kHz / STFT 4096, NNLS 지문 STFT 8192')

if bad_bytes is None:
    st.info('먼저 검사 합주 음원을 업로드하거나 마이크로 녹음해 주세요. 업로드 전에는 분석을 실행하지 않습니다.')
    st.stop()

sig=recording_bytes_and_token(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes)
if st.session_state.get('active_sig') != sig:
    st.session_state['active_sig']=sig
    st.session_state.pop('summary',None)
    st.session_state.pop('timeline',None)
    st.session_state.pop('detail',None)

c1,c2=st.columns(2)
with c1:
    summary_click=st.button('🔎 전체 합주 요약 분석',type='primary',use_container_width=True)
with c2:
    timeline_click=st.button('🧭 전체 녹음 6초·10초 교차 탐색',use_container_width=True)
if summary_click:
    try:
        with st.spinner('STFT 대역 분석과 NNLS 지문 대조를 실행하고 있습니다.'):
            st.session_state['summary']=perform_summary(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes)
    except Exception as exc:
        st.error(f'전체 요약 분석 실패: {exc}')
if timeline_click:
    try:
        with st.spinner('원본 음원을 1초씩 이동하며 6초·10초 교차 검증하고 있습니다.'):
            st.session_state['timeline']=perform_timeline(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes)
    except Exception as exc:
        st.error(f'전체 구간 탐색 실패: {exc}')

summary=st.session_state.get('summary')
timeline=st.session_state.get('timeline')

t1,t2,t3=st.tabs(['📊 전체 진단 · 구간 찾기','🎼 선택 구간 STFT · 바이올린 플롯','🧪 검증 기록 · 알고리즘'])
with t1:
    st.markdown('### ② 전체 음량·악기 후보 분석')
    if summary is None:
        st.caption('위 **전체 합주 요약 분석**을 누르면 업로드한 파일을 직접 계산한 결과가 나타납니다.')
    else:
        nn=summary['nnls']
        m1,m2,m3=st.columns(3)
        m1.metric('전체 RMS 변화',f"{summary['rms_delta_db']:+.2f} dB")
        m2.metric('STFT 대역 후보',f"{len(summary['candidates'])}개")
        m3.metric('NNLS 독립 판정',display_name(nn.get('instrument')) if nn.get('instrument') else '판단 보류')
        st.info(f"화면 후보 판정: **{summary['decision']}** · {display_name(summary['selected']) if summary['selected'] else '단일 악기 선택 없음'}\n\nNNLS: {nn.get('status','–')} | 설명력 잔차: 기준 {nn.get('reference_residual',0):.3f}, 검사 {nn.get('fit_residual',0):.3f}")
        st.caption('화면 후보 선택(STFT + NNLS 규칙)과 NNLS 독립 판정은 서로 다릅니다. 두 판단이 일치하지 않을 수 있습니다.')
        st.markdown('**5대역 상대 변화 / STFT 특징**')
        rows=[{'주파수 대역':BAND_LABELS.get(k,k),'변화 (dB)':round(v,2)} for k,v in summary['stft_delta_db'].items()]
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.markdown('**악기 지문 NNLS 상대 추정 (드럼 기준)**')
        r=[{'악기':display_name(k),'상대 변화 (dB)':v} for k,v in nn['relative_db'].items()]
        st.dataframe(pd.DataFrame(r),hide_index=True,use_container_width=True)
    st.divider()
    st.markdown('### ③ 전체 녹음 검토 구간')
    if timeline is None:
        st.caption('위 **전체 녹음 6초·10초 교차 탐색**을 누르면 계산한 구간 목록이 표시됩니다.')
    else:
        runs=timeline['runs']
        total=sum(float(r['end_s'])-float(r['start_s']) for r in runs)
        m1,m2,m3=st.columns(3)
        m1.metric('검토 후보',f'{len(runs)}개 구간')
        m2.metric('후보 길이 합계',f'{total:.0f}초')
        m3.metric('입력 음원 길이',format_timestamp(timeline['duration_s']))
        if runs:
            st.plotly_chart(make_timeline(runs,timeline['duration_s']),use_container_width=True)
            rows=[{'시작':format_timestamp(r['start_s']),'끝':format_timestamp(r['end_s']),
                   '후보 악기':display_name(r['instrument']),'변화':format_direction(r),
                   '드럼 대비 상대 변화':f"{r['median_10s_db']:+.2f} dB"} for r in runs]
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        else:
            st.success('선택한 기준에서 6초·10초 교차 조건을 만족한 지속 변화 후보가 없습니다.')
        st.download_button('📥 전체 진단 JSON 저장',json_report(summary,timeline),'band_balance_results.json','application/json')
        st.caption('모델이 꼽은 검토 후보입니다. 악기가 쉬는 구간이나 의도된 이펙트 변화도 포함될 수 있습니다.')

with t2:
    st.markdown('### ④ 원하는 구간을 선택해 상세 분석')
    st.caption('타임라인에 나온 후보를 선택하거나 직접 시작 시간을 지정할 수 있습니다. 분석 시간 4칸은 같은 너비입니다.')
    runs=timeline['runs'] if timeline else []
    labels=[f"{i+1}. {format_timestamp(r['start_s'])}–{format_timestamp(r['end_s'])} · {display_name(r['instrument'])} {format_direction(r)}" for i,r in enumerate(runs)]
    choice=st.selectbox('검토할 구간', ['직접 시간 지정']+labels) if labels else '직접 시간 지정'
    chosen=runs[labels.index(choice)] if choice!='직접 시간 지정' else None
    default_bad_start=float(chosen['start_s']) if chosen else 0.
    default_bad_length=float(chosen['end_s']-chosen['start_s']) if chosen else 10.
    # Using the handoff's reference_mix.wav and bad clip, not a claim of exact matched bars.
    try:
        with uploaded_sources(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes) as (gp,bp,_,_):
            good_duration=float(librosa.get_duration(path=str(gp)))
            bad_duration=float(librosa.get_duration(path=str(bp)))
    except Exception:
        good_duration,bad_duration=21.5,269.
    c1,c2,c3,c4=st.columns(4)
    with c1:
        good_start=st.number_input('Good 시작 (초)',min_value=0.,max_value=max(0.,good_duration-1.),value=0.,step=0.5,key='window_good_start')
    with c2:
        good_length=st.number_input('Good 길이 (초)',min_value=1.,max_value=max(1.,good_duration-good_start),value=min(10.,max(1.,good_duration-good_start)),step=0.5,key=f'window_good_length_{good_start}')
    with c3:
        bad_start=st.number_input('Broken 시작 (초)',min_value=0.,max_value=max(0.,bad_duration-1.),value=min(default_bad_start,max(0.,bad_duration-1.)),step=0.5,key=f'window_bad_start_{choice}')
    with c4:
        bad_length=st.number_input('Broken 길이 (초)',min_value=1.,max_value=max(1.,bad_duration-bad_start),value=min(default_bad_length,max(1.,bad_duration-bad_start)),step=0.5,key=f'window_bad_length_{choice}')
    st.caption('※ Good와 Broken이 같은 악절인지 먼저 청취로 확인하세요. 비정렬 데이터의 상세 주파수 차이는 음악적 구성의 영향을 받습니다.')
    detail_key=(sig,round(good_start,2),round(good_length,2),round(bad_start,2),round(bad_length,2))
    inspect=st.button('🎯 이 구간 STFT · NNLS · 바이올린 분석',type='primary',use_container_width=True)
    if inspect:
        try:
            with st.spinner('해당 구간만 불러와 상세 분석 중입니다.'):
                good_clip,bad_clip,diag=perform_detail(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes,good_start,good_length,bad_start,bad_length)
                comp=frequency_comparison(good_clip,bad_clip)
                st.session_state['detail']={'good':good_clip,'bad':bad_clip,'diag':diag,'comp':comp,'key':detail_key}
        except Exception as exc:
            st.error(f'구간 분석 실패: {exc}')
    detail=st.session_state.get('detail')
    if detail and detail['key']==detail_key:
        st.markdown('#### 악기별 NNLS 추정')
        diag=detail['diag']
        st.info(f"**{diag.get('status','판단 보류')}** · 악기 후보: **{display_name(diag.get('instrument'))}** | 검사 구간 {bad_start:.1f}~{bad_start+bad_length:.1f}초")
        rel=diag.get('relative_db',{})
        if rel:
            st.dataframe(pd.DataFrame([{'악기':display_name(k),'드럼 기준 상대 변화':f'{v:+.2f} dB'} for k,v in rel.items()]),use_container_width=True,hide_index=True)
        audio_left,audio_right=st.columns(2)
        with audio_left:
            st.markdown('**Good 기준 구간 듣기**')
            st.audio(wav_bytes(detail['good']),format='audio/wav')
        with audio_right:
            st.markdown('**검사 음원 구간 듣기**')
            st.audio(wav_bytes(detail['bad']),format='audio/wav')
        st.markdown('#### 검사 구간 STFT')
        st.plotly_chart(make_spectrogram(detail['bad'], time_offset=bad_start),use_container_width=True)
        st.markdown('#### Good / 검사 음원의 주파수별 바이올린 플롯')
        st.plotly_chart(make_violin(detail['comp']),use_container_width=True)
        delta=[{'대역':BAND_LABELS.get(k,k), '중앙값 차이 (dB)':round(v['delta'],2)} for k,v in detail['comp'].items()]
        st.dataframe(pd.DataFrame(delta),hide_index=True,use_container_width=True)
        st.caption('바이올린 플롯은 STFT 기반 주파수 대역 분포 비교이며, **특정 악기를 구분하는 근거는 NNLS 악기 지문 분석**입니다. 공통 음량 변화는 제거해 표시합니다.')
        try:
            png=make_report_png(detail['bad'],detail['good'],SR,bad_start,detail['comp'],f'Band Balance · {bad_start:.1f}–{bad_start+bad_length:.1f} sec')
            st.download_button('🖼️ 발표용 STFT + 바이올린 PNG 저장',png,f'analysis_{int(bad_start)}s.png','image/png')
        except Exception as exc:
            st.warning(f'이미지 생성 중 오류: {exc}')
        st.download_button('🎧 선택 구간 WAV 저장',wav_bytes(detail['bad']),f'clip_{int(bad_start)}s.wav','audio/wav')
    elif not inspect:
        st.caption('선택한 시작 시간과 길이로 분석 버튼을 누르면 이곳에 그래프와 오디오가 나타납니다.')

with t3:
    st.markdown('### ⑤ 보고서 기반 알고리즘 · 검증 범위')
    st.markdown('''
**경로 A — 기준 데이터 준비 (사전 수행)**  
Good 합주 → HTDemucs 4스템(드럼·베이스·보컬·기타 및 건반) → STFT 8192 → 422차원 특징 → K-means 6개씩 24개 대표 지문 저장.

**경로 B — 새 합주 검사 (앱 실행)**  
한 대의 마이크로 녹음한 혼합음 → STFT 4096 / 홉 1024의 5대역 변화 → 기존 지문을 이용한 NNLS → 드럼 기준 상대 변화 및 판단 보류 → 시간 구간 표시와 청취.

**모델의 보류 조건**  
악기 상대 변화가 3dB보다 작거나, 1·2위 변화 크기 차이가 1.5dB 미만이거나, NNLS 근사 잔차 비율이 0.45를 초과하면 단일 원인 확정을 피합니다.
''')
    st.markdown('**최종보고서의 시험 기록 (새 음원에 대한 성능 보장 아님)**')
    m1,m2,m3=st.columns(3)
    m1.metric('단일 악기 ±6dB 합성 시험','10 / 10')
    m2.metric('평균 절대 추정 오차','약 0.50 dB')
    m3.metric('실제 녹음 검토 후보','9구간 · 115초')
    st.warning('앱은 실시간 믹서 제어 장치가 아닙니다. dB는 스펙트럼 기여도에 따른 **상대 추정값**이며, 기타 및 건반은 한 그룹입니다. 현장 볼륨 조절 전에는 반드시 원음을 들어보세요.')
    st.markdown('**정상 합주에서 미리 분리한 네 가지 악기 듣기**')
    with st.expander('🟢 기준 스템 개별 미리듣기 (약 21.5초)'):
        for k in ('drums','bass','vocals','other'):
            source_file=ROOT/'samples/stems'/f'{k}.wav'
            if source_file.exists():
                st.markdown(f'**{display_name(k)}**')
                st.audio(str(source_file),format='audio/wav')
    st.markdown('**실제 연주 내용과 대조한 사례**')
    st.dataframe(pd.DataFrame([
        {'검토 구간':'00:38–00:45','모델 후보':'베이스 증가','청취·연주 확인':'이펙트 사용으로 일시적 증가'},
        {'검토 구간':'03:31–04:14','모델 후보':'기타 및 건반 감소','청취·연주 확인':'이펙트 사용에 따른 감소'},
        {'검토 구간':'03:19–03:29','모델 후보':'보컬 감소','청취·연주 확인':'보컬이 잘 들려 조절 불필요'},
    ]),hide_index=True,use_container_width=True)
    st.caption('위 사례는 첨부된 최종보고서·발표자료·인계 ZIP의 기존 검증 기록입니다. 현재 앱에서 실시간 재측정한 수치가 아닙니다.')
    with st.expander('기술 세부 사항 및 한계'):
        st.markdown('''- **NNLS**: 관측 422차원 특징 벡터를 기준 지문 행렬의 비음수 조합으로 근사하며, 스템별 계수 합산으로 기여도를 추정합니다.  
- **대역 변화**: 저역(20–250Hz), 저중역(250–1kHz), 중역(1–4kHz), 고역(4–10kHz), 초고역(10–20kHz). 대역만으로 악기를 확정하지 않습니다.  
- **변화 구간**: 시간 정렬되지 않은 실제 녹음에서는 6초/10초 창의 판정이 5초 이상 일치할 때 후보로 표시합니다.  
- **배포 기준**: 내장된 지문은 내장된 Good 데이터와 한 세트입니다. 다른 Good 음원으로 학습 없이 교체하는 것은 지원하지 않습니다.  
- **교정 한계**: 음량 과다·부족은 소리 자체가 찢어지는 클리핑과 다르며, 이 앱은 음원을 자동 리믹싱하거나 앰프 게인을 조작하지 않습니다.''')

st.divider()
st.caption('Band Balance Lab · 보고서 및 인계 코드 기반의 최종 UI · 악기 판정은 검토 후보이며 청취 검증이 필요합니다.')
