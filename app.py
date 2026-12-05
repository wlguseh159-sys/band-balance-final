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
from scripts.check_candidates import compare_audio, level_db, band_levels
from app_helpers import (
    BAND_LABELS, COLORS, display_name, format_timestamp, clip_audio,
    wav_bytes, frequency_comparison, make_violin, make_spectrogram,
    make_timeline, make_report_png, json_report, choose_alignment, candidate_assessment,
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
def perform_detail(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes,good_start,good_length,bad_start,bad_length, aligned=False):
    with uploaded_sources(bad_bytes,bad_name,good_bytes,model_bytes,fingerprint_bytes) as (good_path,bad_path,bank_path,_):
        good,_=clip_audio(good_path,good_start,good_start+good_length)
        bad,_=clip_audio(bad_path,bad_start,bad_start+bad_length)
        bank=TemplateBank.load(bank_path)
        gf,gt=bank.features_for_audio(good,SR)
        bf,bt=bank.features_for_audio(bad,SR)
        bank=replace(bank,ref_features=gf,ref_times=gt,ref_duration=len(good)/SR)
        # The user explicitly confirms matching passages. Equal duration alone is NOT alignment.
        diagnosis=bank.diagnose(bf,bt,0.0,len(bad)/SR,aligned=bool(aligned),anchor='drums')
        return good,bad,diagnosis


@st.cache_data(show_spinner=False,ttl=3600,max_entries=10)
def controlled_remix(case_code: str, stems_input=None):
    """Replay controls from presentation slide 4/6, with per-scenario recomputation.

    `stems_input` is a tuple of (name, raw WAV bytes), not a precomputed verdict.
    """
    import io
    import soundfile as sf
    from dataclasses import replace
    from band_balance_templates import load_mono
    if stems_input is None:
        paths={n:ROOT/'samples/stems'/f'{n}.wav' for n in ('drums','bass','vocals','other')}
        if not all(p.exists() for p in paths.values()):
            raise ValueError('검증용 스템 WAV 4개를 업로드하거나 samples/stems/ 폴더를 배포해 주세요.')
        stems={n:load_mono(str(p)) for n,p in paths.items()}
    else:
        stems={}
        for name,raw in stems_input:
            with io.BytesIO(raw) as f:
                y,sr=sf.read(f,dtype='float32',always_2d=True)
            y=y.mean(axis=1)
            if sr != SR:
                y=librosa.resample(y,orig_sr=sr,target_sr=SR)
            stems[name]=y
    if set(stems)!= {'drums','bass','vocals','other'} or len({len(v) for v in stems.values()})!=1:
        raise ValueError('drums.wav, bass.wav, vocals.wav, other.wav가 동일한 연주 길이로 필요합니다.')
    reference=sum(stems.values()).astype(np.float32)
    altered=reference.copy()
    if case_code=='all_plus6':
        altered=reference*10**(6/20)
    else:
        for inst,gain in {
            'original':{},'bass_plus6':{'bass':6},'vocals_plus6':{'vocals':6},
            'other_plus6':{'other':6},'bass_minus6':{'bass':-6},
            'bass_plus3':{'bass':3},'other_minus3':{'other':-3},
            'bass_vocals_plus6':{'bass':6,'vocals':6},
        }[case_code].items():
            altered=altered+(10**(gain/20)-1)*stems[inst]
    bank=TemplateBank.load(DEFAULT_TEMPLATES)
    good_f,good_t=bank.features_for_audio(reference,SR)
    bank=replace(bank,ref_features=good_f,ref_times=good_t,ref_duration=len(reference)/SR)
    fingerprints={n:band_levels(y) for n,y in stems.items() if n!='drums'}
    outcome=compare_audio(altered,level_db(reference),band_levels(reference),fingerprints,bank)
    # Identical attenuation for both playback clips prevents clipping and preserves difference.
    start=int(1.25*SR);end=min(start+int(8*SR),len(reference))
    scale=max(1.0,float(np.max(np.abs(reference[start:end]))),float(np.max(np.abs(altered[start:end]))))
    return outcome,wav_bytes(reference[start:end]/scale),wav_bytes(altered[start:end]/scale)


def format_direction(row):
    return '증가' if row.get('direction')=='과다' else '감소'


def recording_bytes_and_token(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes):
    h=hashlib.sha256()
    for data in (bad_bytes or b'DEFAULT',bad_name.encode(),good_bytes or b'DEFAULT_GOOD',model_bytes or b'DEFAULT_MODEL',fps_bytes or b'DEFAULT_FPS'):
        h.update(data)
    return h.hexdigest()[:20]


st.markdown('''<div class="hero"><div class="kicker">ENGINEERING DESIGN II · FINAL SYSTEM</div>
<h1>Sound Balance Lab <span style="font-size:.5em;opacity:.75">/ 합주 밸런스 분석</span></h1>
<p>한 대의 마이크로 녹음한 합주에서 <b>어느 악기의 상대 음량이 달라졌는지</b> 추정합니다. Good의 24개 악기 지문을 재사용하고 STFT · NNLS로 후보 구간을 찾습니다. <b>자동 볼륨 교정/음질 복구는 하지 않습니다.</b></p></div>''',unsafe_allow_html=True)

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
    st.session_state.pop('self_test',None)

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

t1,t2,t3,t4=st.tabs(['📊 전체 진단 · 구간 찾기','🎼 구간 청취 · STFT · 바이올린','🧪 통제 실험 · 직접 재현','📚 보고서 · PPT 정합성'])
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
        judgement,explanation=candidate_assessment(summary)
        if judgement == '일치':
            st.success(f'**화면 후보 vs NNLS: {judgement}** · {explanation}')
        elif judgement in ('판정 불일치','NNLS만 검출'):
            st.warning(f'**화면 후보 vs NNLS: {judgement}** · {explanation}')
        else:
            st.info(f'**화면 후보 vs NNLS: {judgement}** · {explanation}')
        st.caption('전체 RMS 변화는 녹음 게인 차이를 포함합니다. 이 값만으로 특정 악기 문제라고 판정하지 않습니다.')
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
    reference_demos={
        '📖 보고서 청취 예시 · 베이스 증가 (00:38–00:45)':(38.,7.),
        '📖 보고서 청취 예시 · 보컬 감소 추정 (03:19–03:29)':(199.,10.),
        '📖 보고서 청취 예시 · 기타/건반 감소 (03:31–04:14)':(211.,43.),
    }
    options=['직접 시간 지정']+labels+list(reference_demos)
    choice=st.selectbox('검토할 구간',options)
    chosen=runs[labels.index(choice)] if choice in labels else None
    if chosen:
        default_bad_start=float(chosen['start_s'])
        default_bad_length=float(chosen['end_s']-chosen['start_s'])
    elif choice in reference_demos:
        default_bad_start,default_bad_length=reference_demos[choice]
        st.caption('📖 보고서에서 인용한 시간대일 뿐입니다. 지금 업로드한 파일에서도 같은 연주가 나온다는 의미는 아닙니다.')
    else:
        default_bad_start,default_bad_length=0.,10.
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
    mode=st.radio('비교 방식', ['비정렬 (Good 구간의 대표값과 비교)', '같은 악절 정렬 (직접 확인한 경우만)'],horizontal=True,
                  help='단순히 두 음원의 길이가 같아도 같은 악절이라는 보장은 없습니다. 기본은 비정렬입니다.')
    confirmed=False
    if mode.startswith('같은 악절'):
        confirmed=st.checkbox('Good와 검사 음원이 같은 곡·같은 악절·같은 시작 박자임을 직접 확인했습니다.',key='confirm_same_phrase')
        st.warning('정렬 모드는 같은 악절과 길이를 확인한 경우에만 사용하세요. 단순히 길이가 같다는 이유로 자동 적용하지 않습니다.')
    else:
        st.caption('비정렬 모드: Good에서 지정한 구간의 대표값을 검사 음원 구간과 비교합니다. 동일 박자별 비교가 아닙니다.')
    detail_key=(sig,round(good_start,2),round(good_length,2),round(bad_start,2),round(bad_length,2),mode,confirmed)
    inspect=st.button('🎯 이 구간 STFT · NNLS · 바이올린 분석',type='primary',use_container_width=True)
    if inspect:
        try:
            with st.spinner('해당 구간만 불러와 상세 분석 중입니다.'):
                aligned=choose_alignment(mode,confirmed,good_length,bad_length)
                good_clip,bad_clip,diag=perform_detail(bad_bytes,bad_name,good_bytes,model_bytes,fps_bytes,good_start,good_length,bad_start,bad_length,aligned)
                comp=frequency_comparison(good_clip,bad_clip)
                st.session_state['detail']={'good':good_clip,'bad':bad_clip,'diag':diag,'comp':comp,'key':detail_key}
        except Exception as exc:
            st.error(f'구간 분석 실패: {exc}')
    detail=st.session_state.get('detail')
    if detail and detail['key']==detail_key:
        st.markdown('#### 악기별 NNLS 추정')
        diag=detail['diag']
        diagnosis_label=f"{diag.get('status','판단 보류')} · 악기 후보: {display_name(diag.get('instrument'))}"
        if diag.get('instrument'):
            st.success(f"**{diagnosis_label}** | 검사 구간 {bad_start:.1f}~{bad_start+bad_length:.1f}초")
        else:
            st.warning(f"**{diagnosis_label}** | 검사 구간 {bad_start:.1f}~{bad_start+bad_length:.1f}초")
        st.caption(f"NNLS 비교 방식: {diag.get('comparison','확인 불가')} · 기준 잔차 {diag.get('reference_residual','–')} · 검사 잔차 {diag.get('fit_residual','–')}")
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
        st.markdown('#### 연주자 청취 확인 · PPT 9쪽의 검증 단계')
        hearing=st.selectbox('이 구간을 실제로 들어본 후 판단',[
            '아직 청취 확인하지 않음','연주자가 의도한 이펙트 변화','음량 조정이 필요한 것으로 들림',
            '잘 들리므로 조정 불필요','악절·편성 차이로 비교 보류',
        ],key=f'hearing_{sig}_{int(bad_start)}_{int(bad_length)}')
        hearing_note=st.text_area('청취 근거 또는 팀원 확인 내용 (선택)',key=f'hearing_note_{sig}_{int(bad_start)}_{int(bad_length)}')
        evidence={'source_audio':bad_name,'start_s':bad_start,'end_s':bad_start+bad_length,
                  'reference_start_s':good_start,'comparison':diag.get('comparison'),
                  'nnls_status':diag.get('status'),'nnls_instrument':diag.get('instrument'),
                  'relative_db':diag.get('relative_db'),
                  'listening_review':hearing,'note':hearing_note}
        st.download_button('📝 구간 청취 검증 기록 JSON 저장',json.dumps(evidence,ensure_ascii=False,indent=2).encode('utf-8'),
                           f'listening_{int(bad_start)}s.json','application/json')
        st.caption('청취 확인은 자동 판정 결과와 구별해 기록합니다. 임시 웹 세션이 종료되기 전에 JSON으로 저장하세요.')
    elif not inspect:
        st.caption('선택한 시작 시간과 길이로 분석 버튼을 누르면 이곳에 그래프와 오디오가 나타납니다.')

with t3:
    st.markdown('### ⑤ 발표 PPT의 통제 실험을 앱에서 직접 재현')
    st.caption('발표자료 4·6쪽의 통제 실험 구조입니다. 기준 분리 트랙을 한 번 합친 뒤 지정 악기만 증폭·감쇠하여 STFT 화면 후보와 NNLS 단독 판정을 비교합니다.')
    examples={
        '변경 없음 (Good와 동일)':'original',
        '베이스 +6 dB':'bass_plus6',
        '보컬 +6 dB':'vocals_plus6',
        '기타 및 건반 +6 dB':'other_plus6',
        '베이스 −6 dB · PPT 6쪽':'bass_minus6',
        '베이스 +3 dB':'bass_plus3',
        '기타 및 건반 −3 dB':'other_minus3',
        '전체 녹음 +6 dB':'all_plus6',
        '베이스와 보컬 동시 +6 dB':'bass_vocals_plus6',
    }
    case=st.selectbox('실험 조건 선택',list(examples))
    if good_bytes is not None:
        st.warning('통제 실험은 내장 Good와 내장 템플릿을 사용합니다. 사용자 교체 Good와 별도의 시험입니다.')
    built_stems=all((ROOT/'samples/stems'/f'{n}.wav').exists() for n in ('drums','bass','vocals','other'))
    extra_stems=None
    if not built_stems:
        st.info('배포 저장소에 데모용 samples/stems 폴더가 없다면 아래 4개 WAV를 한 번에 업로드하세요. 기본 검사 음원 broken_take.mp3를 올릴 필요는 없습니다.')
        demo_upload=st.file_uploader('Good 기준 분리 스템 4개 (drums.wav, bass.wav, vocals.wav, other.wav)',
                                     type=['wav'],accept_multiple_files=True,key='control_stems')
        names={f.name.lower():f.getvalue() for f in demo_upload}
        if set(names)=={'drums.wav','bass.wav','vocals.wav','other.wav'}:
            extra_stems=tuple((n,names[n+'.wav']) for n in ('drums','bass','vocals','other'))
        else:
            st.caption('4개 스템 파일이 모두 업로드되어야 통제 실험을 실행할 수 있습니다.')
    if st.button('▶ 선택한 통제 실험 직접 계산하기',type='primary',use_container_width=True):
        if not built_stems and extra_stems is None:
            st.error('Good 기준의 분리 스템 WAV 4개를 모두 업로드해 주세요.')
        else:
            try:
                with st.spinner('분리 스템을 재합성하고 STFT·NNLS를 새로 계산하고 있습니다.'):
                    outcome,before_wav,after_wav=controlled_remix(examples[case],extra_stems)
                    st.session_state['control']={'case':case,'outcome':outcome,'before':before_wav,'after':after_wav}
            except Exception as exc:
                st.error(f'통제 실험 실패: {exc}')
    control=st.session_state.get('control')
    if control and control['case']==case:
        out=control['outcome'];nn=out['nnls']
        g1,g2,g3=st.columns(3)
        g1.metric('STFT 화면 후보',display_name(out.get('selected')) if out.get('selected') else '표시 없음')
        g2.metric('NNLS 독립 판정',display_name(nn.get('instrument')) if nn.get('instrument') else '판단 보류')
        g3.metric('전체 RMS 차이',f"{out.get('rms_delta_db',0):+.2f} dB")
        tag,desc=candidate_assessment(out)
        st.info(f'**{tag}:** {desc}')
        l,r=st.columns(2)
        with l:
            st.markdown('**원래 합주 8초 듣기**')
            st.audio(control['before'],format='audio/wav')
        with r:
            st.markdown('**변형 합주 8초 듣기**')
            st.audio(control['after'],format='audio/wav')
        st.dataframe(pd.DataFrame([{'악기':display_name(n),'드럼 대비 NNLS 상대 변화 (dB)':v}
                                  for n,v in nn.get('relative_db',{}).items()]),hide_index=True,use_container_width=True)
        st.caption(f"NNLS 상태: {nn.get('status','–')} · 기준 잔차 {nn.get('reference_residual','–')} / 검사 잔차 {nn.get('fit_residual','–')}")
        if case=='베이스 −6 dB · PPT 6쪽':
            st.warning('PPT 6쪽의 사례: STFT 화면 후보가 없어도 NNLS는 베이스 감소를 찾을 수 있습니다. 두 종류의 결과를 혼동하지 마세요.')
        st.caption('이 결과는 지금 선택한 통제 실험을 앱에서 다시 계산한 값입니다. 발표자료에 기록된 과거 실험 수치와 약간 다를 수 있습니다.')
    st.divider()
    st.markdown('#### 새 음원·자기 기준 검사')
    st.caption('새 음원을 올리면 위의 전체 요약·타임라인 분석을 다시 실행하세요. 지난 보고서의 9구간·115초가 새 파일에 고정 적용되지 않습니다.')
    if st.button('🧪 Good를 Good와 비교하는 자기 기준 시험'):
        try:
            with st.spinner('기준 자기 비교를 계산하고 있습니다.'):
                baseline=compare_files(DEFAULT_GOOD,DEFAULT_GOOD,DEFAULT_TEMPLATES,DEFAULT_FPS)
                baseline_timeline=analyze_timeline(DEFAULT_GOOD,DEFAULT_GOOD,DEFAULT_TEMPLATES)
            st.session_state['self_test']={'summary':baseline,'timeline':baseline_timeline}
        except Exception as exc:
            st.error(f'자기 기준 검사 실패: {exc}')
    if 'self_test' in st.session_state:
        self_result=st.session_state['self_test']
        has_single=self_result['summary']['nnls'].get('instrument') is not None
        candidate_count=len(self_result['timeline']['runs'])
        if not has_single and candidate_count==0:
            st.success('자기 기준 검증 완료: NNLS 단일 악기 확정 없음, 전체 녹음 후보 구간 0개')
        else:
            st.warning(f'검토 필요: NNLS 악기 {display_name(self_result["summary"]["nnls"].get("instrument"))}, 구간 {candidate_count}개')


with t4:
    st.markdown('### ⑥ 최종보고서 · PPT 일치성 및 검증 범위')
    st.markdown('#### 발표자료 쪽별 대응')
    st.dataframe(pd.DataFrame([
        {'PPT': '3쪽: 사전 지문/NNLS', '앱': '기준 24지문 로드 및 전체 NNLS 분석', '비고':'기준 생성 시에만 HTDemucs 사용'},
        {'PPT': '4쪽: 겹친 후보', '앱':'통제 실험 탭: 보컬/기타 및 건반 +6dB', '비고':'NNLS 독립 판정과 화면 후보 비교'},
        {'PPT': '5쪽: ±6dB 시험', '앱':'기록 수치 제공 + 일부 통제 실험 재계산', '비고':'5스템 별도 건반 시험의 원자료는 인계본에 없음'},
        {'PPT': '6쪽: 화면/NNLS 불일치', '앱':'베이스 -6dB 통제 실험', '비고':'STFT 후보 없음과 NNLS 검출을 분리'},
        {'PPT': '7쪽: 분석시간', '앱':'기준 학습/검사 경로 설명', '비고':'21.959초 대 0.318초는 기존 측정 기록'},
        {'PPT': '8쪽: 실제 9구간', '앱':'전체 녹음 6·10초 교차 탐색', '비고':'동봉 Broken에서만 9개/115초 재현'},
        {'PPT': '9쪽: 이펙트 청취', '앱':'선택 구간 STFT/음원 재생', '비고':'38~45초, 199~209초, 211~254초'},
        {'PPT': '10쪽: 성과와 한계', '앱':'판단 보류/수동 청취/연속 추정', '비고':'자동 악기 볼륨 보정 기능은 없음'},
    ]),hide_index=True,use_container_width=True)
    st.caption('표의 PPT 번호와 실험 수치는 첨부된 최종발표 파일을 기준으로 작성했습니다. 현재 새 음원을 분석한 결과와 과거 보고서의 기록을 혼동하지 않습니다.')
    st.divider()
    st.markdown('''
**경로 A — 기준 데이터 준비 (사전 수행)**  
Good 합주 → HTDemucs 4스템(드럼·베이스·보컬·기타 및 건반) → STFT 8192 → 422차원 특징 → K-means 6개씩 24개 대표 지문 저장.

**경로 B — 새 합주 검사 (앱 실행)**  
한 대의 마이크로 녹음한 혼합음 → STFT 4096 / 홉 1024의 5대역 변화 → 기존 지문을 이용한 NNLS → 드럼 기준 상대 변화 및 판단 보류 → 시간 구간 표시와 청취.

**모델의 보류 조건**  
악기 상대 변화가 3dB보다 작거나, 1·2위 변화 크기 차이가 1.5dB 미만이거나, NNLS 근사 잔차 비율이 0.45를 초과하면 단일 원인 확정을 피합니다.
''')
    st.markdown('**PPT 6쪽의 화면 표시와 NNLS 판정 비교 (기존 발표자료 기록)**')
    st.dataframe(pd.DataFrame([
        {'입력 변화':'−6 dB','STFT 기반 UI 표시':'2 / 3','NNLS 악기·방향 일치':'3 / 3'},
        {'입력 변화':'−3 dB','STFT 기반 UI 표시':'0 / 3','NNLS 악기·방향 일치':'3 / 3'},
        {'입력 변화':'+3 dB','STFT 기반 UI 표시':'0 / 3','NNLS 악기·방향 일치':'3 / 3'},
        {'입력 변화':'+6 dB','STFT 기반 UI 표시':'3 / 3','NNLS 악기·방향 일치':'3 / 3'},
    ]),hide_index=True,use_container_width=True)
    st.caption('이 12건은 같은 21.5초 스템을 변형한 기존 실험의 기록입니다. 위 통제 실험 탭은 선택한 조건을 새로 계산합니다.')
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
    st.markdown('**실제 연주 내용과 대조한 사례 (첨부 보고서의 기록)**')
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
