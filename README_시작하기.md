# Sound Balance Lab — 합주 밸런스 최종 웹 앱

첨부된 **설계최종보고서.docx**와 **합주 밸런스 최종발표**의 최종 알고리즘을 사용하고, **합주_밸런스_UI_개발_인계.zip**에 들어 있는 검증된 계산 코드를 연결한 Streamlit 웹 앱입니다.

## 1. 구성 및 파일의 역할

| 경로 | 설명 |
|---|---|
| `app.py` | 웹 UI: 업로드, 결과, 이벤트별 청취, STFT, 바이올린, PNG/JSON |
| `app_helpers.py` | 오디오 잘라 듣기, 그래프, 결과 다운로드 |
| `band_balance_analyzer_v2.py` | 인계받은 STFT 5대역 엔진 |
| `band_balance_templates.py` | 인계받은 422차원/24지문 NNLS 엔진 |
| `scripts/` | 제공된 전체·구간 분석 및 검증 스크립트 |
| `reference/reference_mix.wav` | 21.5초 정상 합주 기준(분리된 스템을 합산한 기록) |
| `reference/band_templates.npz` | 기준 합주에서 미리 만들어진 NNLS 지문 |
| `reference/band_fingerprints.json` | 악기별 대역 지문 |
| `samples/broken_take.mp3` | 동봉된 4분 29초 실제 합주 검사 음원 |
| `samples/expected/` | 인계 문서의 기존 검증 기록(실시간 분석 결과 아님) |
| `sample_presentation_result.png` | 실제 동봉 녹음 38~45초의 STFT·바이올린 예시 |

## 2. Windows VS Code에서 실행

1. ZIP을 **모두 압축 풀기**하고, VS Code에서 `app.py`가 있는 폴더를 엽니다.
2. 상단 **Terminal → New Terminal**을 선택합니다.
3. Python 3.12 환경을 권장합니다. Windows에 `py -3.12`가 설치되어 있다면 다음과 같이 실행합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Python 3.12 명령이 없다면 설치 후 위 명령을 다시 실행하세요. 정상 실행 시 브라우저에서 `http://localhost:8501`로 접속합니다.

## 3. Streamlit Cloud 배포

1. GitHub에서 새로운 저장소(예: `band-balance-final`)를 생성합니다.
2. 압축을 푼 **이 폴더 안의 파일과 폴더를 모두** GitHub 루트에 업로드합니다. 특히 **`reference` 폴더와 `scripts` 폴더를 빠뜨리면 실행되지 않습니다.** ZIP 자체를 업로드하는 것은 안 됩니다.
3. `https://share.streamlit.io`에서 **Deploy a public app from GitHub** 선택.
4. 저장소: `(내 ID)/band-balance-final`, Branch: `main`, Main file path: `app.py`.
5. Advanced settings에서 Python `3.12` 선택 후 Deploy.
6. 배포된 주소를 팀원에게 전달합니다. 별도 Python 설치 없이 사용 가능합니다.

기존 v4 Streamlit 주소를 유지하고 싶다면 기존 GitHub 저장소의 같은 이름 파일을 교체하고 **`app_helpers.py`, `reference/`, `scripts/`, `samples/` 등의 필요한 신규 파일도 정확한 경로로 추가**해야 합니다. 실수를 줄이려면 새로운 저장소에서 먼저 검증하기를 권장합니다.

**주의:** 이 인계본에는 실제 합주 녹음이 포함되어 있습니다. 공개 GitHub 저장소에 올리기 전 **곡과 녹음의 공개·배포 권한**을 팀에서 확인하세요. 공개하면 누구나 소스를 확인할 수 있습니다.

## 4. 사용법

- 왼쪽에서 `동봉된 실제 합주`를 선택하고 **전체 합주 요약 분석**을 누릅니다. RMS, STFT 대역, NNLS 결과가 나타납니다.
- **전체 녹음 6초·10초 교차 탐색**을 누르면 모델이 검토할 구간을 나열합니다.
- 두 번째 탭에서 구간을 선택하거나 시간을 직접 입력하세요. 4개의 입력칸은 같은 크기입니다.
- **이 구간 STFT · NNLS · 바이올린 분석**을 누르면 선택 구간 오디오, STFT, 바이올린, PNG 저장이 표시됩니다.
- 세 번째 탭에서 보고서의 판정 기준과 기존 시험 결과를 확인합니다.

### 참고: Good 변경

기본 지문은 내장 Good 녹음과 함께 학습된 고정 세트입니다. 기준 Good 음원만 임의로 변경하면 NNLS가 잘못된 설명을 할 수 있으므로 **새 Good, 그 Good에서 학습한 NNLS NPZ, 대역 지문 JSON 세 가지를 함께** 입력해야 합니다.

## 5. 원리·판정 범위

- **사전 경로 A:** Good를 HTDemucs로 4스템으로 나누고 STFT 8192, 422차원 특징을 4×6=24개 지문으로 저장. 웹앱은 이미 제공된 학습 결과를 사용합니다.
- **실행 경로 B:** 단일 마이크의 혼합음에서 STFT 4096/홉 1024로 5대역 특징을 계산하고, 지문 행렬의 비음수 조합을 NNLS로 추정합니다.
- **드럼 기준:** 비교할 때 드럼 계수의 공통 변화량을 빼서 상대 변화를 계산합니다.
- **검토 기준:** NNLS 상대 추정 |Δ| ≥3dB, 1~2위 변화 격차 ≥1.5dB, 기준·검사 잔차 ≤0.45. 낮은 신뢰도·두 악기 동시 변화는 단일 악기 판정을 보류합니다.
- **구간 검출:** 6초와 10초 창의 악기 및 방향이 5초 이상 일치할 때 후보로 표시합니다.
- **바이올린 플롯:** 구간 STFT의 대역별 에너지 분포를 Good와 검사 음원에서 표시합니다. 이는 **추가 UI 시각화이며 악기 지문 추정의 직접 증거는 아닙니다.** 두 음원의 연주 구간/악기 편성이 다르면 차이가 생길 수 있습니다.
- **미구현:** 실시간 하드웨어 음량 조절, 원음 스템 자동 복원, 믹스 자동 교정, 음질 손상 복구.

## 6. 확인된 테스트

인계 자료의 원본 검사에서 테스트 9개 통과. 정상 기준 자기 자신과 비교하면 0구간, 동봉된 Broken에서는 **9개 구간 합계 115초**, 전체 요약의 RMS 약 +7.58dB가 재현되었습니다. 이 값은 기본 제공 데이터에 관한 결과이지 새 사용자 음원의 정확도를 보장하지 않습니다.

개발자 테스트:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.verify_samples
```

Streamlit 앱 화면은 이 생성 환경에 Streamlit 패키지를 설치할 네트워크가 없어 실제 브라우저 동작을 검증하지 못했습니다. Python 소스 컴파일과 원본 NNLS·STFT 분석 및 그래프 생성은 실행하여 확인했습니다.
