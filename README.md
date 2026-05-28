# FaceID

Intel RealSense D455 카메라의 실시간 영상에서 팀원(10명 이하)의 얼굴을 검출·식별하는 Face ID 시스템.
SCRFD(검출) + AdaFace/ArcFace(임베딩) + ONNX Runtime GPU 추론 기반이며, Tkinter 기반 등록 UI와 실시간 인식 CLI를 제공한다.

## 주요 기능

- **얼굴 검출**: InsightFace SCRFD-10G ONNX (WiderFace 최고 성능 모델)
- **얼굴 임베딩**: AdaFace IR-101 (CVPR 2022 Oral) — 동일 전처리의 InsightFace ArcFace(`w600k_r50`) 로 대체 가능
- **카메라**: Intel RealSense D455 컬러 + depth 정렬 (1280×720 @ 30fps)
- **등록**: GUI(Tkinter)에서 이름 입력 → 라이브 캡쳐 → 원본 풀 프레임을 `registered_faces/<이름>/` 에 저장, 임베딩은 `data/face_db.pkl` 에 저장
- **실시간 인식**: SCRFD → 5-포인트 랜드마크 정렬 → 임베딩 → 코사인 유사도 → 화면에 바운딩 박스 + 한글 이름 + 점수 + (선택) depth 거리 표시
- **GPU 가속**: ONNX Runtime CUDA EP, PyTorch 번들 cuDNN 9 DLL 자동 등록

## 시스템 요구사항

| 항목 | 사양 |
|------|------|
| OS | Windows 11 (Linux 도 동작하나 RealSense / cuDNN 설치는 별도) |
| GPU | NVIDIA, CUDA 12.x + cuDNN 9.x (PyTorch 2.x 가 cuDNN 9 를 번들하므로 별도 설치 불필요) |
| 카메라 | Intel RealSense D455 (USB 3.0 권장) |
| Python | 3.10 ~ 3.13 |

검증 환경: Windows 11, RTX 5070, Python 3.13.5, onnxruntime-gpu 1.26.0, PyTorch 2.10+cu128, insightface 1.0.1.

## 빠른 시작

### 1. 의존성 설치

```powershell
pip install -r requirements.txt
```

`onnxruntime-gpu` 와 (옵션) `onnxruntime` 이 동시에 설치되면 CPU 패키지가 GPU 패키지를 가려 CUDA 가속이 안 된다. GPU 미동작 시:

```powershell
pip uninstall -y onnxruntime
pip install --force-reinstall --no-deps onnxruntime-gpu
```

### 2. 모델 준비

#### (a) SCRFD — InsightFace `buffalo_l` 묶음을 자동 다운로드 후 복사

```powershell
python -c "from insightface.app import FaceAnalysis; a = FaceAnalysis(name='buffalo_l'); a.prepare(ctx_id=0)"
copy "$env:USERPROFILE\.insightface\models\buffalo_l\det_10g.onnx" models\scrfd_10g_bnkps.onnx
```

#### (b) AdaFace ONNX — 두 옵션

- **B-1. 정식 AdaFace** (CLAUDE.md 명세 권장): [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) 리포 클론 + 사전학습 ckpt 다운로드 (`ir_101_webface4m.ckpt`) → 본 리포의 변환 스크립트 실행:
  ```powershell
  python scripts\convert_adaface_to_onnx.py --adaface-root <AdaFace_repo_path> --arch ir_101 --ckpt <ckpt_path> --output models\adaface_ir101.onnx
  ```
  `config.yaml` 의 `recognition.input_color` 를 원본 AdaFace 면 `BGR`, CVLFace 모델이면 `RGB` 로 맞춘다.

- **B-2. ArcFace 대체** (즉시 동작 확인용): `buffalo_l` 의 `w600k_r50.onnx` 는 AdaFace 와 동일한 전처리(BGR, `(x/255-0.5)/0.5`)·동일한 512-d 출력이므로 그대로 끼울 수 있다.
  ```powershell
  copy "$env:USERPROFILE\.insightface\models\buffalo_l\w600k_r50.onnx" models\adaface_ir101.onnx
  ```

### 3. 얼굴 등록

#### GUI (권장)

```powershell
python scripts\register_ui.py
```

| 단축키 | 동작 |
|--------|------|
| Space  | 현재 프레임 캡쳐 (얼굴이 정확히 1명일 때만) |
| Enter  | 입력한 이름으로 등록 (`face_db.pkl` + `registered_faces/<이름>/cap_NNN.jpg`) |
| Esc / 창 닫기 | 카메라 해제 후 종료 |
| [실시간 인식 시작] | 등록 UI 종료 → `run_camera.py` 새 창 실행 |

자세를 살짝 바꿔가며 3–5장 캡쳐 후 등록. 같은 이름 재등록 시 덮어쓰기 확인 다이얼로그가 뜬다.

#### CLI (대량 사진 일괄 등록)

```
registered_faces/
  ├── 홍길동/01.jpg 02.jpg ...
  └── 김철수/01.jpg 02.jpg ...
```

```powershell
python scripts\register.py              # 전체 등록
python scripts\register.py --add 홍길동  # 특정 인물만
python scripts\register.py --reset      # DB 초기화 후 전체 재등록
```

### 4. 실시간 인식

```powershell
python scripts\run_camera.py
python scripts\run_camera.py --threshold 0.35   # 유사도 임계값 오버라이드
python scripts\run_camera.py --no-depth         # depth 스트림 비활성화
python scripts\run_camera.py --record out.mp4   # mp4 녹화
```

- 식별 성공: 초록 박스 + `이름 (점수)`
- 미등록: 빨간 박스 + `Unknown (점수)`
- 좌상단에 FPS, (옵션) 얼굴 중심부 거리(m) 표시
- `q` 또는 `Esc` 로 종료

## 프로젝트 구조

```
faceid/
├── CLAUDE.md                   ← 개발 명세
├── README.md                   ← 본 문서
├── requirements.txt
├── config.yaml                 ← 카메라 / 모델 / 임계값 / 시각화 설정
├── models/                     ← ONNX 모델 (gitignore — 별도 준비)
│   ├── scrfd_10g_bnkps.onnx
│   └── adaface_ir101.onnx
├── registered_faces/           ← 인당 캡쳐 사진 (gitignore — 개인정보)
│   └── <이름>/cap_NNN.jpg
├── data/
│   └── face_db.pkl             ← 이름 → 임베딩 매핑 (gitignore)
├── src/
│   ├── __init__.py             ← PyTorch 번들 cuDNN DLL 자동 등록
│   ├── utils.py                ← 코사인 유사도, L2 정규화, 전처리, config 로더
│   ├── detector.py             ← FaceDetector (SCRFD)
│   ├── align.py                ← 5-포인트 랜드마크 → 112×112 ArcFace 표준 정렬 (Umeyama)
│   ├── recognizer.py           ← FaceRecognizer (AdaFace/ArcFace ONNX, GPU)
│   ├── face_db.py              ← FaceDatabase (register/identify/remove/save/load)
│   ├── camera.py               ← RealSenseCamera (depth align, context manager)
│   └── visualizer.py           ← 바운딩 박스 + 한글 이름 PIL 렌더링
├── scripts/
│   ├── convert_adaface_to_onnx.py
│   ├── register.py             ← 사진 디렉토리 일괄 등록
│   ├── register_ui.py          ← Tkinter 등록 GUI
│   └── run_camera.py           ← 실시간 인식
└── tests/
    ├── test_face_db.py         ← 순수 단위 테스트 (모델 불필요)
    ├── test_detector.py        ← SCRFD 모델 존재 시 자동 실행
    └── test_recognizer.py      ← 동일인 > 다른인 유사도 검증
```

## 설정 (`config.yaml`)

| 키 | 기본값 | 설명 |
|----|--------|------|
| `camera.width / height / fps` | 1280 / 720 / 30 | RealSense 컬러·depth 스트림 |
| `camera.use_depth` | true | depth 정렬 + 얼굴 거리 표시 |
| `detection.model_path` | `models/scrfd_10g_bnkps.onnx` | SCRFD ONNX 경로 |
| `detection.det_thresh` | 0.5 | 검출 최소 신뢰도 |
| `detection.det_size` | `[640, 640]` | 검출 입력 해상도 (작을수록 빠름) |
| `detection.ctx_id` | 0 | GPU 인덱스 (-1 = CPU) |
| `recognition.model_path` | `models/adaface_ir101.onnx` | 임베딩 ONNX 경로 |
| `recognition.input_color` | `BGR` | 원본 AdaFace=BGR, CVLFace=RGB |
| `recognition.similarity_threshold` | 0.4 | 코사인 유사도 임계값 (실제 등록 후 0.3–0.5 사이에서 조정) |
| `database.db_path` | `data/face_db.pkl` | pickle 위치 |
| `database.min_images_per_person` | 3 | 권장 최소 등록 사진 수 |
| `visualization.font_path` | `C:/Windows/Fonts/malgun.ttf` | 한글 폰트 |

## 성능 노트

- SCRFD + AdaFace ONNX 합산 VRAM ≈ 1–2GB (12GB 중 여유 충분)
- 검출 입력 해상도(`det_size`)를 640→320 으로 줄이면 속도 약 2배 향상, 정확도는 소폭 하락
- 다인 동시 인식 시 임베딩은 배치(`get_embeddings_batch`)로 1회 호출

## 트러블슈팅

| 증상 | 원인 / 해결 |
|------|-------------|
| `Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA 12.*` | onnxruntime-gpu 1.26+ 가 cuDNN 9 DLL 을 못 찾음. PyTorch 2.x 가 깔려 있으면 `src/__init__.py` 가 자동으로 `<torch>/lib` 경로를 등록하므로 별도 설치 불필요. PyTorch 미사용 환경이라면 `pip install nvidia-cudnn-cu12` 후 DLL 경로를 PATH 에 추가 |
| `onnxruntime` (CPU) 와 `onnxruntime-gpu` 가 동시 설치 | 같은 `onnxruntime` 모듈명을 공유해 충돌 → `pip uninstall -y onnxruntime` 후 `pip install --force-reinstall --no-deps onnxruntime-gpu` |
| RealSense `RuntimeError` 연결 실패 | USB 3.0 포트 확인. `RealSenseCamera` 가 3회 재시도 후 명확한 메시지 출력 |
| 등록 사진에서 얼굴 미검출/2개 이상 | 해당 사진 스킵 + 경고 로그. UI 에서는 캡쳐 자체가 거부됨 |
| 한글 이름 폴더에서 `cv2.imwrite` 실패 | 본 리포는 `cv2.imencode` + `Path.write_bytes` 사용하므로 영향 없음 |
| 본인이 자꾸 Unknown | `recognition.similarity_threshold` 를 0.35 등으로 낮춤. 반대로 오인식이 잦으면 0.45+ 로 상향 |

## 테스트

```powershell
python tests\test_face_db.py
pytest tests\                  # SCRFD/AdaFace 모델이 있으면 detector/recognizer 도 실행
```

## 모델 출처 / 라이선스

- **SCRFD-10G** — InsightFace [model zoo](https://github.com/deepinsight/insightface) (Apache 2.0 / 비상업)
- **AdaFace** — [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) (MIT)
- **ArcFace w600k_r50** — InsightFace `buffalo_l` 번들. 상용 사용 시 InsightFace 라이선스 확인 필요.

모델 파일은 본 리포에 포함되지 않으며 사용자가 위 절차로 별도 준비한다.
