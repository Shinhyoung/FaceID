# CLAUDE.md — Face ID 시스템 개발 명세

## 1. 프로젝트 개요

팀원(10명 이하)의 얼굴을 등록하고, Intel RealSense D455 카메라의 실시간 영상에서 누구인지 식별하는 Face ID 시스템을 개발한다.

### 핵심 목표

- 팀원 얼굴 등록 (인당 3~5장 사진)
- 실시간 카메라 영상에서 얼굴 검출 및 식별
- 식별 결과를 화면에 바운딩 박스 + 이름 + 유사도 점수로 표시
- 등록되지 않은 얼굴은 "Unknown"으로 표시

### 개발 환경

| 항목 | 사양 |
|------|------|
| OS | Windows 11 |
| GPU | NVIDIA RTX 5070 (12GB VRAM) |
| 카메라 | Intel RealSense D455 |
| Python | 3.10 ~ 3.12 |
| 추론 엔진 | ONNX Runtime GPU |

---

## 2. 기술 스택 및 모델 상세

### 2.1 얼굴 검출 — SCRFD (InsightFace)

- **모델**: SCRFD-10GF (ONNX 포맷)
- **출처**: InsightFace model zoo (`insightface` 패키지 내장)
- **성능**: WiderFace 벤치마크 Easy/Medium/Hard 전 부문 최고 성능
- **입력**: BGR 이미지 (임의 해상도, 내부에서 리사이즈)
- **출력**: 바운딩 박스 좌표 `[x1, y1, x2, y2]`, 신뢰도 점수, 5-포인트 랜드마크 (양쪽 눈, 코, 양쪽 입꼬리)
- **로드 방법**:
  ```
  insightface.app.FaceAnalysis(name='buffalo_l', allowed_modules=['detection'])
  → 내부적으로 SCRFD ONNX 모델을 자동 다운로드하여 사용
  → ctx_id=0 으로 GPU 사용 지정
  ```

### 2.2 얼굴 임베딩 — AdaFace

- **논문**: "AdaFace: Quality Adaptive Margin for Face Recognition" (CVPR 2022 Oral)
- **GitHub**: https://github.com/mk-minchul/AdaFace
- **사전학습 모델**:
  - **(A) 원본 AdaFace** (GitHub): https://github.com/mk-minchul/AdaFace → pretrained/ 디렉토리에서 다운로드
    - `ir_101_webface4m.ckpt` (IR-101, WebFace4M) — 권장
    - `ir_50_ms1mv2.ckpt` (IR-50, MS1MV2) — 경량 대안
    - 입력 색상 채널: **BGR**
  - **(B) CVLFace** (Hugging Face): `minchul/cvlface_adaface_ir101_webface12m`
    - 입력 색상 채널: **RGB** (원본과 다름에 주의)
- **권장 모델**: 옵션 (A) IR-101 + WebFace4M (12GB VRAM에서 충분히 구동 가능)
- **입력 스펙** (매우 중요 — 모델 출처에 따라 색상 채널이 다름):
  - 크기: `112 x 112 x 3`
  - 색상 채널: 원본 AdaFace = **BGR**, CVLFace = **RGB** (반드시 확인 필요)
  - 정규화: `(pixel / 255.0 - 0.5) / 0.5` → 범위 [-1, 1]
  - 텐서 형태: `[batch, 3, 112, 112]` (CHW 포맷)
  - **검증 방법**: 동일인 사진 2장으로 BGR/RGB 각각 테스트 → 유사도가 더 높은 쪽이 정확한 채널
- **출력**: 512차원 임베딩 벡터 (L2 정규화됨)
- **ONNX 변환**: 사전학습 PyTorch 모델을 `torch.onnx.export`로 ONNX 변환 후 사용
  ```
  dummy_input = torch.randn(1, 3, 112, 112)
  torch.onnx.export(model, dummy_input, "adaface_ir101.onnx",
                     input_names=['input'], output_names=['embedding'],
                     dynamic_axes={'input': {0: 'batch'}, 'embedding': {0: 'batch'}})
  ```

### 2.3 카메라 — Intel RealSense D455

- **SDK**: `pyrealsense2`
- **스트림 설정**:
  - Color: 1280x720, RGB8 또는 BGR8, 30fps
  - Depth: 1280x720, Z16, 30fps (옵션 — 추후 깊이 기반 안티스푸핑에 활용 가능)
- **초기화 패턴**:
  ```
  pipeline = rs.pipeline()
  config = rs.config()
  config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
  config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
  align = rs.align(rs.stream.color)  # depth를 color에 정렬
  pipeline.start(config)
  ```
- **프레임 취득**:
  ```
  frames = pipeline.wait_for_frames()
  aligned = align.process(frames)
  color_frame = aligned.get_color_frame()
  depth_frame = aligned.get_depth_frame()
  color_image = np.asanyarray(color_frame.get_data())  # BGR numpy array
  ```

---

## 3. 프로젝트 구조

```
face_id/
├── CLAUDE.md                    ← 이 문서
├── requirements.txt             ← 의존성 패키지 목록
├── config.yaml                  ← 설정 파일 (임계값, 카메라 해상도 등)
├── models/                      ← ONNX 모델 저장 디렉토리
│   ├── scrfd_10g_bnkps.onnx     ← SCRFD 검출 모델 (자동 다운로드 또는 수동 배치)
│   └── adaface_ir101.onnx       ← AdaFace 임베딩 모델 (변환 후 배치)
├── registered_faces/            ← 팀원별 등록 사진 디렉토리
│   ├── 홍길동/
│   │   ├── 01.jpg
│   │   ├── 02.jpg
│   │   └── 03.jpg
│   └── 김철수/
│       ├── 01.jpg
│       └── 02.jpg
├── src/
│   ├── __init__.py
│   ├── detector.py              ← SCRFD 얼굴 검출 모듈
│   ├── recognizer.py            ← AdaFace 임베딩 추출 모듈
│   ├── face_db.py               ← 얼굴 DB 관리 (등록/저장/로드/비교)
│   ├── camera.py                ← RealSense D455 카메라 제어 모듈
│   ├── align.py                 ← 얼굴 정렬 (랜드마크 기반 affine 변환)
│   ├── visualizer.py            ← 화면 표시 (바운딩 박스, 이름, 점수)
│   └── utils.py                 ← 유틸리티 (이미지 전처리, 코사인 유사도 등)
├── scripts/
│   ├── convert_adaface_to_onnx.py  ← AdaFace PyTorch → ONNX 변환 스크립트
│   ├── register.py              ← 얼굴 등록 CLI 스크립트
│   └── run_camera.py            ← 실시간 카메라 인식 실행 스크립트
├── data/
│   └── face_db.pkl              ← 등록된 얼굴 임베딩 DB 파일
└── tests/
    ├── test_detector.py
    ├── test_recognizer.py
    └── test_face_db.py
```

---

## 4. 모듈별 상세 명세

### 4.1 `src/detector.py` — 얼굴 검출 모듈

**클래스**: `FaceDetector`

| 메서드 | 인자 | 반환값 | 설명 |
|--------|------|--------|------|
| `__init__` | `model_path: str, ctx_id: int = 0, det_thresh: float = 0.5, det_size: tuple = (640, 640)` | — | SCRFD ONNX 모델 로드 및 초기화 |
| `detect` | `image: np.ndarray (BGR)` | `List[DetectedFace]` | 얼굴 검출 수행 |

**DetectedFace (dataclass)**:
```
bbox: np.ndarray          # [x1, y1, x2, y2] float32
score: float              # 검출 신뢰도 (0~1)
landmarks: np.ndarray     # shape (5, 2) — 5-포인트 랜드마크 좌표
```

**구현 노트**:
- 두 가지 방식 중 택일:
  - 방식 1: `insightface.app.FaceAnalysis(name='buffalo_l', allowed_modules=['detection'])` — 자동 모델 다운로드, 간편
  - 방식 2: `insightface.model_zoo.get_model('scrfd_10g_bnkps.onnx')` — 모델 경로 직접 지정, 세밀 제어
  - 권장: 방식 2 (models/ 디렉토리에서 로드하여 배포 시 외부 다운로드 불필요)
- `det_thresh`로 최소 신뢰도 필터링 (기본 0.5)
- `det_size`는 검출 입력 해상도 — 클수록 정확하지만 느림

### 4.2 `src/align.py` — 얼굴 정렬 모듈

**함수**: `align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray`

- 5-포인트 랜드마크를 기준으로 Affine 변환 수행
- 출력: `112 x 112` BGR 이미지
- ArcFace 표준 정렬 좌표 사용 (InsightFace의 `arcface_dst` 템플릿):
  ```
  표준 랜드마크 좌표 (112x112 기준):
  왼쪽 눈:  (38.2946, 51.6963)
  오른쪽 눈: (73.5318, 51.5014)
  코:       (56.0252, 71.7366)
  왼쪽 입꼬리: (41.5493, 92.3655)
  오른쪽 입꼬리: (70.7299, 92.2041)
  ```
- `cv2.estimateAffinePartial2D` 또는 `skimage.transform.SimilarityTransform` 사용

### 4.3 `src/recognizer.py` — 얼굴 임베딩 추출 모듈

**클래스**: `FaceRecognizer`

| 메서드 | 인자 | 반환값 | 설명 |
|--------|------|--------|------|
| `__init__` | `model_path: str` | — | AdaFace ONNX 모델 로드 (onnxruntime GPU) |
| `get_embedding` | `aligned_face: np.ndarray (112x112, BGR)` | `np.ndarray (512,)` | 단일 얼굴 임베딩 추출 |
| `get_embeddings_batch` | `faces: List[np.ndarray]` | `np.ndarray (N, 512)` | 배치 임베딩 추출 |

**전처리 파이프라인 (get_embedding 내부)**:
```
1. 112x112 이미지 수신 (align.py 출력, BGR 포맷)
2. 색상 채널 변환 (모델에 따라):
   - 원본 AdaFace 모델 사용 시: BGR 그대로 사용
   - CVLFace 모델 사용 시: cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
3. float32 변환: image.astype(np.float32)
4. 정규화: (image / 255.0 - 0.5) / 0.5  → 범위 [-1, 1]
5. HWC → CHW 변환: np.transpose(image, (2, 0, 1))
6. 배치 차원 추가: np.expand_dims(image, axis=0)  → shape (1, 3, 112, 112)
7. ONNX Runtime 추론 실행
8. 출력 벡터 L2 정규화: embedding / np.linalg.norm(embedding)
```

**ONNX Runtime 세션 설정**:
```
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
session_options = ort.SessionOptions()
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(model_path, session_options, providers=providers)
```

### 4.4 `src/face_db.py` — 얼굴 DB 관리 모듈

**클래스**: `FaceDatabase`

| 메서드 | 인자 | 반환값 | 설명 |
|--------|------|--------|------|
| `__init__` | `db_path: str = "data/face_db.pkl"` | — | DB 로드 또는 새 DB 생성 |
| `register` | `name: str, embeddings: List[np.ndarray]` | — | 이름과 임베딩 리스트 등록 |
| `identify` | `embedding: np.ndarray, threshold: float` | `Tuple[str, float]` | 가장 유사한 인물과 유사도 반환 |
| `save` | — | — | pickle로 DB 저장 |
| `load` | — | — | pickle로 DB 로드 |
| `remove` | `name: str` | — | 특정 인물 삭제 |
| `list_registered` | — | `List[str]` | 등록된 인물 목록 반환 |

**DB 내부 구조**:
```python
{
    "홍길동": {
        "embeddings": [np.ndarray(512,), ...],   # 등록된 모든 임베딩
        "mean_embedding": np.ndarray(512,),       # 평균 임베딩 (L2 정규화)
        "registered_at": "2026-05-29T10:00:00"
    },
    ...
}
```

**유사도 비교 알고리즘**:
```
1. 입력 임베딩과 모든 등록 인물의 mean_embedding 간 코사인 유사도 계산
   cosine_similarity = np.dot(emb_a, emb_b)  (둘 다 L2 정규화 되어 있으므로)
2. 최대 유사도가 threshold 이상이면 해당 인물 이름 반환
3. threshold 미만이면 ("Unknown", 최대_유사도) 반환
```

### 4.5 `src/camera.py` — RealSense D455 카메라 모듈

**클래스**: `RealSenseCamera`

| 메서드 | 인자 | 반환값 | 설명 |
|--------|------|--------|------|
| `__init__` | `width: int = 1280, height: int = 720, fps: int = 30` | — | 파이프라인 설정 및 시작 |
| `get_frames` | — | `Tuple[np.ndarray, Optional[np.ndarray]]` | (color_bgr, depth_map) 반환 |
| `get_depth_at` | `x: int, y: int, depth_frame` | `float` | 특정 좌표의 깊이값(mm) 반환 |
| `release` | — | — | 파이프라인 종료 |

**구현 노트**:
- `rs.align(rs.stream.color)`로 depth를 color에 정렬
- color 스트림은 `rs.format.bgr8`로 설정하여 OpenCV와 호환
- 카메라 연결 실패 시 예외 처리 필수 (`RuntimeError` 캐치)
- `with` 문 지원 (`__enter__`, `__exit__` 구현)

### 4.6 `src/visualizer.py` — 화면 표시 모듈

**함수**: `draw_results(frame: np.ndarray, results: List[RecognitionResult]) -> np.ndarray`

**RecognitionResult (dataclass)**:
```
bbox: np.ndarray          # [x1, y1, x2, y2]
name: str                 # 식별된 이름 또는 "Unknown"
score: float              # 유사도 점수
depth: Optional[float]    # 깊이값(mm), 사용 시
```

**표시 규칙**:
- 식별 성공: 초록색 바운딩 박스 `(0, 255, 0)` + "이름 (0.85)" 형식
- Unknown: 빨간색 바운딩 박스 `(0, 0, 255)` + "Unknown (0.32)" 형식
- 좌측 상단에 FPS 표시
- 한글 이름 표시를 위해 `PIL.ImageFont`로 한글 폰트 렌더링 사용
  - Windows 기본 한글 폰트: `C:/Windows/Fonts/malgun.ttf` (맑은 고딕)

### 4.7 `src/utils.py` — 유틸리티

| 함수 | 설명 |
|------|------|
| `cosine_similarity(a, b)` | 두 벡터의 코사인 유사도 계산 |
| `l2_normalize(v)` | L2 정규화 |
| `preprocess_for_adaface(face_bgr_112)` | AdaFace 입력 전처리 (정규화 + CHW 변환) |
| `load_config(path)` | config.yaml 로드 |

---

## 5. config.yaml 설정 파일

```yaml
# 카메라 설정
camera:
  width: 1280
  height: 720
  fps: 30
  use_depth: true

# 검출 설정
detection:
  model_path: "models/scrfd_10g_bnkps.onnx"
  det_thresh: 0.5          # 검출 신뢰도 임계값
  det_size: [640, 640]     # 검출 입력 해상도
  ctx_id: 0                # GPU ID (0번 GPU)

# 인식 설정
recognition:
  model_path: "models/adaface_ir101.onnx"
  similarity_threshold: 0.4   # 식별 임계값 (코사인 유사도)
  # 참고: AdaFace는 ArcFace보다 임베딩 분포가 다를 수 있으므로
  #       실제 등록 후 테스트하며 0.3~0.5 범위에서 조정

# DB 설정
database:
  db_path: "data/face_db.pkl"
  registered_faces_dir: "registered_faces"
  min_images_per_person: 3   # 인당 최소 등록 사진 수 (권장)

# 시각화 설정
visualization:
  font_path: "C:/Windows/Fonts/malgun.ttf"
  font_size: 24
  show_fps: true
  show_depth: true
  bbox_thickness: 2
```

---

## 6. 실행 흐름

### 6.1 얼굴 등록 (`scripts/register.py`)

```
실행: python scripts/register.py

1. config.yaml 로드
2. FaceDetector 초기화 (SCRFD)
3. FaceRecognizer 초기화 (AdaFace)
4. FaceDatabase 초기화
5. registered_faces/ 디렉토리 스캔
   └── 각 하위 디렉토리 이름 = 인물 이름
6. 각 인물 디렉토리의 이미지 순회:
   a. 이미지 로드 (cv2.imread → BGR)
   b. 얼굴 검출 (detector.detect)
   c. 검출된 얼굴 1개 확인 (0개 또는 2개 이상이면 경고 후 스킵)
   d. 랜드마크 기반 정렬 (align.align_face → 112x112 BGR)
   e. 임베딩 추출 (recognizer.get_embedding → 512차원)
7. 인물별 임베딩 리스트 + 평균 임베딩 계산 후 DB에 저장
8. face_db.pkl 저장
9. 등록 결과 요약 출력 (인물별 등록 사진 수, 총 등록 인원)
```

**CLI 옵션**:
```
--config    config.yaml 경로 (기본: config.yaml)
--add       특정 인물만 추가 등록 (예: --add 홍길동)
--reset     기존 DB 초기화 후 전체 재등록
```

### 6.2 실시간 카메라 인식 (`scripts/run_camera.py`)

```
실행: python scripts/run_camera.py

1. config.yaml 로드
2. FaceDetector 초기화
3. FaceRecognizer 초기화
4. FaceDatabase 로드 (face_db.pkl)
5. RealSenseCamera 시작
6. 메인 루프:
   a. camera.get_frames() → (color_bgr, depth_map)
   b. detector.detect(color_bgr) → List[DetectedFace]
   c. 각 검출된 얼굴에 대해:
      i.   align.align_face(color_bgr, landmarks) → aligned_112
      ii.  recognizer.get_embedding(aligned_112) → embedding
      iii. face_db.identify(embedding, threshold) → (name, score)
      iv.  (선택) depth_map에서 얼굴 중심의 거리값 취득
   d. visualizer.draw_results(color_bgr, results)
   e. cv2.imshow("Face ID", result_frame)
   f. FPS 계산 및 표시
   g. 'q' 키 입력 시 종료
7. 카메라 및 창 정리
```

**CLI 옵션**:
```
--config       config.yaml 경로
--threshold    유사도 임계값 오버라이드
--no-depth     depth 스트림 비활성화
--record       결과 영상을 파일로 저장 (예: --record output.mp4)
```

---

## 7. 의존성 패키지 (`requirements.txt`)

```
# 카메라
pyrealsense2>=2.55.0

# 얼굴 검출
insightface>=0.7.3
onnxruntime-gpu>=1.17.0

# AdaFace (PyTorch — ONNX 변환 시에만 필요)
torch>=2.0.0
torchvision>=0.15.0

# 이미지 처리
opencv-python>=4.8.0
numpy>=1.24.0
Pillow>=10.0.0

# 유틸리티
PyYAML>=6.0
scikit-learn>=1.3.0       # 선택 — 코사인 유사도 벡터화 비교에 활용
tqdm>=4.65.0              # 등록 시 진행 표시
```

**설치 명령**:
```bash
pip install pyrealsense2
pip install insightface onnxruntime-gpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install opencv-python numpy Pillow PyYAML scikit-learn tqdm
```

> 주의: `onnxruntime-gpu`와 `torch`의 CUDA 버전이 시스템의 CUDA Toolkit과 호환되어야 한다. RTX 5070은 CUDA 12.x 이상 필요.

---

## 8. AdaFace ONNX 변환 절차 (`scripts/convert_adaface_to_onnx.py`)

```
1. AdaFace 공식 리포지토리 클론:
   git clone https://github.com/mk-minchul/AdaFace.git

2. Hugging Face에서 사전학습 모델 다운로드:
   모델: minchul/cvlface_adaface_ir101_webface12m

3. PyTorch 모델 로드:
   - AdaFace의 net.py에서 IR-101 아키텍처 빌드
   - 사전학습 가중치 로드 (state_dict)

4. ONNX 변환:
   - dummy_input: torch.randn(1, 3, 112, 112)
   - torch.onnx.export() 호출
   - dynamic_axes로 배치 차원 동적 설정
   - opset_version=17 명시 필수

5. ONNX 모델 검증:
   - onnx.load() + onnx.checker.check_model()
   - PyTorch 출력과 ONNX Runtime 출력의 차이가 1e-5 이내인지 확인

6. 최적화 (선택):
   - onnxsim (onnx-simplifier)으로 그래프 최적화
   - pip install onnx-simplifier
   - python -m onnxsim adaface_ir101.onnx adaface_ir101_sim.onnx

7. 변환된 모델을 models/ 디렉토리에 배치
```

---

## 9. 에러 처리 및 예외 상황

| 상황 | 처리 방법 |
|------|-----------|
| RealSense 연결 실패 | 재시도 3회 후 에러 메시지와 함께 종료. USB 3.0 포트 확인 안내 |
| 등록 사진에서 얼굴 미검출 | 경고 로그 출력 후 해당 이미지 스킵. 최종적으로 등록된 이미지가 0개면 에러 |
| 등록 사진에서 얼굴 2개 이상 검출 | 경고 로그 출력 후 해당 이미지 스킵 |
| ONNX 모델 파일 없음 | 명확한 에러 메시지 + 다운로드/변환 안내 출력 |
| GPU 메모리 부족 | CUDAExecutionProvider 실패 시 CPUExecutionProvider로 자동 폴백 + 경고 |
| 실시간 인식 중 검출 0 | 정상 동작 — 바운딩 박스 없이 원본 프레임만 표시 |
| face_db.pkl 파일 없음 | 등록 먼저 실행하라는 안내 메시지 |
| 한글 폰트 없음 | 기본 OpenCV 영문 폰트로 폴백 |

---

## 10. 성능 최적화 가이드

### GPU 최적화
- ONNX Runtime의 `CUDAExecutionProvider`에 `device_id: 0` 명시
- 가능하면 배치 추론 활용 (프레임당 여러 얼굴을 한 번에 임베딩 추출)
- `session_options.graph_optimization_level = ORT_ENABLE_ALL`

### 실시간 처리 최적화
- 검출은 매 프레임, 임베딩은 새 검출이 있을 때만 수행
- 이전 프레임 검출 결과와 IoU 기반 트래킹으로 불필요한 재임베딩 방지
- 검출 입력 해상도(`det_size`)를 640x640 → 320x320으로 줄이면 속도 2배 향상 (정확도 소폭 하락)

### 메모리 최적화
- SCRFD + AdaFace ONNX 모델 합산 VRAM 약 1~2GB (12GB 중 여유 충분)
- 등록 인원 10명 × 512차원 = 5120 float32 ≈ 20KB (무시할 수준)

---

## 11. 확장 기능 (선택적 구현)

### 11.1 깊이 기반 안티스푸핑 (Liveness Detection)
- D455의 depth 스트림을 활용하여 2D 사진 공격 방어
- 얼굴 영역의 depth 분산값이 임계값 이하면 평면(사진) → 거부
- 얼굴 중심부 depth 값이 유효 범위(300mm~2000mm) 밖이면 거부

### 11.2 출퇴근 로그
- 식별 성공 시 타임스탬프 + 이름을 CSV/SQLite에 기록
- 동일 인물 재인식 쿨다운 (예: 5분 내 재기록 방지)

### 11.3 웹 UI 관리 도구
- FastAPI + HTML로 등록 사진 업로드, DB 관리, 로그 조회 인터페이스

---

## 12. 테스트 가이드

### 단위 테스트
- `test_detector.py`: 샘플 이미지로 검출 정상 동작 확인 (바운딩 박스, 랜드마크 형태 검증)
- `test_recognizer.py`: 동일인 사진 2장의 임베딩 유사도 > 0.5 확인, 다른 사람 < 0.3 확인
- `test_face_db.py`: 등록 → 식별 → 삭제 흐름 테스트

### 통합 테스트
- 등록 후 실시간 카메라에서 등록 인물 식별 성공률 확인
- 미등록 인물이 "Unknown"으로 정확히 분류되는지 확인
- 여러 사람이 동시에 프레임에 있을 때 각각 올바르게 식별되는지 확인

### 성능 테스트
- 1인 검출+인식 시 FPS 측정 (목표: 25fps 이상)
- 5인 동시 검출+인식 시 FPS 측정 (목표: 15fps 이상)
- GPU VRAM 사용량 모니터링 (목표: 4GB 이하)

---

## 13. 코딩 컨벤션

- Python 3.10+ 타입 힌트 적극 사용
- docstring: Google 스타일
- 로깅: `logging` 모듈 사용 (print 대신)
- 설정값: 하드코딩 금지, 반드시 config.yaml에서 로드
- 데이터 클래스: `@dataclass` 사용
- 경로 처리: `pathlib.Path` 사용
