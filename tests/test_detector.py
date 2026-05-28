"""FaceDetector 통합 테스트.

SCRFD ONNX 모델과 샘플 얼굴 이미지가 있을 때만 의미가 있다.
모델/이미지가 없으면 자동으로 스킵된다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "scrfd_10g_bnkps.onnx"
SAMPLE_DIR = ROOT / "registered_faces"


def _find_sample_image() -> Path | None:
    if not SAMPLE_DIR.exists():
        return None
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in SAMPLE_DIR.rglob(ext):
            return p
    return None


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="SCRFD 모델 미존재")
def test_detect_on_blank_image_returns_empty():
    from src.detector import FaceDetector

    detector = FaceDetector(model_path=MODEL_PATH, ctx_id=-1)  # CPU 강제
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = detector.detect(blank)
    assert isinstance(faces, list)
    assert len(faces) == 0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="SCRFD 모델 미존재")
def test_detect_on_sample_image():
    import cv2

    sample = _find_sample_image()
    if sample is None:
        pytest.skip("registered_faces 에 샘플 이미지가 없습니다.")

    from src.detector import FaceDetector

    detector = FaceDetector(model_path=MODEL_PATH, ctx_id=-1)
    data = np.fromfile(str(sample), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert image is not None

    faces = detector.detect(image)
    assert len(faces) >= 1
    f = faces[0]
    assert f.bbox.shape == (4,)
    assert f.landmarks.shape == (5, 2)
    assert 0.0 <= f.score <= 1.0
