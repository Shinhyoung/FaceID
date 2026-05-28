"""Face ID 시스템 공용 유틸리티."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


def l2_normalize(vec: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """벡터의 L2 정규화."""
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / (norm + eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """두 벡터의 코사인 유사도."""
    a = np.asarray(a, dtype=np.float32).flatten()
    b = np.asarray(b, dtype=np.float32).flatten()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return float(np.dot(a, b) / denom)


def preprocess_for_adaface(
    face_112: np.ndarray, input_color: str = "BGR"
) -> np.ndarray:
    """AdaFace 입력 전처리.

    Args:
        face_112: 정렬된 112x112x3 BGR 이미지 (uint8).
        input_color: "BGR"이면 그대로, "RGB"면 변환.

    Returns:
        shape (1, 3, 112, 112), [-1, 1] 범위의 float32 텐서.
    """
    import cv2

    if face_112.shape[:2] != (112, 112):
        raise ValueError(
            f"AdaFace 입력은 112x112 이어야 합니다. 입력 shape={face_112.shape}"
        )
    img = face_112
    if input_color.upper() == "RGB":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32)
    img = (img / 255.0 - 0.5) / 0.5
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img.astype(np.float32)


def load_config(path: str | Path) -> dict[str, Any]:
    """config.yaml 로드."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일이 없습니다: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
