"""5-포인트 랜드마크 기반 얼굴 정렬 모듈."""
from __future__ import annotations

import cv2
import numpy as np

# ArcFace / InsightFace 표준 112x112 정렬 템플릿
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],   # 왼쪽 눈
        [73.5318, 51.5014],   # 오른쪽 눈
        [56.0252, 71.7366],   # 코
        [41.5493, 92.3655],   # 왼쪽 입꼬리
        [70.7299, 92.2041],   # 오른쪽 입꼬리
    ],
    dtype=np.float32,
)


def _estimate_similarity_transform(
    src: np.ndarray, dst: np.ndarray
) -> np.ndarray:
    """Umeyama 알고리즘 기반 2D 유사 변환 행렬 추정.

    OpenCV의 estimateAffinePartial2D 는 RANSAC 기반이라 5점 입력에서 불안정할
    수 있어, scikit-image와 동일한 로직을 직접 구현한다.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num = src.shape[0]
    dim = src.shape[1]

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    A = dst_demean.T @ src_demean / num
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1

    T = np.eye(dim + 1, dtype=np.float64)
    U, S, Vt = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.eye(dim, dim + 1, dtype=np.float32)
    if rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            T[:dim, :dim] = U @ Vt
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ Vt
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ Vt

    var_src = src_demean.var(axis=0).sum()
    scale = 1.0 / var_src * (S @ d) if var_src > 0 else 1.0
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean)
    T[:dim, :dim] *= scale

    return T[:dim, :].astype(np.float32)


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    output_size: int = 112,
) -> np.ndarray:
    """5-포인트 랜드마크를 ArcFace 표준 좌표로 정렬.

    Args:
        image: 원본 BGR 이미지.
        landmarks: shape (5, 2) — 왼쪽 눈, 오른쪽 눈, 코, 왼쪽 입꼬리, 오른쪽 입꼬리.
        output_size: 출력 정사각 크기 (기본 112).

    Returns:
        정렬된 BGR uint8 이미지, shape (output_size, output_size, 3).
    """
    landmarks = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    if output_size == 112:
        dst = ARCFACE_DST
    else:
        scale = output_size / 112.0
        dst = ARCFACE_DST * scale

    M = _estimate_similarity_transform(landmarks, dst)
    aligned = cv2.warpAffine(
        image,
        M,
        (output_size, output_size),
        borderValue=0.0,
        flags=cv2.INTER_LINEAR,
    )
    return aligned
