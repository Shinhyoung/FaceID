"""FaceRecognizer 통합 테스트.

SCRFD + AdaFace ONNX 모델 및 동일인 2장의 샘플 이미지가 필요하다.
샘플은 registered_faces/<이름>/ 디렉토리에서 자동으로 가져온다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCRFD = ROOT / "models" / "scrfd_10g_bnkps.onnx"
ADAFACE = ROOT / "models" / "adaface_ir101.onnx"
SAMPLE_DIR = ROOT / "registered_faces"


def _two_same_person_images() -> tuple[Path, Path] | None:
    if not SAMPLE_DIR.exists():
        return None
    for person in SAMPLE_DIR.iterdir():
        if not person.is_dir():
            continue
        imgs = sorted(
            [p for p in person.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        if len(imgs) >= 2:
            return imgs[0], imgs[1]
    return None


def _two_diff_person_images() -> tuple[Path, Path] | None:
    if not SAMPLE_DIR.exists():
        return None
    picks: list[Path] = []
    for person in SAMPLE_DIR.iterdir():
        if not person.is_dir():
            continue
        imgs = sorted(
            [p for p in person.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        if imgs:
            picks.append(imgs[0])
        if len(picks) >= 2:
            return picks[0], picks[1]
    return None


@pytest.mark.skipif(
    not (SCRFD.exists() and ADAFACE.exists()), reason="모델 파일 미존재"
)
def test_same_person_similarity_higher_than_different():
    import cv2

    from src.align import align_face
    from src.detector import FaceDetector
    from src.recognizer import FaceRecognizer
    from src.utils import cosine_similarity

    same = _two_same_person_images()
    diff = _two_diff_person_images()
    if same is None or diff is None:
        pytest.skip("동일인 / 다른 인물 샘플이 부족합니다.")

    detector = FaceDetector(model_path=SCRFD, ctx_id=-1)
    recognizer = FaceRecognizer(model_path=ADAFACE, input_color="BGR", ctx_id=-1)

    def embed(path: Path) -> np.ndarray:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        faces = detector.detect(img)
        assert faces, f"{path} 에서 얼굴 미검출"
        aligned = align_face(img, faces[0].landmarks, 112)
        return recognizer.get_embedding(aligned)

    a1, a2 = same
    b1, b2 = diff
    same_sim = cosine_similarity(embed(a1), embed(a2))
    diff_sim = cosine_similarity(embed(b1), embed(b2))
    print(f"same={same_sim:.3f}  diff={diff_sim:.3f}")
    assert same_sim > diff_sim, "동일인 유사도가 다른 인물 유사도보다 높아야 함"
