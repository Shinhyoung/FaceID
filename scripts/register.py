"""팀원 얼굴 등록 CLI 스크립트.

registered_faces/<이름>/*.jpg|png 구조의 사진들을 스캔하여
각 인물의 임베딩을 추출/평균화한 후 data/face_db.pkl 에 저장한다.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# 패키지 경로 등록
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.align import align_face
from src.detector import FaceDetector
from src.face_db import FaceDatabase
from src.recognizer import FaceRecognizer
from src.utils import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("register")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--add",
        type=str,
        default=None,
        help="특정 인물만 추가/갱신 등록 (디렉토리 이름).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="기존 DB 초기화 후 전체 재등록.",
    )
    return parser.parse_args()


def collect_person_dirs(root: Path, only: str | None) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"등록 사진 디렉토리가 없습니다: {root}")
    dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if only:
        dirs = [d for d in dirs if d.name == only]
        if not dirs:
            raise FileNotFoundError(
                f"--add {only} 에 해당하는 디렉토리가 {root} 에 없습니다."
            )
    return dirs


def list_images(person_dir: Path) -> list[Path]:
    return sorted(
        [p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    )


def register_person(
    name: str,
    images: list[Path],
    detector: FaceDetector,
    recognizer: FaceRecognizer,
    min_required: int,
) -> list[np.ndarray]:
    embeddings: list[np.ndarray] = []
    for img_path in images:
        # 한글 경로 안전 로드
        try:
            data = np.fromfile(str(img_path), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] 이미지 로드 실패: %s (%s)", name, img_path.name, exc)
            continue
        if image is None:
            logger.warning("[%s] 이미지 디코드 실패: %s", name, img_path.name)
            continue

        faces = detector.detect(image)
        if len(faces) == 0:
            logger.warning("[%s] 얼굴 미검출: %s — 스킵", name, img_path.name)
            continue
        if len(faces) > 1:
            logger.warning(
                "[%s] 얼굴 %d개 검출: %s — 스킵 (한 명만 있는 사진을 사용하세요)",
                name,
                len(faces),
                img_path.name,
            )
            continue

        face = faces[0]
        aligned = align_face(image, face.landmarks, output_size=112)
        emb = recognizer.get_embedding(aligned)
        embeddings.append(emb)

    if not embeddings:
        logger.error("[%s] 유효한 임베딩이 0개 — 등록 실패", name)
    elif len(embeddings) < min_required:
        logger.warning(
            "[%s] 등록 임베딩 %d개 (권장 최소 %d개 미만) — 인식 정확도가 떨어질 수 있음",
            name,
            len(embeddings),
            min_required,
        )
    return embeddings


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    det_cfg = cfg["detection"]
    rec_cfg = cfg["recognition"]
    db_cfg = cfg["database"]

    faces_dir = ROOT / db_cfg["registered_faces_dir"]
    db_path = ROOT / db_cfg["db_path"]
    min_required = int(db_cfg.get("min_images_per_person", 3))

    detector = FaceDetector(
        model_path=ROOT / det_cfg["model_path"],
        ctx_id=int(det_cfg.get("ctx_id", 0)),
        det_thresh=float(det_cfg.get("det_thresh", 0.5)),
        det_size=tuple(det_cfg.get("det_size", [640, 640])),
    )
    recognizer = FaceRecognizer(
        model_path=ROOT / rec_cfg["model_path"],
        input_color=str(rec_cfg.get("input_color", "BGR")),
        ctx_id=int(rec_cfg.get("ctx_id", 0)),
    )

    db = FaceDatabase(db_path=db_path)
    if args.reset:
        logger.info("DB 초기화 (--reset)")
        db.data.clear()

    person_dirs = collect_person_dirs(faces_dir, only=args.add)
    logger.info("등록 대상 %d 명", len(person_dirs))

    summary: list[tuple[str, int]] = []
    for person_dir in tqdm(person_dirs, desc="등록"):
        name = person_dir.name
        imgs = list_images(person_dir)
        if not imgs:
            logger.warning("[%s] 이미지 없음 — 스킵", name)
            continue
        embs = register_person(name, imgs, detector, recognizer, min_required)
        if embs:
            db.register(name, embs)
            summary.append((name, len(embs)))

    db.save()

    print("\n=== 등록 요약 ===")
    print(f"DB 경로: {db_path}")
    print(f"총 등록 인원: {len(db)}")
    for n, c in summary:
        print(f"  - {n}: {c} 장")
    print("================")


if __name__ == "__main__":
    main()
