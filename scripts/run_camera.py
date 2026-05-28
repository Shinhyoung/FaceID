"""실시간 RealSense D455 카메라 얼굴 인식 메인 스크립트."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.align import align_face
from src.camera import RealSenseCamera
from src.detector import FaceDetector
from src.face_db import FaceDatabase
from src.recognizer import FaceRecognizer
from src.utils import load_config
from src.visualizer import RecognitionResult, Visualizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_camera")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="유사도 임계값 오버라이드 (기본은 config.yaml 의 값).",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="depth 스트림 비활성화.",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="결과 영상을 mp4로 저장.",
    )
    return parser.parse_args()


def build_writer(
    path: Path, width: int, height: int, fps: int
) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps, (width, height))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    cam_cfg = cfg["camera"]
    det_cfg = cfg["detection"]
    rec_cfg = cfg["recognition"]
    db_cfg = cfg["database"]
    vis_cfg = cfg["visualization"]

    use_depth = bool(cam_cfg.get("use_depth", True)) and not args.no_depth
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(rec_cfg.get("similarity_threshold", 0.4))
    )

    db_path = ROOT / db_cfg["db_path"]
    if not db_path.exists():
        print(
            f"얼굴 DB가 없습니다: {db_path}\n"
            f"먼저 'python scripts/register.py' 로 등록을 실행하세요."
        )
        sys.exit(1)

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
    if len(db) == 0:
        logger.warning("DB가 비어있습니다 — 모든 얼굴이 Unknown 으로 표시됩니다.")

    visualizer = Visualizer(
        font_path=vis_cfg.get("font_path", "C:/Windows/Fonts/malgun.ttf"),
        font_size=int(vis_cfg.get("font_size", 24)),
        bbox_thickness=int(vis_cfg.get("bbox_thickness", 2)),
        show_fps=bool(vis_cfg.get("show_fps", True)),
        show_depth=bool(vis_cfg.get("show_depth", True)),
    )

    writer: Optional[cv2.VideoWriter] = None
    window_name = "Face ID"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    with RealSenseCamera(
        width=int(cam_cfg.get("width", 1280)),
        height=int(cam_cfg.get("height", 720)),
        fps=int(cam_cfg.get("fps", 30)),
        use_depth=use_depth,
    ) as camera:
        if args.record:
            writer = build_writer(
                args.record, camera.width, camera.height, camera.fps
            )
            logger.info("녹화 시작: %s", args.record)

        fps_t0 = time.time()
        fps_count = 0
        fps_value = 0.0

        try:
            while True:
                color_bgr, depth_frame = camera.get_frames()

                faces = detector.detect(color_bgr)
                results: list[RecognitionResult] = []
                if faces:
                    aligned_list = [
                        align_face(color_bgr, f.landmarks, 112) for f in faces
                    ]
                    embs = recognizer.get_embeddings_batch(aligned_list)
                    for f, emb in zip(faces, embs):
                        name, score = db.identify(emb, threshold=threshold)
                        depth_mm: Optional[float] = None
                        if use_depth and depth_frame is not None:
                            cx = int((f.bbox[0] + f.bbox[2]) / 2)
                            cy = int((f.bbox[1] + f.bbox[3]) / 2)
                            depth_mm = camera.get_depth_at(cx, cy, depth_frame)
                        results.append(
                            RecognitionResult(
                                bbox=f.bbox,
                                name=name,
                                score=score,
                                depth=depth_mm,
                            )
                        )

                out = visualizer.draw_results(color_bgr, results, fps=fps_value)
                cv2.imshow(window_name, out)
                if writer is not None:
                    writer.write(out)

                # FPS 계산 — 1초마다 업데이트
                fps_count += 1
                now = time.time()
                if now - fps_t0 >= 1.0:
                    fps_value = fps_count / (now - fps_t0)
                    fps_t0 = now
                    fps_count = 0

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
