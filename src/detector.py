"""SCRFD 기반 얼굴 검출 모듈."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """검출된 얼굴 정보."""

    bbox: np.ndarray          # [x1, y1, x2, y2] float32
    score: float              # 검출 신뢰도 (0~1)
    landmarks: np.ndarray     # (5, 2) 5-포인트 랜드마크


class FaceDetector:
    """SCRFD ONNX 모델 기반 얼굴 검출기.

    insightface의 model_zoo를 이용해 ONNX 파일을 직접 로드한다.
    GPU 사용을 우선하고, 실패 시 CPU로 자동 폴백한다.
    """

    def __init__(
        self,
        model_path: str | Path,
        ctx_id: int = 0,
        det_thresh: float = 0.5,
        det_size: tuple[int, int] = (640, 640),
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"SCRFD 모델 파일을 찾을 수 없습니다: {model_path}\n"
                f"InsightFace 모델 zoo에서 scrfd_10g_bnkps.onnx 를 다운로드 후 "
                f"models/ 디렉토리에 배치하세요."
            )

        # 로컬 import — onnxruntime/insightface 가 옵션 의존성이라 lazy 로드
        from insightface.model_zoo import model_zoo

        self.det_thresh = float(det_thresh)
        self.det_size = tuple(det_size)
        self.ctx_id = int(ctx_id)

        logger.info("SCRFD 모델 로드: %s", model_path)
        self.model = model_zoo.get_model(str(model_path))
        # prepare: GPU 사용 지정, 입력 해상도 설정
        try:
            self.model.prepare(
                ctx_id=self.ctx_id,
                det_thresh=self.det_thresh,
                input_size=self.det_size,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU 초기화 실패, CPU로 폴백: %s", exc)
            self.ctx_id = -1
            self.model.prepare(
                ctx_id=-1,
                det_thresh=self.det_thresh,
                input_size=self.det_size,
            )

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        """얼굴 검출.

        Args:
            image: BGR uint8 이미지.

        Returns:
            검출된 얼굴 리스트. 신뢰도가 det_thresh 미만은 자동 제외.
        """
        if image is None or image.size == 0:
            return []

        # insightface 1.x: SCRFD.detect(img, input_size=None, max_num=0, metric='default')
        # 임계값은 prepare(det_thresh=...) 시 self.model.det_thresh 로 설정됨.
        bboxes, kpss = self.model.detect(image, input_size=self.det_size)
        results: list[DetectedFace] = []
        if bboxes is None or len(bboxes) == 0:
            return results

        for i, bbox in enumerate(bboxes):
            # SCRFD detect 출력: [x1, y1, x2, y2, score]
            x1, y1, x2, y2, score = bbox.tolist()
            landmarks = (
                kpss[i].astype(np.float32)
                if kpss is not None
                else np.zeros((5, 2), dtype=np.float32)
            )
            results.append(
                DetectedFace(
                    bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                    score=float(score),
                    landmarks=landmarks,
                )
            )
        return results
