"""AdaFace ONNX 기반 얼굴 임베딩 추출 모듈."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .utils import l2_normalize

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """AdaFace ONNX 임베딩 추출기.

    원본 AdaFace (GitHub) 모델은 BGR 입력, CVLFace (HuggingFace) 모델은 RGB
    입력이 필요하므로 input_color 인자로 명시한다.
    """

    def __init__(
        self,
        model_path: str | Path,
        input_color: str = "BGR",
        ctx_id: int = 0,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"AdaFace ONNX 모델을 찾을 수 없습니다: {model_path}\n"
                f"scripts/convert_adaface_to_onnx.py 를 실행하여 ONNX로 변환 후 "
                f"models/ 디렉토리에 배치하세요."
            )

        import onnxruntime as ort

        self.input_color = input_color.upper()
        if self.input_color not in {"BGR", "RGB"}:
            raise ValueError(f"input_color 는 'BGR' 또는 'RGB' 이어야 합니다: {input_color}")

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        if ctx_id >= 0:
            providers = [
                ("CUDAExecutionProvider", {"device_id": int(ctx_id)}),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        logger.info("AdaFace 모델 로드: %s (color=%s)", model_path, self.input_color)
        try:
            self.session = ort.InferenceSession(
                str(model_path), sess_options=session_options, providers=providers
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("CUDA 세션 생성 실패, CPU로 폴백: %s", exc)
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        logger.info(
            "AdaFace providers=%s, input=%s, output=%s",
            self.session.get_providers(),
            self.input_name,
            self.output_name,
        )

    def _preprocess(self, face_112: np.ndarray) -> np.ndarray:
        if face_112.shape[:2] != (112, 112):
            raise ValueError(
                f"입력은 112x112 이어야 합니다. shape={face_112.shape}"
            )
        img = face_112
        if self.input_color == "RGB":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32)
        img = (img / 255.0 - 0.5) / 0.5
        img = np.transpose(img, (2, 0, 1))
        return img

    def get_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """단일 정렬 얼굴 임베딩 추출 (L2 정규화)."""
        tensor = self._preprocess(aligned_face)
        tensor = np.expand_dims(tensor, axis=0).astype(np.float32)
        out = self.session.run([self.output_name], {self.input_name: tensor})[0]
        emb = out[0]
        return l2_normalize(emb)

    def get_embeddings_batch(self, faces: list[np.ndarray]) -> np.ndarray:
        """배치 임베딩 추출. 반환 shape: (N, 512), 각 행 L2 정규화."""
        if not faces:
            return np.zeros((0, 512), dtype=np.float32)
        tensors = np.stack([self._preprocess(f) for f in faces], axis=0).astype(
            np.float32
        )
        out = self.session.run([self.output_name], {self.input_name: tensors})[0]
        return l2_normalize(out)
