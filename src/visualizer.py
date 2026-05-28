"""실시간 인식 결과를 화면에 그리는 시각화 모듈."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    bbox: np.ndarray              # [x1, y1, x2, y2]
    name: str
    score: float
    depth: Optional[float] = None  # mm


_COLOR_KNOWN = (0, 255, 0)    # 초록
_COLOR_UNKNOWN = (0, 0, 255)  # 빨강
_COLOR_FPS = (255, 255, 0)    # 시안


class Visualizer:
    """한글 폰트 캐싱 + PIL 기반 텍스트 렌더링."""

    def __init__(
        self,
        font_path: str | Path = "C:/Windows/Fonts/malgun.ttf",
        font_size: int = 24,
        bbox_thickness: int = 2,
        show_fps: bool = True,
        show_depth: bool = True,
    ) -> None:
        self.font_size = int(font_size)
        self.bbox_thickness = int(bbox_thickness)
        self.show_fps = bool(show_fps)
        self.show_depth = bool(show_depth)
        self._font = None
        try:
            from PIL import ImageFont

            if Path(font_path).exists():
                self._font = ImageFont.truetype(str(font_path), self.font_size)
                logger.info("한글 폰트 로드: %s", font_path)
            else:
                logger.warning(
                    "한글 폰트 파일을 찾을 수 없어 OpenCV 영문 폰트로 폴백: %s",
                    font_path,
                )
        except ImportError:
            logger.warning("PIL 미설치 — OpenCV 영문 폰트로 폴백")

    def _draw_text(
        self,
        frame: np.ndarray,
        text: str,
        org: tuple[int, int],
        color: tuple[int, int, int],
    ) -> np.ndarray:
        """org 좌측 상단 기준으로 텍스트 렌더링."""
        if self._font is None:
            cv2.putText(
                frame,
                text,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
            return frame

        from PIL import Image, ImageDraw

        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        # PIL의 RGB 컬러 — OpenCV(BGR)에서 반전
        rgb_color = (int(color[2]), int(color[1]), int(color[0]))
        draw.text(org, text, font=self._font, fill=rgb_color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def draw_results(
        self,
        frame: np.ndarray,
        results: list[RecognitionResult],
        fps: Optional[float] = None,
    ) -> np.ndarray:
        out = frame.copy()
        for r in results:
            x1, y1, x2, y2 = [int(v) for v in r.bbox]
            is_known = r.name != "Unknown"
            color = _COLOR_KNOWN if is_known else _COLOR_UNKNOWN
            cv2.rectangle(out, (x1, y1), (x2, y2), color, self.bbox_thickness)

            label = f"{r.name} ({r.score:.2f})"
            if self.show_depth and r.depth is not None and r.depth > 0:
                label += f"  {r.depth / 1000.0:.2f}m"

            text_y = max(0, y1 - self.font_size - 4)
            out = self._draw_text(out, label, (x1, text_y), color)

        if self.show_fps and fps is not None:
            out = self._draw_text(out, f"FPS: {fps:.1f}", (10, 10), _COLOR_FPS)
        return out


def draw_results(
    frame: np.ndarray,
    results: list[RecognitionResult],
    visualizer: Optional[Visualizer] = None,
    fps: Optional[float] = None,
) -> np.ndarray:
    """편의 함수 — 기본 설정 Visualizer로 렌더링."""
    vis = visualizer or Visualizer()
    return vis.draw_results(frame, results, fps=fps)
