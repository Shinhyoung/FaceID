"""Intel RealSense D455 카메라 제어 모듈."""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class RealSenseCamera:
    """RealSense D455 컬러 + 정렬된 depth 스트림 래퍼."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        use_depth: bool = True,
        max_retries: int = 3,
    ) -> None:
        import pyrealsense2 as rs  # lazy import

        self._rs = rs
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.use_depth = bool(use_depth)

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
        )
        if self.use_depth:
            config.enable_stream(
                rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
            )

        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                self.profile = self.pipeline.start(config)
                break
            except RuntimeError as exc:
                last_exc = exc
                logger.warning(
                    "RealSense 시작 실패 (%d/%d): %s", attempt, max_retries, exc
                )
                time.sleep(1.0)
        else:
            raise RuntimeError(
                "RealSense D455 연결에 실패했습니다. USB 3.0 포트와 카메라 연결을 "
                f"확인하세요. 마지막 오류: {last_exc}"
            )

        self.align = rs.align(rs.stream.color) if self.use_depth else None
        logger.info(
            "RealSense 시작: %dx%d @ %dfps, depth=%s",
            self.width,
            self.height,
            self.fps,
            self.use_depth,
        )

    # ----------------------------------------------------- context manager
    def __enter__(self) -> "RealSenseCamera":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    # ----------------------------------------------------------- frames
    def get_frames(
        self, timeout_ms: int = 5000
    ) -> tuple[np.ndarray, Optional[object]]:
        """(color_bgr, depth_frame) 반환.

        depth_frame은 pyrealsense2.depth_frame 객체 또는 None.
        get_depth_at() 에 그대로 전달 가능.
        """
        frames = self.pipeline.wait_for_frames(timeout_ms)
        if self.use_depth and self.align is not None:
            frames = self.align.process(frames)

        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("color 프레임 취득 실패")
        color_image = np.asanyarray(color_frame.get_data())

        depth_frame = frames.get_depth_frame() if self.use_depth else None
        if self.use_depth and not depth_frame:
            depth_frame = None
        return color_image, depth_frame

    def get_depth_at(self, x: int, y: int, depth_frame) -> float:
        """좌표 (x, y)의 깊이(mm). 유효하지 않으면 0.0."""
        if depth_frame is None:
            return 0.0
        x = int(np.clip(x, 0, self.width - 1))
        y = int(np.clip(y, 0, self.height - 1))
        try:
            return float(depth_frame.get_distance(x, y) * 1000.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def release(self) -> None:
        try:
            self.pipeline.stop()
            logger.info("RealSense 파이프라인 종료")
        except Exception as exc:  # noqa: BLE001
            logger.warning("RealSense 종료 중 오류: %s", exc)
