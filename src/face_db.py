"""얼굴 임베딩 DB 관리 모듈."""
from __future__ import annotations

import logging
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

from .utils import l2_normalize

logger = logging.getLogger(__name__)


class FaceDatabase:
    """팀원별 얼굴 임베딩 DB.

    내부 구조:
        {
            "이름": {
                "embeddings": List[np.ndarray(512,)],
                "mean_embedding": np.ndarray(512,),  # L2 정규화됨
                "registered_at": str (ISO8601),
            },
            ...
        }
    """

    def __init__(self, db_path: str | Path = "data/face_db.pkl") -> None:
        self.db_path = Path(db_path)
        self.data: dict[str, dict] = {}
        if self.db_path.exists():
            self.load()
        else:
            logger.info("새 얼굴 DB 생성: %s", self.db_path)

    # ------------------------------------------------------------------ I/O
    def save(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.db_path.open("wb") as f:
            pickle.dump(self.data, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("얼굴 DB 저장: %s (인원 %d)", self.db_path, len(self.data))

    def load(self) -> None:
        with self.db_path.open("rb") as f:
            self.data = pickle.load(f)
        logger.info("얼굴 DB 로드: %s (인원 %d)", self.db_path, len(self.data))

    # --------------------------------------------------------------- 등록 / 삭제
    def register(self, name: str, embeddings: list[np.ndarray]) -> None:
        if not embeddings:
            raise ValueError(f"'{name}' 등록 임베딩이 비어있습니다.")
        embs = [l2_normalize(np.asarray(e, dtype=np.float32)) for e in embeddings]
        mean_emb = l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))
        self.data[name] = {
            "embeddings": embs,
            "mean_embedding": mean_emb,
            "registered_at": datetime.now().isoformat(timespec="seconds"),
        }
        logger.info("'%s' 등록: 임베딩 %d개", name, len(embs))

    def remove(self, name: str) -> None:
        if name in self.data:
            del self.data[name]
            logger.info("'%s' 삭제 완료", name)
        else:
            logger.warning("'%s' 가 DB에 없어 삭제할 수 없습니다.", name)

    def list_registered(self) -> list[str]:
        return sorted(self.data.keys())

    def __len__(self) -> int:
        return len(self.data)

    # ----------------------------------------------------------------- 식별
    def identify(
        self, embedding: np.ndarray, threshold: float
    ) -> tuple[str, float]:
        """가장 유사한 인물 식별.

        Args:
            embedding: L2 정규화된 입력 임베딩.
            threshold: 코사인 유사도 임계값.

        Returns:
            (이름, 유사도). threshold 미만이면 ("Unknown", 최대유사도).
            DB가 비어있으면 ("Unknown", 0.0).
        """
        if not self.data:
            return ("Unknown", 0.0)

        emb = l2_normalize(np.asarray(embedding, dtype=np.float32)).flatten()
        names = list(self.data.keys())
        means = np.stack(
            [self.data[n]["mean_embedding"].flatten() for n in names], axis=0
        )
        sims = means @ emb  # (N,)
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        if best_score >= threshold:
            return (names[best_idx], best_score)
        return ("Unknown", best_score)
