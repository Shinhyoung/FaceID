"""FaceDatabase 단위 테스트 — 외부 모델 불필요."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.face_db import FaceDatabase
from src.utils import cosine_similarity, l2_normalize


def _random_unit(rng: np.random.Generator, dim: int = 512) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return l2_normalize(v)


def test_l2_normalize_and_cosine():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(512).astype(np.float32)
    u = l2_normalize(v)
    assert abs(float(np.linalg.norm(u)) - 1.0) < 1e-5
    # 동일 벡터 코사인 = 1
    assert abs(cosine_similarity(u, u) - 1.0) < 1e-5
    # 반대 부호 코사인 = -1
    assert abs(cosine_similarity(u, -u) + 1.0) < 1e-5


def test_register_identify_remove(tmp_path: Path | None = None):
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    db_path = tmp_path / "face_db.pkl"
    rng = np.random.default_rng(42)

    alice_base = _random_unit(rng)
    bob_base = _random_unit(rng)
    # Alice 등록용 — 베이스 주변에 약간 노이즈 추가
    alice_embs = [l2_normalize(alice_base + 0.05 * _random_unit(rng)) for _ in range(5)]
    bob_embs = [l2_normalize(bob_base + 0.05 * _random_unit(rng)) for _ in range(5)]

    db = FaceDatabase(db_path=db_path)
    db.register("Alice", alice_embs)
    db.register("Bob", bob_embs)
    db.save()

    # 재로드 확인
    db2 = FaceDatabase(db_path=db_path)
    assert sorted(db2.list_registered()) == ["Alice", "Bob"]

    # Alice 본인 임베딩 → Alice 식별
    query = l2_normalize(alice_base + 0.05 * _random_unit(rng))
    name, score = db2.identify(query, threshold=0.5)
    assert name == "Alice", f"기대 Alice, 실제 {name} (score={score:.3f})"
    assert score > 0.5

    # 완전 무관한 벡터 → Unknown
    unknown = _random_unit(rng)
    name, _ = db2.identify(unknown, threshold=0.99)
    assert name == "Unknown"

    # 제거 후 식별 실패
    db2.remove("Alice")
    assert "Alice" not in db2.list_registered()
    name, _ = db2.identify(query, threshold=0.5)
    assert name != "Alice"


def test_empty_db_returns_unknown():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as td:
        db = FaceDatabase(db_path=Path(td) / "empty.pkl")
        name, score = db.identify(_random_unit(rng), threshold=0.4)
        assert name == "Unknown"
        assert score == 0.0


if __name__ == "__main__":
    test_l2_normalize_and_cosine()
    test_register_identify_remove()
    test_empty_db_returns_unknown()
    print("test_face_db: OK")
