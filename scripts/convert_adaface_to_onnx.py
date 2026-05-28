"""AdaFace PyTorch 사전학습 체크포인트를 ONNX로 변환.

사전 준비:
    1) git clone https://github.com/mk-minchul/AdaFace.git
       (또는 AdaFace의 net.py 만 가져와 PYTHONPATH 에 추가)
    2) pretrained 디렉토리에서 사용할 ckpt 다운로드, 예:
       - ir_101_webface4m.ckpt
       - ir_50_ms1mv2.ckpt
    3) 본 스크립트 실행:
       python scripts/convert_adaface_to_onnx.py \
           --adaface-root /path/to/AdaFace \
           --arch ir_101 \
           --ckpt /path/to/ir_101_webface4m.ckpt \
           --output models/adaface_ir101.onnx
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("convert_adaface")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adaface-root",
        type=Path,
        required=True,
        help="AdaFace 리포지토리 루트 (net.py 포함 디렉토리).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="ir_101",
        choices=["ir_18", "ir_34", "ir_50", "ir_101"],
        help="AdaFace 아키텍처.",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="사전학습 .ckpt 경로.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/adaface_ir101.onnx"),
        help="ONNX 저장 경로.",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="onnx-simplifier 로 그래프 최적화 수행.",
    )
    return parser.parse_args()


def load_adaface_model(adaface_root: Path, arch: str, ckpt_path: Path):
    """AdaFace net.py 의 build_model 을 호출해 PyTorch 모델 생성."""
    import torch

    sys.path.insert(0, str(adaface_root.resolve()))
    try:
        import net  # type: ignore
    except ImportError as exc:
        raise ImportError(
            f"AdaFace net.py 를 import 할 수 없습니다. --adaface-root 가 올바른지 확인하세요: {adaface_root}"
        ) from exc

    logger.info("AdaFace 모델 빌드: %s", arch)
    model = net.build_model(arch)

    logger.info("체크포인트 로드: %s", ckpt_path)
    state = torch.load(str(ckpt_path), map_location="cpu")
    # AdaFace 공식 ckpt 구조: {"state_dict": {"model.xxx": tensor, ...}}
    if isinstance(state, dict) and "state_dict" in state:
        raw_sd = state["state_dict"]
    else:
        raw_sd = state
    cleaned = {}
    for k, v in raw_sd.items():
        nk = k
        for prefix in ("model.", "module."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        cleaned[nk] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        logger.warning("누락 키 %d 개: %s ...", len(missing), missing[:5])
    if unexpected:
        logger.warning("예상치 못한 키 %d 개: %s ...", len(unexpected), unexpected[:5])

    model.eval()
    return model


def export_onnx(model, output: Path, opset: int) -> None:
    import torch

    output.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, 112, 112, dtype=torch.float32)

    logger.info("ONNX 변환 시작 → %s (opset=%d)", output, opset)
    torch.onnx.export(
        model,
        dummy_input,
        str(output),
        input_names=["input"],
        output_names=["embedding"],
        opset_version=opset,
        dynamic_axes={
            "input": {0: "batch"},
            "embedding": {0: "batch"},
        },
    )
    logger.info("ONNX 저장 완료")


def verify_onnx(model, onnx_path: Path) -> None:
    import onnx
    import onnxruntime as ort
    import torch

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    logger.info("onnx.checker 통과")

    x = np.random.randn(2, 3, 112, 112).astype(np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x))
    if isinstance(torch_out, tuple):
        torch_out = torch_out[0]
    torch_out = torch_out.cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": x})[0]

    diff = float(np.max(np.abs(torch_out - ort_out)))
    logger.info("PyTorch vs ONNX 최대 절대 오차: %.3e", diff)
    if diff > 1e-3:
        logger.warning("출력 차이가 큽니다(>1e-3). 동작 검증을 권장합니다.")


def maybe_simplify(onnx_path: Path) -> None:
    try:
        import onnx
        from onnxsim import simplify
    except ImportError:
        logger.warning("onnx-simplifier 미설치 — 단순화 건너뜀")
        return

    logger.info("onnx-simplifier 로 최적화 중...")
    model = onnx.load(str(onnx_path))
    simplified, ok = simplify(model)
    if not ok:
        logger.warning("simplify 실패 — 원본 유지")
        return
    onnx.save(simplified, str(onnx_path))
    logger.info("simplify 완료")


def main() -> None:
    args = parse_args()
    model = load_adaface_model(args.adaface_root, args.arch, args.ckpt)
    export_onnx(model, args.output, args.opset)
    verify_onnx(model, args.output)
    if args.simplify:
        maybe_simplify(args.output)
    logger.info("변환 완료: %s", args.output)


if __name__ == "__main__":
    main()
