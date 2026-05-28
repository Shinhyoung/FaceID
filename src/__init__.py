"""Face ID 시스템 코어 패키지."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _register_cudnn_dll_dir() -> None:
    """PyTorch 번들 cuDNN 9 DLL 경로를 Windows DLL 검색 경로에 추가.

    onnxruntime-gpu 1.26+ 는 cudnn64_9.dll 을 시스템 PATH에서 찾는데,
    별도 cuDNN 9 설치가 없으면 CUDA EP 초기화에 실패한다. 같은 머신에
    PyTorch 가 cuDNN 9.x 를 번들로 가지고 있으면 그 경로를 등록해
    추가 설치 없이 CUDA 실행이 가능해진다.
    """
    if sys.platform != "win32":
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if not torch_lib.exists():
        return
    if not (torch_lib / "cudnn64_9.dll").exists():
        return
    try:
        os.add_dll_directory(str(torch_lib))
    except (AttributeError, OSError):
        pass


_register_cudnn_dll_dir()
