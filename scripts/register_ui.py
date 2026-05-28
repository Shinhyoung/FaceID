"""Tkinter 기반 얼굴 등록 UI.

흐름:
    1) 이름 입력
    2) [캡쳐] 버튼으로 현재 프레임 얼굴을 정렬·임베딩하여 보관 (썸네일 표시)
    3) 충분히 캡쳐했으면 [등록] 버튼으로 face_db.pkl 에 저장
    4) [실시간 인식 시작] 버튼으로 본 UI 종료 후 run_camera.py 실행
"""
from __future__ import annotations

import logging
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.align import align_face
from src.camera import RealSenseCamera
from src.detector import FaceDetector
from src.face_db import FaceDatabase
from src.recognizer import FaceRecognizer
from src.utils import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("register_ui")


PREVIEW_W = 800
PREVIEW_H = 450
THUMB_SIZE = 96


class RegisterApp:
    def __init__(self, root: tk.Tk, cfg: dict) -> None:
        self.root = root
        self.cfg = cfg

        # (원본 BGR 풀 프레임, 임베딩) 쌍을 함께 보관해서
        # 등록 시점에 registered_faces/<이름>/ 폴더에 jpg로도 저장한다.
        self.captures: list[tuple[np.ndarray, np.ndarray]] = []
        self.thumb_images: list[ImageTk.PhotoImage] = []  # GC 방지 참조
        self.last_frame: np.ndarray | None = None
        self.last_faces: list = []
        self.preview_imgtk: ImageTk.PhotoImage | None = None
        self.cam: RealSenseCamera | None = None

        self._build_models()
        self._build_ui()
        self._start_camera()
        self._refresh_registered_list()
        self._tick()

    # ----------------------------------------------------------- 초기화
    def _build_models(self) -> None:
        det_cfg = self.cfg["detection"]
        rec_cfg = self.cfg["recognition"]
        db_cfg = self.cfg["database"]

        self.detector = FaceDetector(
            model_path=ROOT / det_cfg["model_path"],
            ctx_id=int(det_cfg.get("ctx_id", 0)),
            det_thresh=float(det_cfg.get("det_thresh", 0.5)),
            det_size=tuple(det_cfg.get("det_size", [640, 640])),
        )
        self.recognizer = FaceRecognizer(
            model_path=ROOT / rec_cfg["model_path"],
            input_color=str(rec_cfg.get("input_color", "BGR")),
            ctx_id=int(rec_cfg.get("ctx_id", 0)),
        )
        self.db = FaceDatabase(db_path=ROOT / db_cfg["db_path"])

    def _start_camera(self) -> None:
        cam_cfg = self.cfg["camera"]
        self.cam = RealSenseCamera(
            width=int(cam_cfg.get("width", 1280)),
            height=int(cam_cfg.get("height", 720)),
            fps=int(cam_cfg.get("fps", 30)),
            use_depth=False,  # 등록 단계에서는 depth 불필요
        )

    # ------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.root.title("FaceID 등록")
        self.root.geometry(f"{PREVIEW_W + 40}x{PREVIEW_H + 300}")

        # 상단: 이름 입력 + 액션 버튼
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="이름:").pack(side="left")
        self.name_var = tk.StringVar()
        self.name_entry = ttk.Entry(top, textvariable=self.name_var, width=24)
        self.name_entry.pack(side="left", padx=(4, 12))
        self.name_entry.focus_set()

        ttk.Button(top, text="캡쳐 (Space)", command=self.on_capture).pack(
            side="left", padx=2
        )
        ttk.Button(top, text="등록", command=self.on_register).pack(
            side="left", padx=2
        )
        ttk.Button(top, text="캡쳐 초기화", command=self.on_clear_captures).pack(
            side="left", padx=2
        )
        ttk.Button(top, text="실시간 인식 시작", command=self.on_run_camera).pack(
            side="right", padx=2
        )

        # 카메라 미리보기
        self.preview_label = tk.Label(
            self.root, bg="black", width=PREVIEW_W, height=PREVIEW_H
        )
        self.preview_label.pack(padx=8, pady=4)

        # 캡쳐 썸네일 영역
        thumb_box = ttk.LabelFrame(self.root, text="캡쳐된 얼굴", padding=4)
        thumb_box.pack(fill="x", padx=8, pady=4)
        self.thumb_frame = ttk.Frame(thumb_box)
        self.thumb_frame.pack(fill="x")

        # 등록된 인원 + 상태
        bottom = ttk.Frame(self.root, padding=8)
        bottom.pack(fill="x")

        self.registered_var = tk.StringVar(value="등록 인원: (없음)")
        ttk.Label(
            bottom, textvariable=self.registered_var, wraplength=PREVIEW_W
        ).pack(fill="x")

        self.status_var = tk.StringVar(value="이름을 입력하고 카메라 앞에서 [캡쳐] 를 누르세요.")
        status_lbl = ttk.Label(
            bottom, textvariable=self.status_var, foreground="#0066cc"
        )
        status_lbl.pack(fill="x", pady=(6, 0))

        # 키바인딩
        self.root.bind("<space>", lambda e: self.on_capture())
        self.root.bind("<Return>", lambda e: self.on_register())
        self.root.bind("<Escape>", lambda e: self.on_quit())
        self.root.protocol("WM_DELETE_WINDOW", self.on_quit)

    # -------------------------------------------------- 카메라 프레임 루프
    def _tick(self) -> None:
        try:
            if self.cam is None:
                return
            color, _ = self.cam.get_frames(timeout_ms=1000)
            self.last_frame = color
            faces = self.detector.detect(color)
            self.last_faces = faces

            disp = color.copy()
            for f in faces:
                x1, y1, x2, y2 = [int(v) for v in f.bbox]
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    disp,
                    f"{f.score:.2f}",
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            # 미리보기 크기로 리사이즈
            h, w = disp.shape[:2]
            scale = min(PREVIEW_W / w, PREVIEW_H / h)
            disp = cv2.resize(
                disp, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
            )
            img_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            self.preview_imgtk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
            self.preview_label.configure(image=self.preview_imgtk)
        except Exception as exc:  # noqa: BLE001
            logger.warning("tick 오류: %s", exc)
        finally:
            self.root.after(33, self._tick)

    # ---------------------------------------------------------- 액션
    def on_capture(self) -> None:
        if self.last_frame is None:
            return
        n = len(self.last_faces)
        if n == 0:
            self.status_var.set("⚠ 얼굴이 검출되지 않았습니다. 카메라 앞으로 이동하세요.")
            return
        if n > 1:
            self.status_var.set(
                f"⚠ 얼굴 {n}개 검출 — 한 명만 프레임에 있게 해주세요."
            )
            return

        face = self.last_faces[0]
        aligned = align_face(self.last_frame, face.landmarks, 112)
        emb = self.recognizer.get_embedding(aligned)
        # 원본 풀 프레임은 등록 시점에 디스크로 함께 저장
        self.captures.append((self.last_frame.copy(), emb))

        # 썸네일
        thumb = cv2.resize(aligned, (THUMB_SIZE, THUMB_SIZE))
        img = Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))
        photo = ImageTk.PhotoImage(img)
        self.thumb_images.append(photo)

        cell = ttk.Frame(self.thumb_frame)
        cell.pack(side="left", padx=2)
        tk.Label(cell, image=photo, borderwidth=1, relief="solid").pack()
        tk.Label(cell, text=f"#{len(self.captures)}").pack()

        min_imgs = int(self.cfg["database"].get("min_images_per_person", 3))
        cur = len(self.captures)
        hint = "✓ [등록] 가능" if cur >= min_imgs else f"권장 최소 {min_imgs}장"
        self.status_var.set(f"캡쳐 {cur}장 — {hint}")

    def on_clear_captures(self) -> None:
        self.captures.clear()
        self.thumb_images.clear()
        for w in self.thumb_frame.winfo_children():
            w.destroy()
        self.status_var.set("캡쳐 초기화됨.")

    def _save_capture_images(self, name: str, frames: list[np.ndarray]) -> Path:
        """원본 풀 프레임을 registered_faces/<name>/cap_NNN.jpg 로 저장.

        덮어쓰기인 경우 기존 cap_*.jpg 만 삭제하고 다른 파일은 건드리지 않는다.
        한글 경로에서도 안전하도록 cv2.imencode + Path.write_bytes 사용.
        """
        faces_root = ROOT / self.cfg["database"].get(
            "registered_faces_dir", "registered_faces"
        )
        person_dir = faces_root / name
        person_dir.mkdir(parents=True, exist_ok=True)
        # 기존 cap_*.jpg 정리
        for old in person_dir.glob("cap_*.jpg"):
            try:
                old.unlink()
            except OSError as exc:
                logger.warning("기존 파일 삭제 실패 %s: %s", old, exc)

        for i, frame in enumerate(frames, start=1):
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                logger.warning("jpg 인코딩 실패 (idx=%d)", i)
                continue
            (person_dir / f"cap_{i:03d}.jpg").write_bytes(buf.tobytes())
        return person_dir

    def on_register(self) -> None:
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("입력 오류", "이름을 입력하세요.")
            self.name_entry.focus_set()
            return
        if not self.captures:
            messagebox.showwarning("캡쳐 없음", "먼저 [캡쳐] 버튼으로 얼굴을 추가하세요.")
            return

        if name in self.db.list_registered():
            if not messagebox.askyesno(
                "덮어쓰기 확인",
                f"'{name}' 은 이미 등록되어 있습니다. 새 임베딩 + 사진으로 덮어쓸까요?",
            ):
                return

        frames = [f for f, _ in self.captures]
        embeddings = [e for _, e in self.captures]
        count = len(embeddings)

        self.db.register(name, embeddings)
        self.db.save()
        save_dir = self._save_capture_images(name, frames)

        self.on_clear_captures()
        self.name_var.set("")
        self._refresh_registered_list()
        rel = save_dir.relative_to(ROOT) if save_dir.is_relative_to(ROOT) else save_dir
        self.status_var.set(
            f"✓ [{name}] 등록 완료 ({count}장 → {rel}). 총 {len(self.db)}명"
        )
        self.name_entry.focus_set()

    def on_run_camera(self) -> None:
        if not self.db.list_registered():
            if not messagebox.askyesno(
                "DB 비어있음",
                "등록된 인원이 없습니다. 모든 얼굴이 Unknown 으로 표시됩니다. 계속할까요?",
            ):
                return
        if not messagebox.askyesno(
            "확인",
            "실시간 인식 창을 새로 띄우고 등록 UI 는 종료합니다. 진행할까요?",
        ):
            return

        # 카메라 점유 해제 후 run_camera 실행
        self._shutdown_camera()
        try:
            subprocess.Popen(
                [sys.executable, str(ROOT / "scripts" / "run_camera.py")],
                cwd=str(ROOT),
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("실행 실패", f"run_camera.py 실행 실패: {exc}")
        self.root.destroy()

    def on_quit(self) -> None:
        self._shutdown_camera()
        self.root.destroy()

    # --------------------------------------------------------- 유틸
    def _refresh_registered_list(self) -> None:
        names = self.db.list_registered()
        if not names:
            self.registered_var.set("등록 인원: (없음)")
        else:
            self.registered_var.set(f"등록 인원 ({len(names)}명): {' / '.join(names)}")

    def _shutdown_camera(self) -> None:
        if self.cam is not None:
            try:
                self.cam.release()
            except Exception as exc:  # noqa: BLE001
                logger.warning("카메라 해제 오류: %s", exc)
            self.cam = None


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    root = tk.Tk()
    RegisterApp(root, cfg)
    root.mainloop()


if __name__ == "__main__":
    main()
