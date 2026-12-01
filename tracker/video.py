"""Leitura de vídeo com redução de resolução.

Usado pelo gabarito e pela avaliação, para que os dois vejam os frames
exatamente no mesmo tamanho (senão as caixas não seriam comparáveis).
Segue a mesma regra do main.py: reduz para `width` se o vídeo for maior.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: Path
    fps: float
    total: int          # número de frames (estimativa do container)
    width: int          # tamanho de processamento (já reduzido)
    height: int


def open_video(path: Path, width: int = 640) -> tuple[cv2.VideoCapture, VideoInfo, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Não consegui abrir o vídeo: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = width / w if width and w > width else 1.0
    info = VideoInfo(
        path=path,
        fps=cap.get(cv2.CAP_PROP_FPS) or 30,
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(round(w * scale)),
        height=int(round(h * scale)),
    )
    return cap, info, scale


def iter_frames(path: Path, width: int = 640, max_frames: int = 0) -> Iterator[np.ndarray]:
    cap, info, scale = open_video(path, width)
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and n >= max_frames):
                break
            if scale != 1.0:
                frame = cv2.resize(frame, (info.width, info.height), interpolation=cv2.INTER_AREA)
            n += 1
            yield frame
    finally:
        cap.release()
