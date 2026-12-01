"""Etapa clássica 3: seguir o animal já confirmado sem chamar a IA.

Cada cachorro confirmado pela IA vira um `Track`, que usa um tracker do
OpenCV (CSRT ou KCF) para acompanhar o retângulo frame a frame.
"""

import itertools

import cv2
import numpy as np

from .classifier import Detection
from .geometry import Box, area, clip_box, iou


def create_cv_tracker(kind: str):
    """Cria um tracker do OpenCV. Precisa do pacote opencv-contrib-python.

    Dependendo da versão do OpenCV, os trackers ficam em `cv2` ou `cv2.legacy`.
    """
    name = f"Tracker{kind.upper()}_create"
    for module in (cv2, getattr(cv2, "legacy", None)):
        if module is not None and hasattr(module, name):
            return getattr(module, name)()
    raise RuntimeError(
        f"Tracker '{kind}' não encontrado. Instale opencv-contrib-python "
        "(e desinstale opencv-python se estiver instalado junto)."
    )


def compute_hsv_histogram(frame: np.ndarray, box: Box) -> np.ndarray | None:
    """Histograma 3D (H, S, V) do recorte; incluir V garante suporte a vídeos P&B."""
    fh, fw = frame.shape[:2]
    x, y, w, h = clip_box(box, fw, fh)
    if w < 4 or h < 4:
        return None
    hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


class Track:
    _ids = itertools.count(1)

    def __init__(self, frame: np.ndarray, det: Detection, kind: str):
        self.id = next(Track._ids)
        self.kind = kind
        self.misses = 0
        self.classical_reconfirms = 0
        self.ref_hist: np.ndarray | None = None
        self._start(frame, det)

    def _start(self, frame: np.ndarray, det: Detection):
        self.tracker = create_cv_tracker(self.kind)
        self.tracker.init(frame, det.box)
        self.box: Box = det.box
        self.label = det.label
        self.conf = det.conf
        self.frames_since_detection = 0
        self.classical_reconfirms = 0
        self.ref_hist = compute_hsv_histogram(frame, det.box)
        self.source = "ia"  # quem definiu o retângulo neste frame: "ia" ou "tracker"

    def update(self, frame: np.ndarray) -> bool:
        """Avança o tracker clássico. Retorna False se o animal foi perdido."""
        ok, box = self.tracker.update(frame)
        if not ok:
            return False
        h, w = frame.shape[:2]
        box = tuple(int(v) for v in box)
        clipped = clip_box(box, w, h)
        # Se a caixa saiu quase toda do frame, o animal saiu de cena.
        if area(box) == 0 or area(clipped) < 0.3 * area(box):
            return False
        self.box = clipped
        self.frames_since_detection += 1
        self.source = "tracker"
        return True

    def needs_reconfirm(self, every: int) -> bool:
        return self.frames_since_detection >= every

    def appearance_matches(self, frame: np.ndarray, max_dist: float) -> bool:
        """Compara o histograma HSV atual com o da última confirmação pela IA."""
        if self.ref_hist is None:
            return False
        curr = compute_hsv_histogram(frame, self.box)
        if curr is None:
            return False
        dist = cv2.compareHist(self.ref_hist, curr, cv2.HISTCMP_BHATTACHARYYA)
        return dist <= max_dist

    def adapt_box(self, frame: np.ndarray, box: Box):
        """Atualiza o retângulo do tracker pela máscara de movimento (corrige escala)."""
        self.tracker = create_cv_tracker(self.kind)
        self.tracker.init(frame, box)
        self.box = box

    def recover_with_motion(self, frame: np.ndarray, motion_boxes: list[Box], min_iou: float = 0.2) -> bool:
        """Tenta recuperar um tracker que falhou usando a máscara de movimento (sem IA)."""
        best = max(
            (b for b in motion_boxes if iou(b, self.box) >= min_iou),
            key=lambda b: iou(b, self.box),
            default=None,
        )
        if best is None:
            return False
        self.adapt_box(frame, best)
        self.frames_since_detection += 1
        self.source = "tracker"
        return True

    def reanchor(self, frame: np.ndarray, box: Box | None = None):
        """Reconfirma classicamente (histograma/movimento) e corrige deriva se houver caixa."""
        if box is not None:
            self.adapt_box(frame, box)
        self.frames_since_detection = 0
        self.classical_reconfirms += 1
        self.misses = 0

    def refresh(self, frame: np.ndarray, det: Detection):
        """IA reconfirmou: reinicia o tracker (corrige deriva acumulada)."""
        self.misses = 0
        self._start(frame, det)
