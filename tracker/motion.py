"""Etapa clássica 1 e 2: detecção de movimento + limpeza da máscara.

Responde duas perguntas sem nenhuma IA:
  - "tem algo se mexendo neste frame?"
  - "onde?"

Dois métodos de modelar o fundo (escolhidos em `Config.motion_method`):
  - "media": média móvel do fundo + diferença absoluta + limiar.
             Usa só técnicas vistas em aula (filtro gaussiano e morfologia
             na aula 3, limiarização na aula 2).
  - "mog2":  mistura de gaussianas por pixel (Zivkovic, 2004), do OpenCV.
             Fora da matéria, mas mais robusto a variações de luz.
Depois disso, os dois passam pela mesma limpeza morfológica.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config
from .geometry import Box, merge_boxes


@dataclass
class MotionResult:
    raw_mask: np.ndarray      # "media": imagem |frame - fundo|; "mog2": saída crua do MOG2
    clean_mask: np.ndarray    # máscara binária após limiar + morfologia
    boxes: list[Box] = field(default_factory=list)  # regiões candidatas


class RunningAverageBackground:
    """Fundo = média móvel exponencial dos frames (só técnicas da disciplina).

    fundo_t = (1 - alpha) * fundo_{t-1} + alpha * frame_t
    movimento = max_canal |frame_t - fundo_t| > limiar

    A diferença é feita nos 3 canais de cor (B, G, R) e fica o maior valor.
    Em escala de cinza, um animal de cor diferente do fundo mas com brilho
    parecido (ex.: cachorro marrom na grama) some na diferença.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.background: np.ndarray | None = None

    def apply(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Filtro gaussiano (aula 3): reduz o ruído do sensor antes da diferença.
        k = self.cfg.blur_kernel
        img = cv2.GaussianBlur(frame, (k, k), 0).astype(np.float32)

        if self.background is None:
            self.background = img.copy()

        # Diferença absoluta por canal, depois o maior dos 3 canais por pixel.
        diff = cv2.absdiff(img, self.background).max(axis=2)
        # Limiarização (aula 2): diferença acima de T é considerada movimento.
        _, binary = cv2.threshold(diff, self.cfg.diff_threshold, 255, cv2.THRESH_BINARY)

        # Atualiza o fundo DEPOIS de comparar, para o frame atual não "se apagar".
        # Atualização seletiva: onde há movimento o fundo aprende bem mais
        # devagar. Sem isso, o animal "suja" a média por onde passa e deixa um
        # rastro fantasma de falso movimento atrás dele. O peso não é zero
        # para que algo que mudou de vez (objeto movido, luz) vire fundo um dia.
        moving = binary > 0
        alpha = np.where(moving, self.cfg.bg_alpha_moving, self.cfg.bg_alpha)[..., None]
        self.background += alpha * (img - self.background)

        return diff.astype(np.uint8), binary.astype(np.uint8)

    def background_image(self) -> np.ndarray | None:
        return self.background

    def prepare(self, img: np.ndarray) -> np.ndarray:
        """Mesmo pré-processamento usado no fundo (para comparar com ele)."""
        k = self.cfg.blur_kernel
        return cv2.GaussianBlur(img, (k, k), 0).astype(np.float32)


class Mog2Background:
    """Mistura de gaussianas por pixel (OpenCV). Fora da matéria."""

    def __init__(self, cfg: Config):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog2_history,
            varThreshold=cfg.mog2_var_threshold,
            detectShadows=cfg.mog2_detect_shadows,
        )

    def apply(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = self.bg.apply(frame)
        # Sombras vêm como 127: limiar em 200 mantém só o movimento "de verdade".
        _, binary = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
        return raw, binary

    def background_image(self) -> np.ndarray | None:
        # Média das gaussianas mais prováveis de cada pixel: "a cena vazia".
        return self.bg.getBackgroundImage()

    def prepare(self, img: np.ndarray) -> np.ndarray:
        return img.astype(np.float32)


BACKGROUND_METHODS = {
    "media": RunningAverageBackground,
    "mog2": Mog2Background,
}


class MotionDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if cfg.motion_method not in BACKGROUND_METHODS:
            raise ValueError(f"motion_method deve ser um de {list(BACKGROUND_METHODS)}")
        self.bg = BACKGROUND_METHODS[cfg.motion_method](cfg)
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.morph_kernel, cfg.morph_kernel)
        )
        self._last_small: np.ndarray | None = None  # último frame na escala da máscara

    def background_difference(self, box: Box) -> float | None:
        """Quanto o conteúdo da caixa difere do fundo vazio (média de max_canal |frame - fundo|).

        Perto de zero = a caixa mostra só o cenário (o animal não está mais lá).
        Usa o último frame passado a `apply`, na mesma escala do modelo de fundo.
        """
        bg = self.bg.background_image()
        if bg is None or self._last_small is None:
            return None
        s = self.cfg.motion_scale
        x, y, w, h = (int(v * s) for v in box)
        sh, sw = self._last_small.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(w, sw - x), min(h, sh - y)
        if w < 2 or h < 2:
            return None
        cur = self.bg.prepare(self._last_small[y:y + h, x:x + w])
        ref = bg[y:y + h, x:x + w].astype(np.float32)
        return float(np.abs(cur - ref).max(axis=2).mean())

    def _is_valid_contour(self, contour: np.ndarray, frame_area: int, scale: float) -> Box | None:
        """Filtra contornos por área, razão de aspecto e preenchimento (visão clássica)."""
        c_area = cv2.contourArea(contour)
        if c_area < self.cfg.min_contour_area * scale * scale:
            return None
        box = cv2.boundingRect(contour)
        _, _, bw, bh = box
        if bw <= 0 or bh <= 0:
            return None
        box_area = bw * bh
        if box_area > self.cfg.max_box_area_ratio * frame_area:
            return None
        aspect = bw / bh
        if not (self.cfg.min_aspect_ratio <= aspect <= self.cfg.max_aspect_ratio):
            return None
        if (c_area / box_area) < self.cfg.min_contour_extent:
            return None
        return box

    def apply(self, frame: np.ndarray) -> MotionResult:
        h, w = frame.shape[:2]
        s = self.cfg.motion_scale
        small = frame
        if s != 1.0:
            small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self._last_small = small
        raw, binary = self.bg.apply(small)

        # Morfologia (aula 3), igual para os dois métodos:
        # abertura (erosão + dilatação) remove pontinhos isolados de ruído;
        clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.kernel)
        # fechamento (dilatação + erosão) preenche buracos no corpo do animal;
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        # dilatação aproxima pedaços do mesmo animal antes de achar contornos.
        clean = cv2.dilate(clean, self.kernel, iterations=2)

        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        small_area = small.shape[0] * small.shape[1]
        boxes = [
            b for c in contours
            if (b := self._is_valid_contour(c, small_area, s)) is not None
        ]
        boxes = merge_boxes(boxes, int(self.cfg.merge_distance * s))

        if s != 1.0:
            # Volta caixas e máscaras para o tamanho do frame.
            boxes = [(int(x / s), int(y / s), int(bw / s), int(bh / s)) for x, y, bw, bh in boxes]
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
            clean = cv2.resize(clean, (w, h), interpolation=cv2.INTER_NEAREST)

        return MotionResult(raw_mask=raw, clean_mask=clean, boxes=boxes)
