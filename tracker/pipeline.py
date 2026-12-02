"""Orquestração: junta as etapas clássicas e a IA em uma máquina de estados.

Para cada frame:
  1. Subtração de fundo + morfologia (clássico) -> regiões com movimento
  2. Trackers OpenCV (clássico)                 -> avançam os cachorros já confirmados
  3. Decide se a IA precisa rodar:
       - track "velho" (sem confirmação há N frames)  -> reconfirmar
       - movimento novo, não coberto por nenhum track -> verificar se é cachorro
  4. Classificador ResNet (moderno) só nos recortes dessas regiões
  5. Atualiza os tracks com o resultado da IA
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config
from .classifier import Detection, DogClassifier
from .geometry import Box, area, crop_region, expand_by_pixels, intersection, iou, symmetric_overlap
from .motion import MotionDetector, MotionResult
from .tracking import Track


@dataclass
class Stats:
    frames: int = 0
    frames_with_ai: int = 0          # frames em que a IA foi chamada
    frames_skipped: int = 0          # sem movimento e sem animais: nada a fazer
    crops_to_ai: int = 0             # total de recortes enviados à IA
    ai_skipped_by_vision: int = 0    # recortes/checagens evitados pela visão clássica
    tracks_created: int = 0
    tracks_lost: int = 0
    # Frames em que a máscara de movimento cobriu mais da metade da imagem:
    # sinal de câmera em movimento (a subtração de fundo não funciona).
    frames_mostly_motion: int = 0

    @property
    def ai_frame_pct(self) -> float:
        return 100.0 * self.frames_with_ai / self.frames if self.frames else 0.0

    def to_dict(self) -> dict:
        return {**self.__dict__, "ai_frame_pct": round(self.ai_frame_pct, 2)}


@dataclass
class _PendingCandidate:
    """Região de movimento aguardando persistência temporal antes de ir à IA."""
    box: Box
    hits: int = 1
    missed: int = 0


@dataclass
class _RejectedRegion:
    """Região já descartada pela IA ("não é cachorro") para evitar reenvio."""
    box: Box
    ttl: int


@dataclass
class FrameResult:
    """Tudo que aconteceu em um frame (usado para desenhar e salvar as etapas)."""
    index: int
    motion: MotionResult
    tracks: list[Track]
    ai_ran: bool = False
    ai_regions: list[Box] = field(default_factory=list)
    new_animal_regions: int = 0  # quantas das ai_regions eram movimento novo


class HybridPipeline:
    def __init__(self, cfg: Config, classifier: DogClassifier | None = None):
        self.cfg = cfg
        self.motion = MotionDetector(cfg)
        # Permite injetar outro classificador (útil para testar sem a rede).
        self.classifier = classifier if classifier is not None else DogClassifier(cfg)
        self.tracks: list[Track] = []
        self._pending: list[_PendingCandidate] = []
        self._rejected: list[_RejectedRegion] = []
        self.stats = Stats()
        self._index = 0

    def _decay_rejected(self):
        for r in self._rejected:
            r.ttl -= 1
        self._rejected = [r for r in self._rejected if r.ttl > 0]

    def _filter_rejected(self, boxes: list[Box]) -> list[Box]:
        """Descarta movimentos que sobrepõem regiões já rejeitadas pela IA."""
        if self.cfg.rejected_ttl <= 0 or not self._rejected:
            return boxes
        kept = []
        for b in boxes:
            match = max(
                (r for r in self._rejected if iou(b, r.box) >= self.cfg.rejected_iou),
                key=lambda r: iou(b, r.box),
                default=None,
            )
            if match is not None:
                # Acompanha o objeto rejeitado, mas NÃO renova o TTL: depois de
                # `rejected_ttl` frames ele volta para a IA. Se renovasse, um
                # cachorro classificado errado uma vez (ex.: de costas) e que
                # continuasse andando nunca mais seria reavaliado.
                match.box = b
                self.stats.ai_skipped_by_vision += 1
            else:
                kept.append(b)
        return kept

    def _filter_persistent_candidates(self, boxes: list[Box]) -> list[Box]:
        """Exige N frames seguidos de movimento antes de consultar a IA."""
        min_hits = self.cfg.min_motion_persistence
        if min_hits <= 1:
            return boxes

        used_pending = set()
        ready = []
        new_pending: list[_PendingCandidate] = []

        for b in boxes:
            best_idx = None
            best_iou = self.cfg.candidate_match_iou
            for i, cand in enumerate(self._pending):
                if i in used_pending:
                    continue
                score = iou(b, cand.box)
                if score >= best_iou:
                    best_iou = score
                    best_idx = i
            if best_idx is not None:
                used_pending.add(best_idx)
                cand = self._pending[best_idx]
                cand.box = b
                cand.hits += 1
                cand.missed = 0
                if cand.hits >= min_hits:
                    ready.append(b)
                else:
                    new_pending.append(cand)
                    self.stats.ai_skipped_by_vision += 1
            else:
                new_pending.append(_PendingCandidate(box=b))
                self.stats.ai_skipped_by_vision += 1

        for i, cand in enumerate(self._pending):
            if i not in used_pending:
                cand.missed += 1
                if cand.missed <= self.cfg.candidate_max_age:
                    new_pending.append(cand)

        self._pending = new_pending
        return ready

    def _try_classical_reconfirm(self, frame: np.ndarray, t: Track, motion_boxes: list[Box]) -> bool:
        """Tenta reconfirmar o track só com visão clássica (histograma HSV + movimento)."""
        if t.classical_reconfirms >= self.cfg.max_classical_reconfirms:
            return False
        if not t.appearance_matches(frame, self.cfg.max_hist_distance):
            return False
        if self.cfg.reconfirm_checks_background:
            diff = self.motion.background_difference(t.box)
            if diff is not None and diff < self.cfg.min_background_diff:
                return False  # caixa igual ao fundo vazio: deixa a IA decidir

        best_motion = max(
            (b for b in motion_boxes if iou(b, t.box) >= self.cfg.motion_reanchor_iou),
            key=lambda b: iou(b, t.box),
            default=None,
        )
        t.reanchor(frame, best_motion)
        self.stats.ai_skipped_by_vision += 1
        return True

    def _adapt_and_deduplicate_tracks(self, frame: np.ndarray, motion_boxes: list[Box]):
        """Ajusta escala dos tracks pela máscara de movimento e remove duplicatas."""
        for t in self.tracks:
            # Usa IoU (não symmetric_overlap) para evitar que uma caixa gigante de fundo
            # sequestre o track de um cachorro pequeno.
            best = max(
                (b for b in motion_boxes if iou(b, t.box) >= 0.35),
                key=area,
                default=None,
            )
            if best is not None and 1.25 * area(t.box) < area(best) <= 2.5 * area(t.box):
                other_tracks = [o for o in self.tracks if o is not t]
                if not any(symmetric_overlap(best, o.box) >= 0.5 for o in other_tracks):
                    t.adapt_box(frame, best)

        # Remove tracks duplicados (ex.: cabeça e corpo rastreados separados).
        kept: list[Track] = []
        for t in self.tracks:
            if any(symmetric_overlap(t.box, k.box) >= 0.6 for k in kept):
                self.stats.tracks_lost += 1
                continue
            kept.append(t)
        self.tracks = kept

    @staticmethod
    def _refine_box_grabcut(frame: np.ndarray, box: Box) -> Box:
        """Ajusta a caixa inicial ao contorno do objeto usando GrabCut (visão clássica)."""
        x, y, w, h = box
        if w < 24 or h < 24:
            return box
        crop = frame[y:y + h, x:x + w]
        # Reduz para acelerar o GrabCut (só precisamos da silhueta aproximada).
        scale = min(1.0, 128.0 / max(w, h))
        small = cv2.resize(crop, (max(16, int(w * scale)), max(16, int(h * scale))))
        sh, sw = small.shape[:2]
        mask = np.zeros((sh, sw), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        rect = (max(1, sw // 8), max(1, sh // 8), max(4, sw * 3 // 4), max(4, sh * 3 // 4))
        try:
            cv2.grabCut(small, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            return box
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return box
        gx, gy, gw, gh = cv2.boundingRect(max(contours, key=cv2.contourArea))
        # Só aceita o recorte do GrabCut se ele cobrir o centro da janela (evita pegar fundo/céu).
        cx, cy = sw // 2, sh // 2
        if gw * gh < 0.2 * sw * sh or not (gx <= cx <= gx + gw and gy <= cy <= gy + gh):
            return box
        return (x + int(gx / scale), y + int(gy / scale), int(gw / scale), int(gh / scale))

    def _bootstrap_first_frame(self, frame: np.ndarray, result: FrameResult):
        """Procura cachorros já presentes no frame 0 (grade filtrada por textura + GrabCut)."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        windows: list[Box] = []
        for frac in (0.32, 0.52):
            side = int(min(w, h) * frac)
            step = max(24, side // 2)
            for yy in range(0, max(1, h - side + 1), step):
                for xx in range(0, max(1, w - side + 1), step):
                    # Filtro clássico: ignora regiões lisas (céu, neve, piso uniforme).
                    if cv2.Laplacian(gray[yy:yy + side, xx:xx + side], cv2.CV_64F).var() >= 40.0:
                        windows.append((xx, yy, side, side))
        if not windows:
            return

        crops = [frame[y:y + bh, x:x + bw] for (x, y, bw, bh) in windows]
        probs = self.classifier.dog_probability(crops)
        self.stats.frames_with_ai += 1
        self.stats.crops_to_ai += len(crops)
        result.ai_ran = True

        min_conf = max(self.cfg.dog_threshold, self.cfg.first_frame_min_conf)
        hits = sorted(
            ((float(p), box) for p, box in zip(probs, windows) if p >= min_conf),
            key=lambda item: item[0],
            reverse=True,
        )
        chosen: list[tuple[float, Box, Box]] = []
        for p, box in hits:
            # Ignora janelas que já tocam uma janela escolhida antes de rodar GrabCut.
            if any(symmetric_overlap(box, w_box) > 0.05 for _, w_box, _ in chosen):
                continue
            refined = self._refine_box_grabcut(frame, box)
            # Também deduplica após o GrabCut (inclusive caixas adjacentes no mesmo animal).
            grown = expand_by_pixels(refined, self.cfg.merge_distance)
            if any(
                symmetric_overlap(refined, r_box) > 0.1 or intersection(grown, r_box) > 0
                for _, _, r_box in chosen
            ):
                continue
            chosen.append((p, box, refined))
            if len(chosen) >= 3:
                break

        for p, box, refined in chosen:
            det = Detection(box=refined, label="cachorro", conf=p)
            self.tracks.append(Track(frame, det, self.cfg.tracker_type))
            self.stats.tracks_created += 1
            result.ai_regions.append(box)
        result.new_animal_regions = len(chosen)
        result.tracks = self.tracks

    def process(self, frame: np.ndarray) -> FrameResult:
        cfg = self.cfg
        idx = self._index
        self._index += 1
        self.stats.frames += 1
        h, w = frame.shape[:2]

        # 1. Clássico: movimento (sempre roda, o modelo de fundo precisa ver
        #    todo frame para se manter atualizado).
        motion = self.motion.apply(frame)
        motion_ratio = np.count_nonzero(motion.clean_mask) / motion.clean_mask.size
        if idx >= cfg.warmup_frames and motion_ratio > 0.5:
            self.stats.frames_mostly_motion += 1

        # 2. Clássico: avança os trackers existentes (com recuperação pela máscara).
        alive = []
        for t in self.tracks:
            if t.update(frame) or t.recover_with_motion(frame, motion.boxes):
                alive.append(t)
            else:
                self.stats.tracks_lost += 1
        self.tracks = alive
        self._adapt_and_deduplicate_tracks(frame, motion.boxes)

        result = FrameResult(index=idx, motion=motion, tracks=self.tracks)

        if idx == 0 and cfg.init_first_frame:
            self._bootstrap_first_frame(frame, result)
            return result

        # Aquecimento: o modelo de fundo ainda está aprendendo.
        if idx < cfg.warmup_frames:
            if not self.tracks:
                self.stats.frames_skipped += 1
            return result

        self._decay_rejected()

        # 3. Decide onde a IA precisa olhar (depois dos filtros clássicos).
        to_reconfirm = [
            t for t in self.tracks
            if t.needs_reconfirm(cfg.reconfirm_every)
            and not self._try_classical_reconfirm(frame, t, motion.boxes)
        ]
        # Se a câmera mexeu (movimento global alto), não gera novos candidatos de fundo.
        if motion_ratio > cfg.max_camera_motion_ratio:
            self._pending.clear()
            new_motion = []
        else:
            uncovered_motion = [
                b for b in motion.boxes
                if not any(symmetric_overlap(b, t.box) > cfg.covered_overlap for t in self.tracks)
            ]
            new_motion = self._filter_persistent_candidates(
                self._filter_rejected(uncovered_motion)
            )

        if not to_reconfirm and not new_motion:
            if not motion.boxes and not self.tracks:
                self.stats.frames_skipped += 1
            return result

        boxes = [t.box for t in to_reconfirm] + new_motion
        regions = [crop_region(b, cfg.crop_margin, cfg.min_crop_size, w, h) for b in boxes]
        # Tracks já confirmados toleram confiança menor na reconfirmação (ex.: vista de cima/costas).
        thresholds = (
            [cfg.reconfirm_threshold_factor * cfg.dog_threshold] * len(to_reconfirm)
            + [cfg.dog_threshold] * len(new_motion)
        )

        # 4. Moderno: classificador só nos recortes que passaram pelos filtros.
        answers = self.classifier.classify(frame, boxes, regions, thresholds)
        self.stats.frames_with_ai += 1
        self.stats.crops_to_ai += len(regions)
        result.ai_ran = True
        result.ai_regions = regions
        result.new_animal_regions = len(new_motion)

        # 5a. Reconfirmação dos tracks antigos.
        n = len(to_reconfirm)
        for t, det in zip(to_reconfirm, answers[:n]):
            if det is not None:
                t.refresh(frame, det)
            else:
                # Não é cachorro: tenta de novo no próximo frame até max_misses.
                t.misses += 1
        before = len(self.tracks)
        self.tracks = [t for t in self.tracks if t.misses < cfg.max_misses]
        self.stats.tracks_lost += before - len(self.tracks)

        # 5b. Cachorros novos nas regiões de movimento.
        for box, det in zip(new_motion, answers[n:]):
            if det is None:
                if cfg.rejected_ttl > 0:
                    self._rejected.append(_RejectedRegion(box=box, ttl=cfg.rejected_ttl))
                continue
            if len(self.tracks) >= cfg.max_tracks:
                continue
            grown_det = expand_by_pixels(det.box, cfg.merge_distance)
            if any(
                symmetric_overlap(det.box, t.box) > cfg.duplicate_iou or intersection(grown_det, t.box) > 0
                for t in self.tracks
            ):
                continue  # já estamos seguindo esse cachorro
            self.tracks.append(Track(frame, det, cfg.tracker_type))
            self.stats.tracks_created += 1

        result.tracks = self.tracks
        return result

