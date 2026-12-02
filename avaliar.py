"""Avalia configurações do pipeline híbrido contra o gabarito (YOLO em todo frame).

Para cada vídeo com gabarito e cada experimento, roda o pipeline e compara
frame a frame as caixas dos cachorros rastreados com as do gabarito.

Métricas:
  - IA %         : em quantos % dos frames a IA foi chamada (custo)
  - recortes     : quantos recortes foram enviados à IA (custo)
  - precisão     : das caixas do pipeline, quantas batem com o gabarito
  - recall       : das caixas do gabarito, quantas o pipeline encontrou
  - F1           : média harmônica de precisão e recall
  - FPS          : velocidade do pipeline (sem gravar vídeo)

"Bater" = IoU >= --iou (padrão 0,3) OU o centro da caixa do pipeline cair
dentro da caixa do gabarito. A tolerância existe porque a caixa do pipeline
vem da máscara de movimento (pega sombra, corta pedaços) e nunca vai ser
idêntica à do YOLO. O que se mede é a CONCORDÂNCIA com a referência, não um
acerto absoluto: o gabarito também erra (confira os .mp4 no olhômetro).

Estratégia: um fator de cada vez a partir da configuração base (padrões do
config.py), para não explodir o número de combinações.

Exemplo:
    python avaliar.py                                  # todos os experimentos, todos os vídeos
    python avaliar.py --exp base reconfirma_15 --max-frames 300
    python avaliar.py --videos golden_puppycam ring_mercy_gatos
"""

import argparse
import csv
import json
import time
from pathlib import Path

from tracker import Config, HybridPipeline
from tracker.classifier import DogClassifier
from tracker.geometry import Box, iou
from tracker.video import iter_frames

# Nome do experimento -> parâmetros que mudam em relação ao Config() padrão.
# Para testar algo novo, é só acrescentar uma linha aqui.
EXPERIMENTOS: dict[str, dict] = {
    "base": {},
    # Frequência de reconfirmação (o principal trade-off custo x concordância)
    "reconfirma_15": {"reconfirm_every": 15},
    "reconfirma_30": {"reconfirm_every": 30},
    "reconfirma_90": {"reconfirm_every": 90},
    # Subtração de fundo
    "fundo_media": {"motion_method": "media"},
    # Tracker
    "tracker_kcf": {"tracker_type": "KCF"},
    # Classificador
    "resnet50": {"classifier_model": "resnet50"},
    "limiar_0.3": {"dog_threshold": 0.3},
    "limiar_0.7": {"dog_threshold": 0.7},
    # Ablação: desliga um filtro clássico de cada vez
    "sem_persistencia": {"min_motion_persistence": 1},
    "sem_cache_rejeitados": {"rejected_ttl": 0},
    "sem_reconf_histograma": {"max_classical_reconfirms": 0},
    "sem_busca_1o_frame": {"init_first_frame": False},
    # Reconfirmação por histograma checando se a caixa virou fundo vazio
    "reconf_checa_fundo": {"reconfirm_checks_background": True},
    "kcf_checa_fundo": {"tracker_type": "KCF", "reconfirm_checks_background": True},
    "checa_fundo_limiar_cheio": {"reconfirm_checks_background": True, "reconfirm_threshold_factor": 1.0},
    "kcf_checa_fundo_limiar_cheio": {"tracker_type": "KCF", "reconfirm_checks_background": True,
                                     "reconfirm_threshold_factor": 1.0},
    # Combinação das mudanças que melhoraram sozinhas na 1ª rodada (2026-12-01)
    "combinado": {"tracker_type": "KCF", "dog_threshold": 0.7, "reconfirm_every": 30},
    "combinado_media": {"tracker_type": "KCF", "dog_threshold": 0.7, "reconfirm_every": 30,
                        "motion_method": "media"},
}


def parse_args():
    p = argparse.ArgumentParser(description="Avalia o pipeline contra o gabarito")
    p.add_argument("--exp", nargs="*", default=list(EXPERIMENTOS), choices=list(EXPERIMENTOS))
    p.add_argument("--videos", nargs="*", help="nomes (sem .mp4); padrão: todos com gabarito")
    p.add_argument("--gabarito-dir", type=Path, default=Path("gabarito"))
    p.add_argument("--videos-dir", type=Path, default=Path("videos"))
    p.add_argument("--iou", type=float, default=0.3)
    p.add_argument("--max-frames", type=int, default=0, help="limita frames por vídeo (testes rápidos)")
    p.add_argument("-o", "--output-dir", type=Path, default=Path("outputs/avaliacao"))
    return p.parse_args()


def center_inside(a: Box, b: Box) -> bool:
    cx, cy = a[0] + a[2] / 2, a[1] + a[3] / 2
    return b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3]


def match_frame(preds: list[Box], refs: list[Box], iou_min: float) -> int:
    """Casamento guloso por IoU. Retorna quantos pares batem (verdadeiros positivos)."""
    pairs = []
    for i, p in enumerate(preds):
        for j, r in enumerate(refs):
            v = iou(p, r)
            if v >= iou_min or center_inside(p, r):
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_p, used_r, tp = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            tp += 1
    return tp


def run(video: Path, ref: dict, cfg: Config, classifier: DogClassifier, args) -> dict:
    pipe = HybridPipeline(cfg, classifier=classifier)
    tp = fp = fn = 0
    start = time.perf_counter()
    for i, frame in enumerate(iter_frames(video, ref["width"], args.max_frames)):
        res = pipe.process(frame)
        preds = [t.box for t in res.tracks]
        refs = [tuple(b[:4]) for b in ref["frames"][i]] if i < len(ref["frames"]) else []
        m = match_frame(preds, refs, args.iou)
        tp += m
        fp += len(preds) - m
        fn += len(refs) - m
    elapsed = time.perf_counter() - start
    s = pipe.stats
    return {
        "frames": s.frames,
        "frames_com_ia": s.frames_with_ai,
        "recortes": s.crops_to_ai,
        "tp": tp, "fp": fp, "fn": fn,
        "segundos": elapsed,
    }


def metrics(r: dict) -> dict:
    prec = r["tp"] / (r["tp"] + r["fp"]) if r["tp"] + r["fp"] else 0.0
    rec = r["tp"] / (r["tp"] + r["fn"]) if r["tp"] + r["fn"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "ia_pct": round(100 * r["frames_com_ia"] / max(1, r["frames"]), 2),
        "recortes": r["recortes"],
        "precisao": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "fps": round(r["frames"] / r["segundos"], 1) if r["segundos"] else 0,
    }


def main():
    args = parse_args()
    refs = {p.stem: json.loads(p.read_text()) for p in sorted(args.gabarito_dir.glob("*.json"))}
    if args.videos:
        refs = {k: v for k, v in refs.items() if k in args.videos}
    for name in [k for k, v in refs.items() if not (args.videos_dir / v["video"]).exists()]:
        print(f"AVISO: gabarito de '{name}' sem o vídeo em {args.videos_dir}/; pulando.")
        del refs[name]
    if not refs:
        raise SystemExit("Nenhum gabarito encontrado. Rode antes: python gabarito.py")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    classifiers: dict[str, DogClassifier] = {}  # reaproveita a rede entre experimentos
    rows, totals = [], {}
    n_runs = len(args.exp) * len(refs)
    k = 0
    for exp in args.exp:
        cfg = Config(**EXPERIMENTOS[exp])
        if cfg.classifier_model not in classifiers:
            classifiers[cfg.classifier_model] = DogClassifier(cfg)
        acc = {"frames": 0, "frames_com_ia": 0, "recortes": 0, "tp": 0, "fp": 0, "fn": 0, "segundos": 0.0}
        for name, ref in refs.items():
            k += 1
            print(f"[{k}/{n_runs}] {exp:24s} {name} ...", end="", flush=True)
            r = run(args.videos_dir / ref["video"], ref, cfg, classifiers[cfg.classifier_model], args)
            m = metrics(r)
            print(f" IA {m['ia_pct']:5.1f}% | F1 {m['f1']:.3f} | {m['fps']} FPS")
            rows.append({"experimento": exp, "video": name, **m, "tp": r["tp"], "fp": r["fp"], "fn": r["fn"]})
            for key in acc:
                acc[key] += r[key]
        totals[exp] = metrics(acc)

    # Linha de referência: o próprio gabarito (100% IA, concordância 100% por definição).
    ref_frames = sum(len(r["frames"]) for r in refs.values())
    ref_time = sum(len(r["frames"]) / r["fps_processamento"] for r in refs.values())
    ref_fps = round(ref_frames / ref_time, 1) if ref_time else 0

    with open(args.output_dir / "resultados.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"Vídeos: {', '.join(refs)} | concordância: IoU >= {args.iou} ou centro dentro",
        "",
        "| Experimento | IA % | Recortes | Precisão | Recall | F1 | FPS |",
        "|---|---|---|---|---|---|---|",
        f"| gabarito (YOLO em todo frame) | 100 | {ref_frames} | 1 | 1 | 1 | {ref_fps} |",
    ]
    for exp, m in totals.items():
        lines.append(f"| {exp} | {m['ia_pct']} | {m['recortes']} | {m['precisao']} | "
                     f"{m['recall']} | {m['f1']} | {m['fps']} |")
    table = "\n".join(lines)
    (args.output_dir / "resumo.md").write_text(table + "\n")
    print("\n" + table)
    print(f"\nDetalhe por vídeo em {args.output_dir}/resultados.csv")


if __name__ == "__main__":
    main()
