"""Gera o gabarito: YOLO em TODO frame, só a classe cachorro.

É a forma "ingênua" (100% IA) que o trabalho quer evitar. Aqui ela serve de
referência: a avaliação mede o quanto o pipeline híbrido se aproxima deste
resultado usando o mínimo de IA.

Como roda uma vez só por vídeo, usa um modelo maior e mais preciso que o
necessário em tempo real (yolo11m por padrão).

Saída, por vídeo:
  gabarito/<video>.json   caixas por frame (o que a avaliação usa)
  gabarito/<video>.mp4    vídeo com as caixas, para conferir no olhômetro

Exemplo:
    python gabarito.py                       # todos os vídeos de videos/
    python gabarito.py videos/golden_puppycam.mp4
    python gabarito.py --refazer --modelo yolo11x.pt
"""

import argparse
import json
import time
from pathlib import Path

import cv2

from tracker.video import iter_frames, open_video

DOG_CLASS = 16  # "dog" no COCO


def parse_args():
    p = argparse.ArgumentParser(description="Gabarito: YOLO em todo frame (só cachorro)")
    p.add_argument("videos", nargs="*", type=Path, help="padrão: todos os .mp4 de videos/")
    p.add_argument("--modelo", default="yolo11m.pt")
    p.add_argument("--conf", type=float, default=0.4, help="confiança mínima do YOLO")
    p.add_argument("--width", type=int, default=640, help="mesma largura usada pelo tracker")
    p.add_argument("-o", "--output-dir", type=Path, default=Path("gabarito"))
    p.add_argument("--refazer", action="store_true", help="refaz mesmo se o gabarito já existir")
    return p.parse_args()


def make_reference(model, video: Path, args) -> dict:
    _, info, _ = open_video(video, args.width)
    out_dir = args.output_dir
    writer = cv2.VideoWriter(
        str(out_dir / f"{video.stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
        info.fps, (info.width, info.height),
    )
    frames = []
    start = time.perf_counter()
    for i, frame in enumerate(iter_frames(video, args.width)):
        r = model(frame, classes=[DOG_CLASS], conf=args.conf, verbose=False)[0]
        boxes = []
        for (x1, y1, x2, y2), conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            box = [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]
            boxes.append(box + [round(float(conf), 3)])
            cv2.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 0, 255), 2)
            cv2.putText(frame, f"{conf:.2f}", (box[0], box[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(frame, f"gabarito  frame {i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
        frames.append(boxes)
        if (i + 1) % 25 == 0:
            speed = (i + 1) / (time.perf_counter() - start)
            print(f"\r  {video.name}: frame {i + 1}/{info.total} | {speed:4.1f} FPS", end="", flush=True)
    writer.release()
    elapsed = time.perf_counter() - start

    with_dog = sum(1 for b in frames if b)
    print(f"\r  {video.name}: {len(frames)} frames, cachorro em {with_dog} "
          f"({100 * with_dog / max(1, len(frames)):.0f}%), {len(frames) / elapsed:.1f} FPS" + " " * 10)
    return {
        "video": video.name,
        "modelo": args.modelo,
        "conf": args.conf,
        "width": info.width,
        "height": info.height,
        "fps_video": info.fps,
        "fps_processamento": round(len(frames) / elapsed, 2),
        # frames[i] = lista de [x, y, w, h, conf] dos cachorros no frame i
        "frames": frames,
    }


def main():
    args = parse_args()
    videos = args.videos or sorted(Path("videos").glob("*.mp4"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO  # só aqui: o tracker não depende do ultralytics
    model = YOLO(args.modelo)

    for video in videos:
        out = args.output_dir / f"{video.stem}.json"
        if out.exists() and not args.refazer:
            print(f"  {video.name}: gabarito já existe (use --refazer)")
            continue
        ref = make_reference(model, video, args)
        out.write_text(json.dumps(ref))
    print(f"\nGabaritos em {args.output_dir}/ — confira os .mp4 no olhômetro antes de avaliar.")


if __name__ == "__main__":
    main()
