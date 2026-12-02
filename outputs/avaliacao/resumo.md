Vídeos: campainha_cachorro, campainha_golden, golden_puppycam, ring_mercy_gatos, teste2 | concordância: IoU >= 0.3 ou centro dentro

| Experimento | IA % | Recortes | Precisão | Recall | F1 | FPS |
|---|---|---|---|---|---|---|
| gabarito (YOLO em todo frame) | 100 | 5196 | 1 | 1 | 1 | 6.6 |
| base | 5.58 | 630 | 0.479 | 0.781 | 0.594 | 58.5 |
| reconfirma_15 | 6.08 | 657 | 0.601 | 0.771 | 0.675 | 68.2 |
| reconfirma_30 | 5.85 | 637 | 0.516 | 0.773 | 0.619 | 63.1 |
| reconfirma_90 | 5.08 | 594 | 0.373 | 0.801 | 0.509 | 49.9 |
| fundo_media | 5.08 | 556 | 0.445 | 0.649 | 0.528 | 63.6 |
| tracker_kcf | 5.22 | 609 | 0.512 | 0.766 | 0.614 | 126.6 |
| resnet50 | 5.2 | 607 | 0.425 | 0.398 | 0.411 | 67.2 |
| limiar_0.3 | 5.74 | 634 | 0.385 | 0.764 | 0.512 | 53.1 |
| limiar_0.7 | 5.45 | 618 | 0.543 | 0.796 | 0.645 | 60.5 |
| sem_persistencia | 6.77 | 731 | 0.487 | 0.757 | 0.593 | 61.6 |
| sem_cache_rejeitados | 12.28 | 1109 | 0.47 | 0.814 | 0.596 | 51.9 |
| sem_reconf_histograma | 6.37 | 669 | 0.605 | 0.804 | 0.69 | 64.3 |
| sem_busca_1o_frame | 4.54 | 288 | 0.516 | 0.785 | 0.622 | 70.4 |
| combinado | 5.45 | 618 | 0.482 | 0.71 | 0.574 | 127.4 |
| combinado_media | 5.27 | 561 | 0.383 | 0.429 | 0.405 | 119.9 |
