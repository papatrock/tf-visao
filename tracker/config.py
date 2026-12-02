"""Parâmetros do pipeline híbrido.

Tudo que é "ajustável" fica aqui, para não ter número mágico espalhado pelo
código. Cada parâmetro tem um comentário dizendo o que ele controla — isso
ajuda a justificar as escolhas no relatório.
"""

from dataclasses import dataclass


@dataclass
class Config:
    # ---------- Etapa clássica: detecção de movimento ----------
    # "mog2" (mistura de gaussianas, fora da matéria) ou
    # "media" (média móvel + diferença + limiar, só técnicas vistas em aula).
    motion_method: str = "mog2"
    # A máscara de movimento é calculada nesta escala do frame (0.5 = metade da
    # largura e da altura, 4x menos pixels). Para saber ONDE há movimento não
    # precisa de detalhe; as caixas são convertidas de volta para o frame.
    motion_scale: float = 0.5

    # --- Método "media" ---
    # Tamanho do filtro gaussiano aplicado antes da diferença (ímpar).
    blur_kernel: int = 5
    # Peso do frame novo na média do fundo: maior = fundo se adapta mais rápido
    # (absorve mudança de luz, mas também "apaga" animais parados mais cedo).
    bg_alpha: float = 0.02
    # Peso usado nos pixels marcados como movimento (atualização seletiva):
    # bem menor, para o animal não "sujar" o fundo e deixar rastro.
    bg_alpha_moving: float = 0.001
    # Limiar T da diferença |frame - fundo| (0-255) para contar como movimento.
    diff_threshold: int = 25

    # --- Método "mog2" ---
    # Quantos frames o MOG2 usa para "lembrar" como é o fundo.
    mog2_history: int = 500
    # Limiar de variância: maior = menos sensível (ignora pequenas mudanças/vento).
    mog2_var_threshold: float = 24.0
    # O MOG2 marca sombras com valor 127; com isso ligado conseguimos removê-las.
    mog2_detect_shadows: bool = True
    # Frames iniciais em que só deixamos o MOG2 aprender o fundo
    # (no começo ele acha que tudo é movimento).
    warmup_frames: int = 15
    # Busca o cachorro já no frame 0 (grade multi-escala filtrada por textura + GrabCut),
    # evitando esperar o aquecimento e pegando cachorros que já começam parados.
    init_first_frame: bool = True
    first_frame_min_conf: float = 0.72

    # ---------- Etapa clássica: limpeza da máscara (morfologia) ----------
    # Tamanho do elemento estruturante (elipse) usado na abertura/fechamento.
    morph_kernel: int = 5
    # Contornos com área menor que isso (em pixels do frame) são considerados ruído.
    min_contour_area: int = 1000
    # Filtros geométricos clássicos para descartar ruído/reflexos antes da IA:
    # razão de aspecto (largura/altura) fora dessa faixa não parece um cachorro.
    min_aspect_ratio: float = 0.25
    max_aspect_ratio: float = 4.0
    # Preenchimento mínimo (área do contorno / área da caixa): descarta ruído esparso.
    min_contour_extent: float = 0.2
    # Caixa maior que essa fração do frame provavelmente é mudança global de luz.
    max_box_area_ratio: float = 0.35
    # Caixas de movimento a menos de N pixels uma da outra são unidas
    # (um animal costuma gerar vários pedaços de máscara).
    merge_distance: int = 25

    # ---------- Filtros clássicos antes de chamar a IA ----------
    # Quantos frames seguidos um movimento novo precisa existir antes de ir à IA
    # (elimina piscadas de luz e ruído de 1 frame; 1 desativa o filtro).
    min_motion_persistence: int = 2
    candidate_match_iou: float = 0.25
    candidate_max_age: int = 2
    # Cache negativo: se a IA disse "não é cachorro", ignora movimento nessa
    # região por N frames (curto para reavaliar se o cachorro mudar de pose).
    rejected_ttl: int = 12
    rejected_iou: float = 0.45

    # ---------- Etapa moderna: classificador "é cachorro?" ----------
    # A ResNet só confirma; o retângulo vem da máscara de movimento
    # (o clássico acha, a IA confirma).
    # "resnet18" (rápida) ou "resnet50" (mais precisa, ~3x mais lenta).
    classifier_model: str = "resnet18"
    # Probabilidade mínima (soma das 118 raças do ImageNet) para ser cachorro.
    dog_threshold: float = 0.5
    # Na reconfirmação de um cachorro já rastreado, o limiar é multiplicado por
    # este fator (0,5 = aceita metade, para vistas de costas/de cima). Cuidado:
    # baixo demais deixa objetos parados parecidos com cachorro (enfeites
    # brancos de jardim) serem reconfirmados para sempre.
    reconfirm_threshold_factor: float = 0.5
    # Margem extra (fração do tamanho) em volta da região antes de recortar:
    # dá contexto suficiente para cachorros distantes sem englobar o frame todo.
    crop_margin: float = 0.2
    # Lado mínimo do recorte enviado à IA.
    min_crop_size: int = 112

    # ---------- Etapa clássica: rastreamento (OpenCV) ----------
    # "CSRT" (mais robusto a rotação, escala e mudança de pose) ou "KCF" (mais leve).
    tracker_type: str = "CSRT"
    # Máximo de animais seguidos ao mesmo tempo (cada tracker custa tempo).
    max_tracks: int = 10
    # A cada N frames verifica se o objeto rastreado ainda é o mesmo.
    reconfirm_every: int = 45
    # Reconfirmação clássica por histograma HSV (distância de Bhattacharyya):
    # se a aparência continuar parecida (distância <= limiar), pula a IA.
    max_hist_distance: float = 0.42
    # Se houver caixa de movimento com IoU >= limiar, reancora o tracker nela
    # para corrigir deriva sem precisar chamar a IA.
    motion_reanchor_iou: float = 0.35
    # Máximo de reconfirmações só com visão clássica antes de forçar 1 checagem na IA.
    max_classical_reconfirms: int = 5
    # Antes de aceitar a reconfirmação por histograma, confere se a caixa ainda
    # difere do modelo de fundo. Se estiver igual ao fundo vazio, o cachorro foi
    # embora: o histograma enganaria (a caixa tem muito fundo, as cores mudam
    # pouco) e a IA decide. Sem isso, tracks "zumbis" sobreviviam ~225 frames.
    reconfirm_checks_background: bool = False
    # Diferença média mínima (0-255) entre caixa e fundo para "ainda há algo ali".
    # Calibrado: caixa vazia fica em ~3; com cachorro, em geral 7-30 (2026-12-01).
    min_background_diff: float = 5.0
    # Quantas reconfirmações seguidas podem falhar antes de descartar o track.
    max_misses: int = 3
    # Fração máxima da máscara de movimento antes de considerar que a câmera mexeu
    # (nesse caso não cria novos candidatos de fundo).
    max_camera_motion_ratio: float = 0.35
    # Região de movimento que sobrepõe um track mais que isso já está
    # "coberta" e não é enviada à IA de novo.
    covered_overlap: float = 0.3
    # Sobreposição acima da qual uma confirmação nova é considerada o mesmo animal
    # de um track existente (evita criar dois trackers para o mesmo animal).
    duplicate_iou: float = 0.15
