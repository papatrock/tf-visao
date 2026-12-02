# Tracker híbrido de cachorros: ideia, métodos e avaliação

Material de apoio para o relatório (CI1026, UFPR). Cada seção corresponde a
uma parte do relatório; cada técnica indica a aula em que foi vista ou, se
estiver fora da matéria, a referência a citar. Os valores de parâmetros são
os padrões atuais de `tracker/config.py`.

---

## 1. Ideia e motivação

**Problema:** rastrear cachorros em vídeo, desenhando um retângulo em volta
de cada um.

**Abordagem ingênua:** passar todo frame por uma rede neural (por exemplo,
um detector como o YOLO). Funciona, mas desperdiça processamento e energia:
na maior parte do tempo nada mudou na cena, ou o cachorro só andou alguns
pixels.

**Proposta:** um pipeline **híbrido**. Técnicas clássicas de visão fazem o
trabalho do dia a dia (achar onde há movimento e seguir o cachorro frame a
frame) e a IA só é chamada para responder **"isto é um cachorro?"**, num
recorte pequeno do frame e só quando necessário. Isso segue a orientação da
disciplina de usar técnicas clássicas como pré-processamento da IA, para não
gastar processamento (e energia) à toa.

| Pergunta              | Quem responde                         | Tipo     |
|-----------------------|---------------------------------------|----------|
| Tem algo se mexendo?  | Subtração de fundo                    | Clássico |
| Onde?                 | Morfologia + contornos + filtros      | Clássico |
| É um cachorro?        | Classificador (ResNet), só no recorte | IA       |
| Para onde ele foi?    | Tracker de correlação (CSRT/KCF)      | Clássico |
| Ainda é um cachorro?  | Histograma de cor; IA de tempos em tempos | Clássico + IA |

**Escopo:** vídeos de **câmera parada** (câmera de segurança, de pet). A
subtração de fundo depende disso (ver Limitações).

**Por que classificador e não detector:** o detector (YOLO) procuraria o
cachorro dentro do recorte, refazendo a localização que a parte clássica já
fez. Com um classificador, a divisão fica limpa: **o clássico acha, a IA só
confirma**. Classificação também é o tema central das aulas 13 a 19.

---

## 2. Métodos

### 2.1 Pré-processamento

- Vídeos reduzidos para **640 px de largura** e no máximo **25 FPS**.
  Rastrear em Full HD/4K é desperdício, e os parâmetros (áreas mínimas,
  tamanhos de recorte) foram pensados para essa escala.
- A máscara de movimento é calculada em **meia resolução** (`motion_scale =
  0.5`, 4× menos pixels): para saber *onde* há movimento não precisa de
  detalhe. As caixas são convertidas de volta para o tamanho do frame.

### 2.2 Subtração de fundo (clássico)

Separa o que se mexe do que é cenário. Dois métodos implementados
(`--motion`):

**(a) Média móvel (`media`), só com técnicas da disciplina:**
1. Suavização com **filtro gaussiano** 5×5 para reduzir ruído (aula 3).
2. Fundo como **média móvel exponencial**:
   `fundo_t = (1 − α)·fundo_{t−1} + α·frame_t`, com α = 0,02.
3. **Diferença absoluta** por canal de cor, ficando o maior dos 3 canais:
   `D = max_canal |frame_t − fundo_t|`. Em escala de cinza, um cachorro de
   cor diferente do fundo mas brilho parecido (marrom na grama) sumia.
   Relaciona com a aula 5 (cor).
4. **Limiarização** (aula 2): `D > T` (T = 25) é movimento.
5. **Atualização seletiva:** onde há movimento, o fundo aprende com
   α = 0,001 em vez de 0,02. Sem isso, o cachorro "sujava" a média por onde
   passava e deixava um rastro fantasma de falso movimento (no teste, a IA
   chegou a rodar em 43% dos frames por causa disso).

**(b) MOG2 (`mog2`, padrão), fora da matéria:** cada pixel é modelado por uma
mistura de gaussianas que se adapta ao longo do tempo (Zivkovic, 2004).
Aguenta melhor mudanças de luz e marca sombras com um valor intermediário
(127), descartadas por limiarização. Pode ser apresentado como extensão da
limiarização (aula 2): um limiar estatístico por pixel.

Nos primeiros 15 frames (aquecimento) o modelo de fundo só aprende.

### 2.3 Limpeza da máscara e regiões candidatas (clássico)

- **Morfologia** (aula 3, *dilation and erosion*), elemento estruturante
  elíptico 5×5:
  - **abertura** (erosão + dilatação): remove pontos isolados de ruído;
  - **fechamento** (dilatação + erosão): preenche buracos no corpo;
  - **dilatação**: aproxima pedaços do mesmo animal.
- **Contornos** externos e suas caixas delimitadoras.
- **Filtros geométricos**, descartando o que não parece um animal:
  - área mínima de 1000 px;
  - proporção largura/altura entre 0,25 e 4;
  - preenchimento (área do contorno ÷ área da caixa) de pelo menos 0,2;
  - caixa de até 35% do frame (acima disso, é provavelmente mudança global
    de luz).
- Caixas a menos de 25 px uma da outra são **unidas** (um cachorro andando
  vira vários pedaços: pernas, cabeça, corpo).

### 2.4 Filtros antes de chamar a IA (clássico)

Uma região de movimento só vai para a IA se passar por:
- **Cobertura:** não estar já coberta por um cachorro rastreado.
- **Persistência temporal:** existir em pelo menos 2 frames seguidos
  (elimina piscadas de luz e ruído de um frame).
- **Cache de rejeitados:** se a IA disse "não é cachorro" para aquela
  região, ela é ignorada por 12 frames e depois volta a ser avaliada (para o
  caso de o cachorro mudar de pose).
- **Câmera em movimento:** se mais de 35% da imagem é "movimento", a câmera
  provavelmente mexeu e nenhum candidato novo é criado.

### 2.5 Classificador "é cachorro?" (IA)

- **ResNet-18** pré-treinada no **ImageNet** (ResNet: aula 19; ImageNet:
  aulas 12 e 19). ResNet-50 disponível como opção.
- O ImageNet tem **118 raças de cachorro** como classes separadas (índices
  151 a 268). A probabilidade de "ser cachorro" é a **soma** das
  probabilidades (softmax, aula 14) dessas classes:
  `P(cachorro) = Σ_{c=151}^{268} softmax(z)_c`.
  Não foi preciso treinar nada.
- Entrada: o recorte da região com **20% de margem** de contexto (mínimo de
  112 px), completado com borda até ficar **quadrado** (para não distorcer
  nem cortar o cachorro), reduzido para **224×224** e normalizado com a média
  e o desvio padrão do ImageNet.
- Decisão: `P(cachorro) ≥ 0,5` para um cachorro novo. Na reconfirmação de
  um cachorro já rastreado, aceita-se metade (0,25), porque vistas de costas
  ou de cima têm probabilidade menor.
- **O retângulo final é a caixa da máscara de movimento**, não algo
  previsto pela rede.
- Os recortes de um mesmo frame vão em lote numa única chamada.

### 2.6 Rastreamento (clássico)

- Cada cachorro confirmado vira um **track** com um tracker do OpenCV:
  - **CSRT** (padrão; Lukežič et al., 2017): mais robusto a mudança de
    pose e escala;
  - **KCF** (Henriques et al., 2015): bem mais rápido.

  Os dois são **filtros de correlação**, extensão da correlação cruzada da
  aula 3: aprendem um filtro que responde forte na aparência do alvo e
  procuram o pico de resposta no frame seguinte.
- Se o tracker falha, tenta **se recuperar pela máscara de movimento**
  (caixa de movimento que sobrepõe a última posição).
- A caixa é **ajustada em escala** pela máscara quando o cachorro se
  aproxima ou afasta, e tracks **duplicados** (cabeça e corpo rastreados
  separadamente) são removidos.
- No máximo 10 cachorros rastreados ao mesmo tempo.

### 2.7 Reconfirmação (clássico + IA)

A cada **45 frames**, cada track é reconfirmado:
1. **Primeiro, sem IA:** compara o **histograma de cor HSV** do recorte atual
   (8×8×8 bins; histograma: aula 2, HSV: aula 5) com o da última confirmação,
   pela **distância de Bhattacharyya** (fora da matéria; Bhattacharyya,
   1943). Se a distância for ≤ 0,42, a aparência é a mesma e a IA não é
   chamada. Se houver uma caixa de movimento compatível, o tracker é
   reancorado nela, corrigindo deriva.
2. **A IA é forçada** depois de 5 reconfirmações seguidas só por histograma
   (ou quando o histograma não bate).
3. **Checagem de fundo vazio** (opção `reconfirm_checks_background`): antes
   de aceitar o histograma, compara a caixa com o **modelo de fundo** (média
   de `max_canal |frame − fundo|`). Se a diferença for < 5, a caixa mostra só
   o cenário: o cachorro foi embora e a IA decide. Sem isso, como a caixa
   (vinda da máscara) tem muito fundo, as cores mudavam pouco quando o
   cachorro saía, e o histograma mantinha um track "zumbi" por ~225 frames.
   Calibração: caixa vazia ≈ 3; com cachorro, em geral 7–30.
4. Na reconfirmação pela IA, o limiar é multiplicado por
   `reconfirm_threshold_factor` (0,5 = metade, para vistas de costas). Com
   0,5, enfeites brancos de jardim chegaram a ser reconfirmados como cachorro
   durante o vídeo inteiro; com 1,0 isso não acontece.
5. Após **3 reconfirmações falhas** seguidas, o track é descartado.

### 2.8 Busca no primeiro frame (clássico + IA)

Cachorros parados desde o início nunca geram movimento. Por isso, no
frame 0:
1. Uma **grade de janelas** em duas escalas (32% e 52% do menor lado) varre
   a imagem (janela deslizante: aulas 12 e 22-a).
2. Janelas **lisas** (céu, parede, piso) são descartadas pela variância do
   **Laplaciano** (< 40). Laplaciano: aula 8.
3. A ResNet classifica as janelas restantes. As que passam de 0,72 são
   candidatas.
4. A caixa é refinada com **GrabCut** (fora da matéria; Rother et al.,
   2004), que separa o objeto do fundo dentro da janela.
5. No máximo 3 cachorros iniciais, sem sobreposição.

É o único momento em que a IA olha a imagem inteira, e acontece uma vez só.

### 2.9 Visão geral por frame

```
1. subtração de fundo + morfologia + filtros   -> regiões de movimento
2. trackers avançam (ou se recuperam pela máscara)
3. decide onde a IA precisa olhar:
     - track sem confirmação há 45 frames E histograma não bate -> reconfirmar
     - movimento novo, persistente, não coberto, não rejeitado   -> verificar
4. ResNet só nos recortes dessas regiões
5. cria / reconfirma / descarta tracks
```

Se não há movimento nem cachorro rastreado, o frame é pulado sem custo.

---

## 3. Avaliação

### 3.1 Pergunta

> **O quanto o pipeline híbrido se aproxima do resultado de rodar a IA em
> todo frame, usando o mínimo possível de IA?**

### 3.2 Gabarito: IA em 100% dos frames

Não há marcação manual. O **gabarito** é a própria abordagem ingênua:
- um detector **YOLO** (`yolo11m`, da Ultralytics; YOLO: Redmon et al.,
  2016) roda em **todos os frames**, só na classe *dog* do **COCO** (aula 12;
  Lin et al., 2014), com confiança mínima de 0,4;
- o resultado são caixas por frame, salvas em `gabarito/<video>.json`.

**Por que um detector no gabarito (e não a ResNet):** o classificador não
diz *onde* está o cachorro, só *se* há um. Para comparar caixas, a referência
precisa localizar. O YOLO é usado só como ferramenta de medição, fora do
pipeline.

**Por que um modelo maior (`m`) que o necessário em tempo real:** o
gabarito roda uma vez só por vídeo, então dá para pagar por mais precisão.

**Validação no olhômetro:** o gabarito também erra. Para cada vídeo é
gerado um `gabarito/<video>.mp4` com as caixas desenhadas. Assistimos e só
usamos vídeos em que o gabarito parece correto.

### 3.3 Métrica: concordância com o gabarito

Para cada frame, as caixas do pipeline (P) são casadas com as do gabarito
(G) de forma gulosa, da maior para a menor IoU. Um par **bate** se:

- **IoU ≥ 0,3** (IoU, *intersection over union*: aula 16), **ou**
- o **centro** da caixa do pipeline cai **dentro** da caixa do gabarito.

**Por que a tolerância:** a caixa do pipeline vem da máscara de movimento
(pega sombra, corta pedaços) e nunca vai ser idêntica à do YOLO. O critério
pergunta "estão falando do mesmo cachorro?", não "as caixas são iguais?".

Contagens somadas em todos os frames:
- **VP** (verdadeiro positivo): pares que batem;
- **FP** (falso positivo): caixas do pipeline sem par no gabarito;
- **FN** (falso negativo): caixas do gabarito sem par no pipeline.

Métricas (aula 16):

```
precisão = VP / (VP + FP)    das caixas do pipeline, quantas o gabarito confirma
recall   = VP / (VP + FN)    dos cachorros do gabarito, quantos o pipeline achou
F1       = 2 · precisão · recall / (precisão + recall)
```

E o **custo**:
- **IA %**: em quantos % dos frames a IA foi chamada (o gabarito usa 100%);
- **recortes**: quantos recortes foram enviados à IA;
- **FPS**: velocidade do pipeline em CPU.

**Importante para o texto:** o que se mede é **concordância com a
referência**, não acerto absoluto. Se o gabarito errar num frame, o pipeline
é penalizado (ou premiado) injustamente. Por isso a validação no olhômetro.

### 3.4 Experimentos

Partimos de uma **configuração base** (padrões de `config.py`) e mudamos
**um fator de cada vez**, para não explodir o número de combinações e para
saber o efeito de cada mudança isoladamente.

| Grupo | Experimento | O que muda (base entre parênteses) |
|---|---|---|
| Referência | `base` | — |
| Reconfirmação | `reconfirma_15`, `reconfirma_30`, `reconfirma_90` | a cada N frames (45) |
| Subtração de fundo | `fundo_media` | média móvel (MOG2) |
| Tracker | `tracker_kcf` | KCF (CSRT) |
| Classificador | `resnet50` | ResNet-50 (ResNet-18) |
| | `limiar_0.3`, `limiar_0.7` | limiar de P(cachorro) (0,5) |
| Ablação | `sem_persistencia` | desliga a persistência de 2 frames |
| | `sem_cache_rejeitados` | desliga o cache de rejeitados |
| | `sem_reconf_histograma` | toda reconfirmação usa a IA |
| | `sem_busca_1o_frame` | desliga a busca no frame 0 |

São 13 configurações × 5 vídeos = 65 execuções, mais 2 combinações das
mudanças que melhoraram sozinhas (`combinado`, `combinado_media`).

**Gráfico principal sugerido:** IA % (eixo x) × F1 (eixo y), um ponto por
experimento e o gabarito em (100%, 1). Mostra o trade-off entre custo e
concordância. A **ablação** mostra quanto cada filtro clássico economiza de IA
e se algum piora a concordância.

### 3.5 Vídeos

Todos de câmera parada, reduzidos para 640 px de largura e no máximo 25 FPS.
Dois vídeos que pareciam **gerados por IA** foram descartados (podem ter
artefatos que não representam câmeras reais).

| Vídeo | Duração | Observação |
|---|---|---|
| `golden_puppycam.mp4` | 45 s | câmera de pet, sala, de dia |
| `ring_mercy_gatos.mp4` | 75 s | sala; **tem gatos**: testa se só cachorro é aceito |
| `teste2.mp4` | 42 s | sala, lente olho de peixe; cachorro chega a encostar na lente |
| `campainha_golden.mp4` | 48 s | **externo** (campainha Ring): sol, árvores; cachorro se aproxima da câmera |
| `campainha_cachorro.mp4` | 19 s | **externo** (campainha Ring), contraluz; cachorro pequeno e distante no início |

**Vídeos de validação** (chegaram depois dos ajustes; usados só para conferir
a configuração final, sem ajustar nada neles):

| Vídeo | Duração | Observação |
|---|---|---|
| `cachorro_esperto.mp4` | 7,5 s | externo, vertical; golden grande e próximo |
| `rottweiler_cctv.mp4` | 14 s | externo, vertical, **visto de cima** (CCTV); cachorro escuro. Últimos 5 s cortados (nada acontecia) |

### 3.6 Resultados

5 vídeos, 5.196 frames (2026-12-01). Tabelas geradas por `python avaliar.py`
(em `outputs/avaliacao/resumo.md`; por vídeo em `resultados.csv`). A avaliação
é determinística: repetir a base dá o mesmo resultado.

**Rodada 1, um fator de cada vez:**

| Experimento | IA % | Recortes | Precisão | Recall | F1 | FPS |
|---|---|---|---|---|---|---|
| gabarito (YOLO em todo frame) | 100 | 5196 | 1 | 1 | 1 | 6,6 |
| **base** | 5,58 | 630 | 0,479 | 0,781 | 0,594 | 58,5 |
| reconfirma_15 | 6,08 | 657 | 0,601 | 0,771 | 0,675 | 68,2 |
| reconfirma_30 | 5,85 | 637 | 0,516 | 0,773 | 0,619 | 63,1 |
| reconfirma_90 | 5,08 | 594 | 0,373 | 0,801 | 0,509 | 49,9 |
| fundo_media | 5,08 | 556 | 0,445 | 0,649 | 0,528 | 63,6 |
| tracker_kcf | 5,22 | 609 | 0,512 | 0,766 | 0,614 | 126,6 |
| resnet50 | 5,20 | 607 | 0,425 | 0,398 | 0,411 | 67,2 |
| limiar_0.3 | 5,74 | 634 | 0,385 | 0,764 | 0,512 | 53,1 |
| limiar_0.7 | 5,45 | 618 | 0,543 | 0,796 | 0,645 | 60,5 |
| sem_persistencia | 6,77 | 731 | 0,487 | 0,757 | 0,593 | 61,6 |
| sem_cache_rejeitados | 12,28 | 1109 | 0,470 | 0,814 | 0,596 | 51,9 |
| sem_reconf_histograma | 6,37 | 669 | 0,605 | 0,804 | 0,690 | 64,3 |
| sem_busca_1o_frame | 4,54 | 288 | 0,516 | 0,785 | 0,622 | 70,4 |

**Rodada 2, corrigindo o que a rodada 1 revelou** (`outputs/avaliacao_checa_fundo/`):

| Experimento | IA % | Recortes | Precisão | Recall | F1 | FPS |
|---|---|---|---|---|---|---|
| base | 5,58 | 630 | 0,479 | 0,781 | 0,594 | 60,5 |
| + checagem de fundo | 5,08 | 603 | 0,561 | 0,797 | 0,659 | 65,2 |
| + checagem de fundo + limiar cheio | 4,97 | 592 | 0,641 | 0,779 | 0,704 | 71,1 |
| KCF + checagem de fundo | 5,56 | 625 | 0,512 | 0,766 | 0,614 | 126,9 |
| **KCF + checagem de fundo + limiar cheio** | **4,64** | **576** | **0,804** | **0,801** | **0,803** | **140,9** |

F1 por vídeo, base contra a melhor configuração:

| Vídeo | base | KCF + checagem + limiar cheio |
|---|---|---|
| campainha_cachorro | 0,333 | 0,431 |
| campainha_golden | 0,180 | 0,718 |
| golden_puppycam | 0,658 | 0,852 |
| ring_mercy_gatos | 0,836 | 0,858 |
| teste2 | 0,627 | 0,753 |

**Principais achados:**

1. **A tese se confirma:** a melhor configuração chama a IA em **4,6% dos
   frames** (576 recortes contra 5.196 do gabarito, ~9× menos), concorda com
   o gabarito em F1 0,80 e roda a **141 FPS contra 6,6** (~21× mais rápido).
2. **Vídeos externos derrubaram a base** (F1 0,72 com 4 vídeos internos →
   0,59 com os de campainha). Investigando o pior caso (`campainha_golden`,
   precisão 0,11), achamos **tracks "zumbis"**: o cachorro ia embora e o
   retângulo ficava no cenário vazio por ~225 frames. Causa: a reconfirmação
   por histograma. A caixa vinda da máscara tem muito fundo, então as cores
   mudam pouco quando o cachorro sai. **Correção clássica:** comparar a caixa
   com o modelo de fundo (seção 2.7). Melhorou a concordância **e** reduziu a
   IA.
3. **Limiar de reconfirmação pela metade (0,25)** deixava enfeites brancos de
   jardim serem reconfirmados como cachorro durante o vídeo inteiro (com KCF,
   um track falso durou os 1.158 frames). Com o limiar cheio (0,5), some.
4. **As correções interagem com o tracker:** com KCF, a checagem de fundo
   sozinha não mudou nada (o problema ali era o limiar baixo), mas junto com
   o limiar cheio levou ao melhor resultado. Por isso vale testar combinações
   depois do "um fator de cada vez".
5. **KCF** foi a melhor mudança isolada na rodada 1 e é ~2× mais rápido que o
   CSRT.
6. **Cache de rejeitados** é o filtro clássico que mais economiza: sem ele, a
   IA roda em 12% dos frames (2,2× mais), sem ganho de concordância.
7. **Busca no primeiro frame** gera metade dos recortes, mas é o que acha
   cachorros que já começam parados. A métrica "IA %" conta frames, e a busca
   é um frame só com centenas de recortes; por isso **recortes** mede melhor
   o custo de IA.
8. **Fundo `media`** (só técnicas de aula) ficou abaixo do MOG2 com os vídeos
   externos (F1 0,53 contra 0,59; zero no `campainha_cachorro`), coerente com
   o MOG2 tratar melhor mudanças de luz e sombra.
9. **ResNet-50 não é "pior":** seus pesos (versão V2, treinada com *label
   smoothing*) dão probabilidades mais baixas para o mesmo cachorro (ex.:
   0,50 e 0,61 contra 0,91 e 0,94 da ResNet-18), e os limiares calibrados para
   a ResNet-18 a cortam. Comparação justa exigiria recalibrar os limiares.
10. **`campainha_cachorro` continua difícil** (F1 0,43): cachorro pequeno e
    distante, contraluz; o próprio gabarito o detecta de forma intermitente.

**Validação em vídeos novos** (`outputs/avaliacao_validacao/`), sem nenhum
ajuste feito neles:

| Vídeo | Configuração | IA % | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| cachorro_esperto | base | 13,8 | 0,466 | 0,764 | 0,579 |
| cachorro_esperto | **KCF + checagem + limiar cheio** | 7,4 | **0,921** | **0,983** | **0,951** |
| rottweiler_cctv | base | 9,1 | 0,245 | 0,061 | 0,098 |
| rottweiler_cctv | KCF + checagem + limiar cheio | 9,7 | 0,255 | 0,061 | 0,098 |

- No `cachorro_esperto`, a melhor configuração **se confirma num vídeo não
  usado para ajustar** (F1 0,58 → 0,95, com metade da IA).
- No `rottweiler_cctv`, **todas** as configurações falham, e o motivo é o
  **classificador**, não a parte clássica: a máscara de movimento encontra o
  cachorro em 15 de 19 amostras, mas a ResNet dá P(cachorro) mediana de
  **0,16** (só 2 de 19 recortes ≥ 0,5). Um cachorro escuro visto de cima, por
  câmera de segurança, é um ângulo raro no ImageNet. O YOLO (treinado no
  COCO) reconhece. É o limite natural da abordagem e o principal argumento
  para *fine-tuning* com recortes desse tipo de câmera.

**Cuidados:** só 5 vídeos, e as correções foram desenvolvidas olhando os
mesmos vídeos em que foram medidas (resultado otimista; o limiar de 5 da
checagem de fundo foi calibrado no `campainha_golden`). Idealmente, validar a
configuração final em vídeos novos. Parte dos "erros" é do gabarito (cachorro
encostado na lente ou escondido, que o YOLO não detecta).

---

## 4. Limitações

- **Câmera parada:** com a câmera em movimento, o fundo inteiro "se mexe" e
  a subtração de fundo marca tudo como movimento. Num teste com vídeo
  filmado de um veículo, a máscara ficou quase toda branca e a IA rodou em
  90% dos frames. O programa detecta e avisa.
- **Caixa vinda da máscara:** sombras esticam a caixa, e dois animais
  encostados viram uma caixa só.
- **Cachorro parado desde o início** só é achado pela busca no primeiro
  frame.
- **Classificador pré-treinado:** a ResNet-18 confundiu ovelhas com raças
  magras (whippet), não reconheceu um cachorro pequeno, de costas e borrado,
  e falhou num rottweiler visto de cima por câmera de segurança (P mediana
  0,16, com a máscara encontrando o cachorro). O pipeline nunca é melhor que
  o seu classificador. Possível evolução: *fine-tuning* com recortes próprios.
- **Zoom ou mudança brusca de cena** (mesmo com câmera fixa): o modelo de
  fundo fica inválido até reaprender (~20 s no MOG2, bem mais no `media`).
  Não tratado; os vídeos usados não têm isso.
- **Métrica relativa:** concordância com o YOLO, não acerto absoluto; poucos
  vídeos.

---

## 5. Relação com a disciplina

| Técnica | Aula |
|---|---|
| Limiarização | 2 |
| Histograma | 2, 5 |
| Filtro gaussiano, correlação, erosão/dilatação | 3 |
| Cor (canais, HSV) | 5 |
| Laplaciano | 8 |
| COCO, ImageNet, janela deslizante | 12 |
| Softmax | 14 |
| Precisão, recall, F1, IoU | 16 |
| ResNet | 19 |
| Detectores (contexto para o YOLO: família R-CNN) | 22 |

**Fora da matéria (citar):** MOG2, CSRT, KCF, GrabCut, distância de
Bhattacharyya, YOLO.

---

## 6. Referências

- Bhattacharyya, A. (1943). On a measure of divergence between two
  statistical populations defined by their probability distributions.
  *Bulletin of the Calcutta Mathematical Society*, 35, 99–109.
- Deng, J. et al. (2009). ImageNet: A large-scale hierarchical image
  database. *CVPR*.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep residual learning for
  image recognition. *CVPR*.
- Henriques, J. F., Caseiro, R., Martins, P., Batista, J. (2015). High-speed
  tracking with kernelized correlation filters. *IEEE TPAMI*.
- Jocher, G., Qiu, J. (2024). *Ultralytics YOLO11* (software).
- Lin, T.-Y. et al. (2014). Microsoft COCO: Common objects in context.
  *ECCV*.
- Lukežič, A., Vojíř, T., Čehovin Zajc, L., Matas, J., Kristan, M. (2017).
  Discriminative correlation filter with channel and spatial reliability.
  *CVPR*.
- Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). You only look
  once: Unified, real-time object detection. *CVPR*.
- Rother, C., Kolmogorov, V., Blake, A. (2004). "GrabCut": Interactive
  foreground extraction using iterated graph cuts. *ACM Transactions on
  Graphics (SIGGRAPH)*.
- Zivkovic, Z. (2004). Improved adaptive Gaussian mixture model for
  background subtraction. *ICPR*.
