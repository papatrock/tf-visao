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
3. Após **3 reconfirmações falhas** seguidas, o track é descartado.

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

### 3.6 Resultados

Primeira rodada (2026-12-01), 4 vídeos, 3.938 frames. Tabela gerada por
`python avaliar.py` (em `outputs/avaliacao/resumo.md`; por vídeo em
`resultados.csv`). A avaliação é determinística: repetir a base dá o mesmo
resultado.

| Experimento | IA % | Recortes | Precisão | Recall | F1 | FPS |
|---|---|---|---|---|---|---|
| gabarito (YOLO em todo frame) | 100 | 3938 | 1 | 1 | 1 | 6,7 |
| **base** | 6,07 | 530 | 0,629 | 0,848 | 0,723 | 53,7 |
| reconfirma_15 | 7,49 | 585 | 0,707 | 0,802 | 0,751 | 59,9 |
| reconfirma_30 | 6,55 | 539 | 0,690 | 0,826 | 0,752 | 55,6 |
| reconfirma_90 | 5,66 | 504 | 0,575 | 0,860 | 0,689 | 49,1 |
| fundo_media | 6,07 | 502 | 0,670 | 0,758 | 0,711 | 55,9 |
| **tracker_kcf** | 5,94 | 521 | **0,800** | 0,840 | **0,820** | **112,9** |
| resnet50 | 6,40 | 539 | 0,498 | 0,388 | 0,436 | 60,0 |
| limiar_0.3 | 6,35 | 538 | 0,604 | 0,851 | 0,706 | 52,4 |
| limiar_0.7 | 5,71 | 511 | 0,739 | 0,864 | 0,797 | 54,7 |
| sem_persistencia | 7,26 | 612 | 0,610 | 0,842 | 0,708 | 51,5 |
| sem_cache_rejeitados | 15,01 | 1065 | 0,609 | 0,838 | 0,705 | 47,0 |
| sem_reconf_histograma | 7,92 | 600 | 0,697 | 0,821 | 0,754 | 55,9 |
| sem_busca_1o_frame | 5,64 | 269 | 0,553 | 0,793 | 0,651 | 60,7 |
| combinado (KCF + limiar 0,7 + reconf. 30) | 6,22 | 529 | 0,843 | 0,800 | 0,821 | 116,7 |
| combinado + fundo `media` | 6,37 | 515 | 0,866 | 0,520 | 0,650 | 106,0 |

**Principais achados:**

1. **A tese se confirma:** a base chama a IA em **~6% dos frames**, com
   F1 0,72 de concordância, e é **~8× mais rápida** que o gabarito (54 contra
   6,7 FPS). Com KCF, F1 0,82 a ~17× a velocidade do gabarito.
2. **KCF é a melhor mudança isolada:** F1 0,72 → 0,82 (sobretudo precisão,
   0,63 → 0,80) e o dobro da velocidade. Melhorou em 3 dos 4 vídeos e empatou
   no outro. Os outros ganhos (limiar 0,7, reconfirmação a cada 30) **não se
   somam** ao do KCF: a combinação ficou igual ao KCF sozinho.
3. **Cache de rejeitados é o filtro clássico que mais economiza:** sem ele, a
   IA roda em 15% dos frames (2,5× mais) e o F1 não melhora.
4. **Busca no primeiro frame:** responde por **metade dos recortes** (530 → 269
   sem ela), mas sem ela o F1 cai de 0,72 para 0,65 (no vídeo do quarto, de
   0,66 para 0,36: o cachorro já começa deitado). Observação para o texto: a
   métrica "IA %" conta frames, e a busca é um frame só com centenas de
   recortes; por isso **recortes** é a melhor medida de custo de IA.
5. **Reconfirmação por histograma:** economiza IA (7,9% → 6,1%) com uma perda
   pequena de F1 (0,75 → 0,72).
6. **Frequência de reconfirmação:** 15 e 30 frames concordam mais que 45;
   90 piora. Mais IA, mais concordância, como esperado, mas com ganho pequeno.
7. **Fundo `media` (só técnicas de aula):** sozinho fica quase igual ao MOG2
   (F1 0,71 contra 0,72), mas combinado com KCF e limiar 0,7 o recall cai
   para 0,52. Os parâmetros interagem.
8. **ResNet-50 não é "pior":** seus pesos (versão V2, treinada com *label
   smoothing*) dão probabilidades mais baixas para o mesmo cachorro (ex.:
   0,50 e 0,61 contra 0,91 e 0,94 da ResNet-18), e os limiares calibrados
   para a ResNet-18 (0,5, e 0,72 no primeiro frame) a cortam. No vídeo da
   Ring, F1 0,0. Comparação justa exigiria recalibrar os limiares.

**Cuidados:** só 4 vídeos, e os parâmetros foram escolhidos olhando os mesmos
vídeos em que foram medidos (resultado otimista; idealmente validar em vídeos
separados). A precisão relativamente baixa da base inclui erros do próprio
gabarito (ex.: cachorro encostado na lente, que o YOLO não detecta).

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
  magras (whippet) e não reconheceu um cachorro pequeno, de costas e
  borrado. Possível evolução: *fine-tuning* com recortes próprios.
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
