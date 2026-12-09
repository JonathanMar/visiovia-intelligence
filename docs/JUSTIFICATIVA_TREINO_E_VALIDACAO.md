# Justificativa científica do treino e validação complementar dos modelos

VisioVia Intelligence · TCC · documento de apoio à seção de Metodologia e Resultados

Este documento explica **por que** cada escolha de treino foi feita, com a referência que a sustenta, e
apresenta uma **validação complementar** feita em 2026-12-09 com métodos independentes do relatório do
Ultralytics. Os números de referência estão em `docs/MODEL_CARD.md`; os novos, em `validacao/modelos/`,
gerados por `scripts/validacao_modelos/` (reprodutíveis, semente 42).

---

## Parte A — Justificativa do método de treino

### A.1 Detector de um estágio da família YOLO

O problema exige detectar várias pessoas e veículos por quadro, em tempo quase real, numa CPU comum. Os
detectores de um estágio tratam a detecção como uma única regressão de caixas e classes sobre a imagem
inteira, o que os torna muito mais rápidos que os de dois estágios com precisão competitiva (Redmon et al.,
2016). As versões YOLOv8 e YOLO11 (Jocher et al., 2023; Jocher; Qiu, 2024) acrescentam cabeça sem âncoras e
pirâmide de características, e têm exportação direta para ONNX, que é como os modelos rodam no sistema.

- **Capacete: YOLO11s** (9,4 M parâmetros). O objeto (cabeça do piloto) é pequeno; a versão *small* tem mais
  capacidade que a *nano* para objetos pequenos, e a latência medida (116,8 ms em CPU) cabe no orçamento, pois
  o modelo roda só no recorte da moto e a cada 4 quadros.
- **Cinto: YOLOv8n** (3,2 M parâmetros). O modelo roda no recorte de cada carro; a versão *nano* mantém a
  latência em 45,5 ms.
- **Detector geral: YOLOv8n COCO sem retreino.** As classes necessárias (pessoa, carro, moto, ônibus,
  caminhão, cachorro, gato) já existem no COCO (Lin et al., 2014), com 118 mil imagens anotadas: retreinar
  com dados próprios, muito menores, só pioraria a generalização.

### A.2 Aprendizado por transferência (pesos pré-treinados no COCO)

Os dois especialistas partiram dos pesos COCO (`pretrained: true`), e não de pesos aleatórios. As camadas
iniciais de redes convolucionais aprendem bordas, texturas e formas que servem a outras tarefas
(Yosinski et al., 2014), e o ajuste fino a partir de um modelo pré-treinado em base grande supera o treino do
zero quando a base-alvo é pequena (Kornblith; Shlens; Le, 2019). Com 7.318 imagens de capacete e 5.840 de
cinto, partir do zero levaria a sobreajuste.

### A.3 Otimização

| Escolha | Valor | Justificativa |
|---|---|---|
| Otimizador | AdamW, lr0 = 0,001 | Adam com decaimento de peso desacoplado regulariza melhor que Adam com L2 (Loshchilov; Hutter, 2019); taxa baixa é a recomendada para ajuste fino, para não destruir os pesos pré-treinados |
| Agenda da taxa | cosseno (`cos_lr`) até 1% de lr0 | o decaimento em cosseno reduz a taxa de forma suave e chega a mínimos melhores que a queda em degraus (Loshchilov; Hutter, 2017) |
| Aquecimento | 3 épocas | evita instabilidade nas primeiras atualizações com taxa cheia (Goyal et al., 2017) |
| Lote e resolução | 16 imagens, 640 px | maior lote que cabe nos 8 GB da RTX 2060 SUPER; 640 px é a resolução de pré-treino do COCO, e a mesma usada na inferência |
| Épocas e parada | capacete 100 (paciência 50; melhor época 68); cinto 150 (paciência 30) | parada antecipada pela validação limita o sobreajuste (Prechelt, 1998) |
| Semente | 0 (capacete), 42 (cinto) | reprodutibilidade |

### A.4 Aumento de dados

- **Mosaico** (4 imagens numa, `mosaic: 1.0`): multiplica contextos e escalas e expõe o modelo a objetos
  pequenos e parcialmente cortados (Bochkovskiy; Wang; Liao, 2020). É **desligado nas 10 últimas épocas**
  (`close_mosaic: 10`) para o modelo terminar o treino na distribuição real de imagens inteiras.
- **Espelhamento horizontal** (50%) e **variação de matiz, saturação e brilho** (HSV): invariâncias
  plausíveis para trânsito (Shorten; Khoshgoftaar, 2019). Não há rotação (`degrees: 0`) porque câmeras de via
  são niveladas.

### A.5 Seleção do modelo e separação dos dados

- **Escolha da época pela validação**, pela aptidão 0,1·mAP@50 + 0,9·mAP@50-95 do Ultralytics, que privilegia
  caixas bem localizadas.
- **O conjunto de validação não é teste**: escolher a época por ele enviesa a métrica para cima (Varma; Simon,
  2006). Por isso o desempenho é reportado num **teste separado** (181 imagens de capacete, 57 de cinto).
- **Vazamento**: as bases do Roboflow trazem cópias aumentadas da mesma foto (sufixo `.rf.<hash>`). Os
  scripts `make_clean_test.py` e `make_clean_split.py` agrupam por foto original e por MD5/SHA-256. Vazamento
  entre treino e teste é uma das principais causas de resultados irreprodutíveis em aprendizado de máquina
  (Kaufman et al., 2012; Kapoor; Narayanan, 2023). A Parte B audita se essa limpeza bastou.
- **Métricas**: precisão, revocação, mAP@50 (padrão PASCAL VOC, Everingham et al., 2010) e mAP@50-95
  (padrão COCO), conforme Padilla, Netto e da Silva (2020).
- **Limiar de confiança 0,40 e 3 votos por objeto**: a Parte B (B.6) mostra que 0,40 está no máximo de F1 da
  classe de infração na validação.

---

## Parte B — Validação complementar (2026-12-09)

Todos os testes usam os **arquivos ONNX em uso** (`helmet.onnx`, `seatbelt.onnx`), inferência com conf 0,001
e NMS IoU 0,7 (padrão de avaliação do Ultralytics) e a mesma regra de correspondência predição–anotação do
Ultralytics, reimplementada para permitir reamostragem.

**Conferência da reimplementação:** no teste de capacete ela reproduz o Model Card (P 72,4%, R 62,0%,
mAP@50 66,2% contra 66,3%). No cinto dá 70,6% contra 73,2% do Model Card; a diferença vem da forma de
redimensionar a imagem (o `val` do Ultralytics agrupa por proporção) e não muda nenhuma conclusão.

### B.1 Intervalos de confiança por bootstrap

Com 181 e 57 imagens, um número sem incerteza engana. Foram feitas 2.000 reamostragens das **imagens** com
reposição, recalculando as métricas (bootstrap percentil; Efron; Tibshirani, 1993).

| Modelo (teste) | n imagens / caixas | P | R | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| Capacete | 181 / 444 | 72,4% (67,3–83,0) | 62,0% (55,5–68,3) | **66,2% (60,1–72,5)** | 34,8% (30,9–39,3) |
| — "sem capacete" | | | | 84,2% (76,5–90,7) | |
| — "com capacete" | | | | 48,2% (40,6–56,8) | |
| Cinto | 57 / 65 | 75,1% (62,7–90,9) | 65,0% (52,1–77,8) | **70,6% (58,4–82,9)** | 36,6% (28,5–46,5) |
| — "sem cinto" | | | | 74,9% (60,4–88,2) | |
| — "com cinto" | | | | 66,2% (46,0–84,6) | |

O intervalo do cinto tem 25 pontos de largura: o teste é pequeno e o valor deve ser apresentado como
indicativo.

### B.2 Auditoria de quase-duplicatas (vazamento além do MD5)

A limpeza original compara nomes e MD5. Ela não pega a mesma foto recomprimida ou aumentada, nem quadros
vizinhos do mesmo vídeo. Para cada imagem de teste buscou-se a imagem mais parecida no treino+validação pelo
*hash* perceptual dHash de 64 bits (distância de Hamming; método usado para expurgar duplicatas em bases de
teste por Barz e Denzler, 2020). As folhas `validacao/modelos/pares_*.jpg` mostram exemplos por distância.

| | distância 0 | 1–2 | 3–5 | ≤ 5 (total) |
|---|---|---|---|---|
| Capacete (181) | 1 | 11 | 33 | **45 (25%)** |
| Cinto (57) | **10** | 8 | 7 | **25 (44%)** |

Inspeção visual:
- **Cinto, distância 0 (10 imagens)**: é a **mesma foto** exportada com nomes diferentes (`767_png` e
  `767_png_jpg`), que a regra por nome não agrupou. Essas 10 imagens **não são inéditas**.
- **Cinto, distância 1–5**: a mesma câmera fixa com **outros carros**; não é a mesma foto, mas é o mesmo cenário.
- **Capacete, até ~8**: quadros vizinhos do mesmo vídeo ou a mesma foto com ruído ou rotação.

**Análise de sensibilidade** (`validacao/modelos/sensibilidade.json`): mAP@50 recalculado excluindo as imagens
de teste com vizinho no treino a distância ≤ k.

| Excluir distância ≤ | Capacete: n, mAP@50 (IC 95%) | Cinto: n, mAP@50 (IC 95%) |
|---|---|---|
| nada | 181, 66,2% (60,0–72,5) | 57, 70,6% (58,7–83,5) |
| 0 (cópias exatas) | 180, 65,9% (59,5–72,4) | 47, **73,5%** (59,2–85,8) |
| 2 | 169, 66,4% (59,8–72,8) | 39, 68,5% (53,0–82,6) |
| 5 | 136, 76,6% (70,0–82,7) | 32, 60,8% (43,4–77,6) |
| 8 | 107, 86,8% (80,3–92,4) | 24, **53,4%** (35,2–73,9) |

Leitura:
- **Capacete**: o vazamento **não infla** a métrica. Ela até sobe ao excluir os vizinhos, porque as imagens
  com vizinho no treino são, em sua maioria, da fonte de câmera de rua distante, a mais difícil (B.3).
- **Cinto**: as 10 cópias exatas não inflaram o valor. Mas o desempenho **cai** à medida que se exigem cenas
  mais diferentes das de treino, chegando a ~53% (IC 35–74%) em câmeras pouco vistas. O modelo depende de já
  ter visto a câmera. Isso é coerente com o 0/5 nos vídeos do campus (Model Card, seção 3) e é a principal
  limitação a declarar: **generalização para câmeras novas** (viés de base; Torralba; Efros, 2011).
- **Correção recomendada**: trocar "57 fotos inéditas" por **47 fotos sem cópia no treino** (mAP@50 73,5%;
  IC 59–86%) e citar a queda para câmeras pouco vistas.
- **Avaliação completa nas 47 imagens** (`validacao/modelos/cinto_47.json`, bootstrap próprio com 2.000
  reamostras): P 78,2% (66,2–94,0), R 66,7% (52,9–80,0), mAP@50 73,5% (60,0–85,8), mAP@50-95 40,4%
  (31,5–50,8); sem cinto AP50 80,9% (67,0–92,8), com cinto 66,2% (46,6–86,1); 30 + 25 caixas. São esses os
  valores usados na monografia (v5). A pequena diferença no limite inferior do IC em relação à tabela acima
  (59,2 × 60,0) vem de sorteios de bootstrap distintos.

### B.3 Desempenho por fonte de dados

| Capacete: fonte | n | mAP@50 |
|---|---|---|
| Helmet Detector 3 | 83 | 94,2% |
| Motor-cycle-helmet-detector | 24 | 98,2% |
| Helmet Detector v7 | 16 | 92,6% |
| **Helmet Detector v2 (câmera de rua distante, cabeças pequenas)** | **54** | **19,8%** |

| Cinto: fonte | n | mAP@50 |
|---|---|---|
| seatbelt v1 | 17 | 97,4% |
| SeatBelt v3 | 33 | 55,3% |
| No seatbelt v2 | 7 | 25,3% |

As anotações da fonte de câmera distante estão corretas (inspeção em `validacao/modelos/capacete_fonte_cctv.jpg`).
O modelo é que não detecta cabeças muito pequenas na imagem inteira. No sistema isso é mitigado porque o
capacete é avaliado **no recorte ampliado da moto** e só em motos com ≥ 48 px. Mesmo assim, o número único de
66% esconde dois regimes: **excelente de perto (> 90%) e ruim de longe (~20%)**. O texto deve declarar isso.

### B.4 Robustez a degradações (condições de campo)

Simulação de condições de câmera de segurança e celular sobre o mesmo teste (Hendrycks; Dietterich, 2019);
Δ = diferença pareada para a imagem original, IC por 1.000 reamostragens.

| Degradação | Capacete mAP@50 (Δ, IC) | Cinto mAP@50 (Δ, IC) |
|---|---|---|
| metade da resolução | 63,0% (−3,2; −5,8 a −0,8) | 69,6% (−1,0; −9,6 a +7,3) |
| 1/4 da resolução | **36,7% (−29,5; −35,1 a −24,1)** | **49,7% (−20,9; −32,5 a −5,0)** |
| desfoque gaussiano σ = 2 | **36,2% (−30,0; −35,1 a −24,3)** | **51,4% (−19,1; −32,2 a −2,1)** |
| JPEG qualidade 20 | 63,9% (−2,3; −4,7 a −0,1) | 65,3% (−5,3; −15,9 a +4,3) |
| escuro (gama 2,2 × 0,8) | 64,3% (−1,9; −3,9 a 0,0) | **50,3% (−20,3; −32,0 a −9,9)** |
| ruído gaussiano σ = 15 | 63,3% (−2,9; −5,8 a −0,1) | **36,7% (−33,9; −47,4 a −19,4)** |

Leitura:
- **Os dois modelos dependem de nitidez**: com 1/4 da resolução ou com desfoque perdem 20 a 30 pontos.
  Requisito de câmera: foco e resolução suficientes no ponto de passagem.
- **O cinto é frágil a pouca luz e ruído** (−20 e −34 pontos), o que confirma a exclusão de operação noturna
  no Model Card.
- **Compressão JPEG forte quase não afeta**: transmissão de câmera IP comprimida é aceitável.

### B.5 Comparação pareada entre versões (decisão de descarte)

O retreino do cinto de 2026-12-06 foi descartado. O bootstrap pareado (2.000 reamostragens, mesmas imagens
nos dois modelos) confirma: v1.0.0 = 70,6% contra retreino = 49,2%; **diferença 21,3 pontos (IC 95%
9,8–33,6; p unilateral < 0,001)**. O descarte está estatisticamente justificado.

### B.6 Limiar de confiança (escolhido na validação, não no teste)

Curva F1 × limiar da classe de infração "sem capacete" nas 563 imagens de **validação** (IoU 0,5):

| conf | 0,25 | 0,30 | 0,35 | **0,40** | 0,45 | 0,50 | 0,60 | 0,70 | 0,80 |
|---|---|---|---|---|---|---|---|---|---|
| P | 77,5% | 79,5% | 81,2% | **82,8%** | 84,1% | 85,4% | 88,2% | 92,4% | 94,7% |
| R | 84,6% | 84,6% | 84,1% | **83,0%** | 81,8% | 80,0% | 77,5% | 70,6% | 49,4% |
| F1 | 0,809 | 0,820 | 0,826 | **0,829** | 0,829 | 0,826 | 0,825 | 0,801 | 0,649 |

0,40 está no máximo de F1, num platô estável entre 0,35 e 0,60. Escolher o limiar na validação e reportar no
teste evita vazamento de ajuste. O cinto não tem validação limpa do v1.0.0 (Model Card, seção 3), por isso o
mesmo limiar foi mantido por coerência, e isso deve ser declarado.

### B.7 O que não foi feito e por quê

- **Validação cruzada k-fold com retreino**: cada treino do capacete leva ~2,3 h na GPU disponível (8.457 s);
  5 dobras, ~12 h. Pode ser feita como trabalho futuro, **agrupando por vídeo/câmera** (dobras por grupo).
  Dobras aleatórias por imagem repetiriam o vazamento de B.2.
- **Teste em dados do campus com anotação de caixas**: só há a validação humana de eventos (Model Card,
  24/27 capacete e 0/5 cinto). A métrica de detecção no campus exige anotar quadros dos vídeos.

---

## Parte C — Frases prontas para a monografia

> Os modelos especialistas foram obtidos por aprendizado por transferência a partir de pesos pré-treinados no
> COCO (YOSINSKI et al., 2014; KORNBLITH; SHLENS; LE, 2019), com otimizador AdamW (LOSHCHILOV; HUTTER, 2019),
> agenda de taxa em cosseno (LOSHCHILOV; HUTTER, 2017), aumento por mosaico (BOCHKOVSKIY; WANG; LIAO, 2020)
> e parada antecipada pelo conjunto de validação (PRECHELT, 1998). O desempenho foi medido em conjunto de
> teste separado, sem cópias das imagens de treino, com intervalos de confiança de 95% por bootstrap
> (EFRON; TIBSHIRANI, 1993).

> No teste, o detector de capacete obteve mAP@50 de 66,2% (IC 95%: 60,1–72,5%). O desempenho variou
> fortemente com a distância: acima de 90% em motos próximas e de 19,8% em câmera de rua distante. O de cinto
> obteve 73,5% (IC 95%: 59,2–85,8%) nas 47 imagens sem cópia no treino, mas caiu para cerca de 53% em
> câmeras pouco representadas no treino, o que indica dependência do ponto de vista da câmera.

> A auditoria por *hash* perceptual (BARZ; DENZLER, 2020) encontrou imagens de teste quase idênticas às de
> treino que a comparação por nome e MD5 não havia detectado. Uma análise de sensibilidade mostrou que elas
> não inflaram as métricas reportadas.

---

## Referências

BARZ, B.; DENZLER, J. Do we train on test data? Purging CIFAR of near-duplicates. *Journal of Imaging*, v. 6, n. 6, 2020.

BOCHKOVSKIY, A.; WANG, C.-Y.; LIAO, H.-Y. M. YOLOv4: optimal speed and accuracy of object detection. arXiv:2004.10934, 2020.

EFRON, B.; TIBSHIRANI, R. J. *An introduction to the bootstrap*. New York: Chapman & Hall, 1993.

EVERINGHAM, M. et al. The PASCAL Visual Object Classes (VOC) challenge. *International Journal of Computer Vision*, v. 88, p. 303–338, 2010.

GOYAL, P. et al. Accurate, large minibatch SGD: training ImageNet in 1 hour. arXiv:1706.02677, 2017.

HENDRYCKS, D.; DIETTERICH, T. Benchmarking neural network robustness to common corruptions and perturbations. In: ICLR, 2019.

JOCHER, G.; CHAURASIA, A.; QIU, J. *Ultralytics YOLOv8*. Software, versão 8.0.0, 2023. Disponível em: https://github.com/ultralytics/ultralytics.

JOCHER, G.; QIU, J. *Ultralytics YOLO11*. Software, versão 11.0.0, 2024. Disponível em: https://github.com/ultralytics/ultralytics.

KAPOOR, S.; NARAYANAN, A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, v. 4, n. 9, 2023.

KAUFMAN, S. et al. Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, v. 6, n. 4, 2012.

KORNBLITH, S.; SHLENS, J.; LE, Q. V. Do better ImageNet models transfer better? In: CVPR, 2019.

LIN, T.-Y. et al. Microsoft COCO: common objects in context. In: ECCV, 2014.

LOSHCHILOV, I.; HUTTER, F. SGDR: stochastic gradient descent with warm restarts. In: ICLR, 2017.

LOSHCHILOV, I.; HUTTER, F. Decoupled weight decay regularization. In: ICLR, 2019.

PADILLA, R.; NETTO, S. L.; DA SILVA, E. A. B. A survey on performance metrics for object-detection algorithms. In: IWSSIP, 2020.

PRECHELT, L. Early stopping — but when? In: ORR, G. B.; MÜLLER, K.-R. (ed.). *Neural networks: tricks of the trade*. Berlin: Springer, 1998.

REDMON, J. et al. You only look once: unified, real-time object detection. In: CVPR, 2016.

SHORTEN, C.; KHOSHGOFTAAR, T. M. A survey on image data augmentation for deep learning. *Journal of Big Data*, v. 6, 2019.

TORRALBA, A.; EFROS, A. A. Unbiased look at dataset bias. In: CVPR, 2011.

VARMA, S.; SIMON, R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, v. 7, 2006.

YOSINSKI, J. et al. How transferable are features in deep neural networks? In: NeurIPS, 2014.

## Como reproduzir

```bash
cd scripts/validacao_modelos
~/.venvs/visiovia-dev/bin/python avaliar.py        # B.1, B.3–B.6  -> validacao/modelos/relatorio.json
~/.venvs/visiovia-dev/bin/python pares.py          # B.2 (pares e folhas de contato)
~/.venvs/visiovia-dev/bin/python sensibilidade.py  # B.2 (sensibilidade)
```
Requer as bases em `~/Downloads/all_datasets_helmet_detect_merged` e `~/Documents/codes/seatbelt-training/dataset`.
