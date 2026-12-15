# Ficha dos modelos (Model Card) — VisioVia Intelligence

Os três modelos rodam em CPU pelo ONNX Runtime. Os hashes abaixo foram calculados em 2026-12-07; o endpoint
`GET /api/validation/export` recalcula hash, tamanho e data de modificação a cada exportação.
Métricas sem fonte verificável não entram aqui. A seção 4 lista o que foi descartado e por quê.

| | Detector geral | Capacete | Cinto de segurança |
|---|---|---|---|
| Arquivo | `models_local/yolov8n.onnx` | `models_local/helmet.onnx` | `models_local/seatbelt.onnx` |
| SHA-256 | `da1a32bc9b60…c05554` | `6b801febf88d…92982e` | `0b5b8fdfdbcb…3aff81` |
| Tamanho | 12.851.106 B | 37.929.906 B | 12.266.117 B |
| Arquitetura | YOLOv8n (Ultralytics), pré-treinado | YOLO11s, treinado pelo autor | YOLOv8n, treinado pelo autor |
| Origem | pesos oficiais COCO, exportados para ONNX | [helmet-detect v1.0.0](https://github.com/JonathanMar/helmet-detect/releases/tag/v1.0.0); SHA-256 confere com `SHA256SUMS.txt` da release | [seatbelt-training v1.0.0](https://github.com/JonathanMar/seatbelt-training/releases/tag/v1.0.0); o `seatbelt.onnx` e o `SHA256SUMS.txt` foram anexados à release em 2026-12-15 (o ONNX é o `best.pt` dela exportado; saídas iguais) |
| Entrada | `[1, 3, 640, 640]`, RGB, letterbox, 0–1 | idem | idem |
| Saída | `[1, 84, 8400]` (4 caixa + 80 classes) | `[1, 6, 8400]` (4 + 2) | `[1, 6, 8400]` (4 + 2) |
| Classes usadas | person (0), bicycle (1), car (2), motorcycle (3), bus (5), truck (7) | 0 `BikesHelmets`, 1 `BikesNoHelmets` | 0 `person_without_seatbelt`, 1 `person_with_seatbelt` |
| Pós-processamento | conf ≥ 0,25 (veículos), 0,40 (pessoas); NMS IoU 0,45 | conf ≥ 0,40 no recorte da moto; 3 votos por moto | conf ≥ 0,40 no recorte do veículo; 3 votos |
| Latência CPU (média ± DP; p95) | 47,7 ± 3,4 ms; 53,3 ms | 116,8 ± 5,8 ms; 128,3 ms | 45,5 ± 3,7 ms; 50,7 ms |

Latência: Intel Xeon E5-2620 v3 (12 núcleos lógicos), ONNX Runtime 1.32, 50 execuções após 5 de aquecimento.

## 1. Detector geral (YOLOv8n COCO)

- **Treino**: não retreinado. Referência oficial Ultralytics: mAP@50-95 = 37,3% no COCO val2017 (5.000 imagens).
- **Uso**: detectar e rastrear veículos, motos e pessoas; alimenta a linha virtual e os especialistas.
- **Avaliação no campus**: 1.244 detecções nos vídeos (893 veículos, 211 pessoas, 140 motos), ainda não
  validadas. Nas 32 fotografias do campus, identificou veículo em apenas 1 (pendente de contagem manual).
- **Limitações**: objetos pequenos/distantes; câmera na mão; classes COCO não distinguem moto com e sem garupa.

## 2. Capacete (YOLO11s, helmet.onnx)

- **Dados**: bases públicas do Roboflow, mescladas. 7.318 imagens de treino, 563 de validação e 361 de teste;
  teste limpo de **181** imagens sem versões aumentadas no treino/validação.
- **Treino**: 100 épocas, batch 16, 640 px, AdamW (lr0 0,001, cosseno), seed 0, GPU RTX 2060 SUPER;
  melhor época = 68 (aptidão 0,1·mAP@50 + 0,9·mAP@50-95 na validação).

| Conjunto | Formato | P | R | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| Validação (563; usada na escolha da época) | PyTorch | 82,3% | 73,5% | 77,5% | 43,4% |
| Teste limpo (181) | PyTorch | 76,3% | 63,3% | 66,8% | 35,1% |
| **Teste limpo (181)** | **ONNX (em uso)** | **72,4%** | **62,0%** | **66,3%** | **34,8%** |

Por classe (teste limpo, ONNX): mAP@50 de 84,2% para "sem capacete" e 48,3% para "com capacete".

- **Validação humana das infrações** (precisão, IC 95% de Wilson):
  - imagens de validação do dataset (não independentes): 389/397 = 98,0% (96,1–99,0);
  - vídeos do campus, primeiro processamento (12 vídeos): 24/27 = 88,9% (71,9–96,1), n < 30;
  - **vídeos do campus, conjunto final (27 trechos em 4 locais, cenas encenadas): 94/97 = 96,9% (91,3–98,9)**;
  - detector geral no conjunto final: 511/513 detecções corretas = 99,6% (98,6–99,9).
- **Limitações**: a revocação de 62% faz dos indicadores estimativas inferiores; motos distantes (< 48 px)
  não são avaliadas; garupa e bonés confundem o modelo; o teste limpo vem das mesmas bases públicas, com o mesmo
  domínio do treino.

## 3. Cinto de segurança (YOLOv8n, seatbelt.onnx v1.0.0)

- **Dados**: bases públicas mescladas (câmeras elevadas, vista pelo para-brisa). 5.840 imagens de treino,
  1.110 de validação e 306 de teste; 57 fotos originais nunca vistas pelo v1.0.0, das quais 10 eram a mesma
  fotografia do treino com outro nome (hash perceptual): ficam **47 fotos inéditas**.
- **Treino**: 150 épocas (paciência 30), batch 16, 640 px, AdamW (1e-3, cosseno), seed 42.

| Conjunto | P | R | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| Validação do v1.0.0 (com vazamento: fotos repetidas do treino) | 83,1% | 80,5% | 82,3% (inflado) | 45,0% |
| 57 fotos (com as 10 cópias) | 76,5% | 65,0% | 73,2% | 37,8% |
| **47 fotos inéditas** | **78,2%** | **66,7%** | **73,5%** (IC 95% 60,0–85,8) | **40,4%** |

Por classe (47 inéditas): mAP@50 de 80,9% para "sem cinto" e 66,2% para "com cinto".

- **Validação humana**:
  - imagens de validação do dataset (346 de 369 estão na validação do v1.0.0 e 125 são idênticas ao treino):
    190/203 = 93,6% (89,4–96,2);
  - **vídeos do campus: 0/5 no primeiro processamento e 0/3 no conjunto final**.
- **Limitações**: domínio de câmera elevada. Ao nível da rua, o cinto raramente é visível, e o modelo **não é
  aplicável** à coleta atual. Exige câmera posicionada para ver o interior do veículo.

## 4. Valores descartados ou não verificados

- Cinto "mAP@50 ≈ 0,938 / mAP@50-95 ≈ 0,622": não encontrado em nenhum log, release ou resultado do repositório.
  O único treino local em `seatbelt-training/runs/detect/seatbelt_yolov8n` chegou a mAP@50 0,760 na validação.
  **Não usado.**
- Cinto mAP@50 82,3% (release v1.0.0): medido em validação com vazamento. **Substituído** pelo teste de 57
  fotos inéditas.
- Retreino do cinto de 2026-12-06 (`seatbelt.opencode-retrain-2026-12-06.onnx`): 50,1% de mAP@50 nas mesmas
  57 imagens. **Descartado**, mantido só como arquivo.
- `tcc_validation_results/` (removido na versão 1.0.0; continua no histórico do Git): teste de fumaça com imagens sintéticas. **Não é evidência.**

## 4.1 Validação complementar (2026-12-09)

Detalhes, método e referências em `docs/JUSTIFICATIVA_TREINO_E_VALIDACAO.md`; dados em `validacao/modelos/`.

- **IC 95% por bootstrap** (2.000 reamostragens de imagens): capacete mAP@50 66,2% (60,1–72,5); cinto
  70,6% (58,4–82,9) com a reimplementação da métrica (o `val` do Ultralytics dá 73,2%).
- **Quase-duplicatas (dHash)**: 10 das "57 fotos inéditas" do cinto são a mesma foto do treino com outro nome.
  Sem elas: **47 fotos, mAP@50 73,5% (60,0–85,8)**. Esse é o número a citar. Em câmeras pouco vistas no treino,
  o cinto cai para ~53% (35–74). No capacete, os vizinhos no treino não inflaram a métrica.
- **Por fonte**: capacete > 90% de mAP@50 em motos próximas e 19,8% em câmera de rua distante.
- **Robustez**: os dois modelos perdem 20 a 30 pontos com 1/4 da resolução ou com desfoque; o cinto perde 20 a 34
  pontos com pouca luz ou ruído; compressão JPEG quase não afeta.
- **Limiar 0,40**: máximo de F1 (0,829) da classe "sem capacete" na validação.
- **Retreino do cinto descartado**: pior que o v1.0.0 em 21,3 pontos (IC 9,8–33,6; p < 0,001).

## 5. Uso pretendido e fora do escopo

- **Pretendido**: gerar indicadores agregados de condutas de risco no campus para ações preventivas e
  educativas, **com conferência humana** de cada infração.
- **Fora do escopo**: autuação, identificação de pessoas ou veículos, uso como prova, medição legal de
  velocidade, operação noturna ou com chuva sem nova avaliação.

## 6. Licenças (ponto a declarar no TCC)

O código deste repositório é MIT (`LICENSE`), mas os três modelos dependem do ecossistema Ultralytics, que é
**AGPL-3.0**:

- `yolov8n.onnx` vem dos pesos oficiais da Ultralytics (AGPL-3.0);
- `helmet.onnx` (YOLO11s) e `seatbelt.onnx` (YOLOv8n) foram treinados com a biblioteca `ultralytics`. A
  Ultralytics entende que a AGPL cobre também os modelos produzidos com seu código
  (<https://www.ultralytics.com/license>). A tese é juridicamente discutível, mas a posição conservadora é tratá-los
  como AGPL-3.0;
- o serviço em si não importa `ultralytics` (usa ONNX Runtime); a biblioteca só aparece no treino e na exportação.

Para uso acadêmico isso não impede nada. A obrigação da AGPL é disponibilizar o código-fonte completo da obra
derivada, inclusive quando ela é oferecida pela rede (seção 13; o painel conta). Como o repositório é público,
basta declarar no texto que os pesos e os componentes derivados da Ultralytics seguem a AGPL-3.0. Uma alternativa
é relicenciar o repositório como AGPL-3.0. Essa decisão cabe ao autor e não foi tomada aqui.

Para um trabalho futuro sem AGPL, os detectores-base com licença permissiva conferida na fonte são:

- YOLOX (Apache-2.0);
- MultimediaTechLab/YOLO (MIT). Não confundir com o YOLOv9 original, que é GPL-3.0;
- RT-DETR (Apache-2.0);
- D-FINE (Apache-2.0);
- RF-DETR Nano/Small/Medium/Large (Apache-2.0). Atenção: os tamanhos Atto, Femto, Pico, XL e 2XL usam a licença PML
  1.0 da Roboflow, que não é permissiva.

As regras de zona e de lotação (`domain/zone_rules.py`) não acrescentam modelo nem licença.
