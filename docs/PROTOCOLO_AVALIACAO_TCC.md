# Protocolo de avaliação — VisioVia Intelligence (TCC)

IFSULDEMINAS – Campus Muzambinho · Bacharelado em Ciência da Computação

Este documento fixa **o que é medido, em que unidade, sobre quais dados e com qual incerteza**. Ele vale
para os números da monografia, do painel (seção "Relatório científico / validação (TCC)") e das exportações
de `GET /api/validation/export`. As fórmulas estão implementadas em
`vision-platform/services/inference-service/domain/evaluation.py` e cobertas por
`vision-platform/tests/unit/test_evaluation.py`.

## 1. Objetivo

Avaliar se a plataforma identifica, com qualidade mensurável, condutas de risco no trânsito interno do campus,
para orientar ações **preventivas e educativas**. A avaliação prioriza medir bem o que existe. As infrações
foram ampliadas (eventos 6 a 12) apenas com regras sem modelo novo, e cada uma entra na mesma fila de validação.

## 2. Escopo e definições operacionais

| # | Evento | Definição operacional | Fonte no sistema |
|---|---|---|---|
| 1 | **Sem capacete** (`helmet_violation`) | Moto rastreada (COCO `motorcycle`, altura ≥ 48 px) cujo recorte estendido para cima (piloto) recebe do `helmet.onnx` a classe `BikesNoHelmets` por maioria de **3 votos**; o modelo roda a cada 4 quadros da mesma moto, com confiança ≥ 0,40. Gera **um** registro por moto. | `infrastructure/detectors/helmet_live.py` |
| 2 | **Sem cinto** (`seatbelt_violation`) | Mesma regra, aplicada a carros/caminhões/ônibus rastreados com altura ≥ 96 px e ao `seatbelt.onnx` (classe `person_without_seatbelt`). | `helmet_live.py` (`LiveSeatbeltChecker`) |
| 3 | **Contramão** (`wrong_way_violation`) | Objeto rastreado cujo centro cruza a linha virtual no sentido **oposto** ao sentido permitido configurado para a linha. Um evento por objeto e linha; histerese de 6 px; sem eventos enquanto a câmera se move. | `domain/line_crossing.py` + `api/live.py` |
| 4 | **Excesso de velocidade (estimado)** (`speed_violation`) | Velocidade **estimada** pelo deslocamento do centróide no último segundo, medido em comprimentos do próprio veículo (carro 4,5 m, moto 2 m, ônibus 12 m, caminhão 7 m), acima de `max_speed`. É um **proxy**, sem homografia, e não uma medição metrológica nem legal. Fica desativada em vídeos gravados (câmera na mão). | `api/live.py` (`CentroidTracker`) |
| 5 | **Contagem na linha** (indicador de fluxo, não infração) | Cruzamento da linha virtual por veículo (`car`, `motorcycle`, `bus`, `truck`, `bicycle`); um por objeto rastreado. | `domain/line_crossing.py` |
| 6 | **Estacionamento proibido** (`illegal_parking_violation`), CTB art. 181, XVIII/XIX | Veículo automotor (`car`, `motorcycle`, `bus`, `truck`) com o **ponto de apoio** (meio da borda inferior da caixa) dentro de uma zona `no_parking` e deslocamento ≤ 2% da largura do quadro por ≥ `parking_dwell_s` (padrão **60 s**). Esse limiar é a definição operacional de "estacionar" contra "parar". | `domain/zone_rules.py` |
| 7 | **Veículo na calçada/canteiro** (`sidewalk_violation`), art. 193 | Ponto de apoio dentro de uma zona `sidewalk` por ≥ 5 quadros seguidos. Bicicleta não entra. | `domain/zone_rules.py` |
| 8 | **Sem preferência ao pedestre** (`pedestrian_priority_violation`), art. 214, I | Veículo **em movimento** (deslocamento ≥ 0,4% por quadro) com o ponto de apoio na zona `crosswalk` enquanto há `person` com os pés na mesma faixa, por ≥ 3 quadros seguidos. | `domain/zone_rules.py` |
| 9 | **Parado sobre a faixa** (`crosswalk_stop_violation`), art. 182, VI | Veículo parado na zona `crosswalk` por ≥ 5 s. Fila e congestionamento também disparam: só a validação separa. | `domain/zone_rules.py` |
| 11 | **Conversão/retorno proibido** (`forbidden_crossing_violation`), arts. 207 (conversão) e 206, I (retorno) | O operador desenha uma **linha de regra** `forbidden` onde o movimento proibido acontece. O ponto de apoio do veículo que cruza o segmento (no sentido configurado, ou em qualquer sentido) gera um evento por objeto. Histerese de 0,6% do quadro. | `domain/zone_rules.py` (`RuleLine`) |
| 12 | **Não parou no PARE** (`stop_sign_violation`), art. 208 | Linha de regra `stop` sobre a faixa de retenção da placa PARE. Gera evento o veículo que a cruza no sentido de quem chega à placa **sem** ter ficado parado (deslocamento ≤ 1% do quadro) por ≥ 1 s nos 6 s anteriores. | `domain/zone_rules.py` (`RuleLine`) |
| 10 | **Moto com mais de um passageiro** (`moto_overload_violation`), art. 231, VII (lotação excedente) | `person` associadas à caixa da moto (pés entre o topo da moto e 25% abaixo, sobreposição ≥ 20%); decide pela maioria de **5 contagens**, com ≥ 3 ocupantes. Moto com altura < 6% do quadro não é avaliada. Não depende de zona nem de câmera fixa. | `domain/zone_rules.py` |
| 13 | **Veículo na ciclofaixa** (`bike_lane_violation`), art. 193 | Ponto de apoio de veículo automotor numa zona `bike_lane` por ≥ 5 quadros (falha de detecção de até 1 s não zera a contagem). Bicicleta não entra. | `domain/zone_rules.py` |
| 14 | **Veículo na faixa de ônibus** (`bus_lane_violation`), art. 184, III | Veículo que não é ônibus numa zona `bus_lane` por ≥ 3 s (a conversão à direita atravessa rápido). Trilha rotulada `bus` em ≥ 20% dos quadros conta como ônibus; rótulo `truck` espera mais 3 s (o COCO alterna `bus`/`truck` no mesmo ônibus). | `domain/zone_rules.py` |
| 15 | **Parado no ponto de ônibus** (`bus_stop_violation`), art. 181, XIII | Veículo que não é ônibus parado numa zona `bus_stop` por ≥ 20 s (configurável no painel). | `domain/zone_rules.py` |
| 16 | **Parado no cruzamento** (`intersection_block_violation`), art. 182, VII | Veículo parado na zona `intersection` por ≥ 5 s; sumiço maior que 1 s (oclusão) recomeça o tempo observado. Parada por semáforo dentro da área também dispara: validar. | `domain/zone_rules.py` |
| 17 | **Cruzou linha contínua** (`solid_line_violation`), art. 203, V se amarela de fluxos opostos | Linha de regra `solid` sobre a faixa contínua; cruzá-la (no sentido configurado, ou em qualquer sentido) gera um evento por objeto. Linha branca entre faixas do mesmo sentido: conferir o enquadramento no MBFT. | `domain/zone_rules.py` (`RuleLine`) |
| 18 | **Avançou o sinal vermelho** (`red_light_violation`), art. 208 | Linha de regra `red_light` na saída da faixa de pedestres, com a caixa do semáforo daquela aproximação. A cor acesa é lida da imagem (pixels brilhantes e saturados; vermelho = tom 0-6/165-179, verde/ciano = 45-100) e só troca de estado após 3 leituras iguais. Cruzar no sentido controlado com o vermelho confirmado há ≥ 1 s gera a suspeita; amarelo e estado desconhecido nunca geram. Tubarão, 4 min (3 ciclos): 61 cruzamentos, todos no verde, 0 suspeitas. | `domain/traffic_light.py`, `domain/zone_rules.py` |

As linhas de regra (11, 12, 17 e 18) são **independentes** da linha de contagem (evento 5) e da contramão (3), que não
mudam. As regras 6 a 9 e 11 a 18 usam **zonas e linhas desenhadas pelo operador** no painel Live (salvas por câmera em
`validacao/zonas.json`) e só valem com **câmera fixa**: enquanto o `CameraMotionGuard` acusa movimento, os
cronômetros zeram e nenhum evento é gerado. Nenhuma delas usa modelo novo: são regras geométricas sobre as
detecções COCO já rastreadas. Todas geram **suspeitas** para a fila de validação, não autuações. A gravidade do
art. 231, VII deve ser conferida no MBFT antes de citada.

Fora do escopo, como trabalho futuro (justificativa em `docs/NOVAS_INFRACOES_TCC.md`): uso de celular (sem modelo
pronto com licença permissiva para câmera de via) e leitura de placas (ANPR), que exigiria outro tratamento de dados pessoais.

## 3. Unidade de análise

- **Detecção** (`by=detection`): cada registro validado conta uma vez. Use para imagens avulsas e lotes de dataset.
- **Evento** (`by=event`, padrão): registros do mesmo objeto rastreado, com a mesma chave
  (`camera_id`, `track_id`, classe predita), formam **um** evento. Assim, quadros repetidos do mesmo objeto
  não viram eventos independentes. O evento é correto por **maioria estrita** dos registros validados;
  empate conta como incorreto (decisão conservadora). Registros sem `track_id` contam um a um.

As infrações 1–3 já são emitidas uma vez por objeto (votação/evento único), de modo que as duas unidades
coincidem para elas. A diferença aparece nas classes gerais (veículo, moto, pessoa), que são gravadas com
intervalo de 3 s por objeto.

## 4. Regras de contagem (TP/FP/FN)

- **Classe predita**: a categoria que o sistema gravou. Ela é preservada em `pred_category`/`pred_label` na
  primeira validação, porque a correção sobrescreve `category`/`label`/`bbox`.
- **Classe real** (decisão do avaliador):
  - marcou "correto": a classe real é a categoria final;
  - marcou "incorreto" e trocou a categoria: a classe real é a nova categoria;
  - marcou "incorreto" sem trocar: a classe real é **fundo** (não havia aquilo).
- **TP**: unidade da classe C cuja classe real é C. **FP**: unidade da classe C cuja classe real é outra ou fundo.
- **FN**: ocorrências reais de C que o sistema não apontou. Elas não aparecem na validação da fila. Por isso,
  FN só é calculado com **gabarito de ocorrências** por vídeo/câmera
  (`POST /api/validation/ground-truth`, campo `ground_truth_events`): FN = máx(gabarito − TP, 0), apenas nas
  câmeras com gabarito daquela classe. Se houver detecções pendentes nessas câmeras, o relatório marca
  **cobertura parcial**, e o FN fica superestimado.
- **TN** não é definido para detecção de objetos (o "fundo" é ilimitado) e não é reportado.

## 5. Conjuntos de dados e separação (sem vazamento)

| Uso | Conjunto | Observação |
|---|---|---|
| Treino/seleção de época (capacete) | helmet-detect: 7.318 treino / 563 validação | a validação escolheu a melhor época: **não é teste** |
| Teste offline (capacete) | **181 imagens** de teste sem versões aumentadas no treino/validação (`splits/test_clean.txt`) | comparação por nome base e MD5 |
| Treino/seleção (cinto) | seatbelt-training: 5.840 treino / 1.110 validação | a validação do v1.0.0 tinha fotos repetidas do treino |
| Teste offline (cinto) | **57 fotos originais** nunca vistas pelo v1.0.0 (`validacao/cinto_v1_ineditas_57.txt`) | o mAP@50 divulgado caiu de 82,3% para 73,2% |
| Validação humana em lote | `~/Downloads/valid` (944 arquivos = 563 val. capacete + 381 val. cinto) | **não independente** do treino: 13 imagens de capacete e 125 de cinto são idênticas ao treino (MD5); serve de referência, não de generalização |
| **Campo** | 12 vídeos de smartphone (254,8 s, 6.115 quadros) + 32 fotografias do campus | nunca usados em treino nem em ajuste de limiar |

Regras:

1. A separação é feita **por vídeo/cena**, nunca por quadro aleatório. Quadros do mesmo vídeo são correlacionados,
   e um sorteio por quadro vazaria informação entre partes.
2. **Nenhum limiar foi ajustado nos dados de campo.** Os limiares atuais (confiança 0,25/0,40, 3 votos, 48/96 px,
   histerese 6 px, proteção de movimento 0,4%) foram fixados antes da coleta, por inspeção visual em quadros
   de demonstração. Ajustes futuros devem usar uma partição de **ajuste** (por exemplo, C001–C006) e reportar
   o resultado só na partição de **teste** (C007–C012), declarada antes de olhar os números.
3. O relatório separa as métricas **por origem**: lote de dataset, vídeo gravado, upload e câmera ao vivo.
   A conclusão sobre o campus usa só a origem de campo.
4. `tcc_validation_results/` (removido na versão 1.0.0; continua no histórico do Git) continha um **teste de fumaça antigo, com imagens sintéticas** e um detector que pode
   rodar em modo de demonstração (277 FPS, 3,6 ms por imagem). **Não é evidência experimental** e não deve ser
   citado como resultado.

### Como registrar o gabarito manual

1. Assista a cada vídeo e conte: (a) veículos que cruzam a linha virtual (a mesma linha do processamento,
   `y = 0,6` em `scripts/process_videos.py`); (b) motos sem capacete; (c) travessias em contramão (se houver
   sentido permitido); (d) ocupantes sem cinto visíveis.
2. Registre no painel (bloco "Ground truth de contagem") ou via
   `POST /api/validation/ground-truth`. Os dados vão para `validacao/ground_truth.json`.
3. A contagem do sistema vem do resumo do processamento offline (`videos_local/processados/resumo.csv`,
   contador do rastreador), salvo se for informada no próprio gabarito.

## 6. Métricas

| Métrica | Onde | Observação |
|---|---|---|
| Precisão = TP/(TP+FP), com **IC 95% de Wilson** | validação humana, por classe e por origem | Wilson, e não Wald: correto com n pequeno e proporções perto de 0 ou 1 |
| Revocação = TP/(TP+FN) e **F1** | só com gabarito de ocorrências | com TP/FP/FN do mesmo escopo |
| Matriz de confusão (linhas = predito, colunas = real + fundo) | capacete, cinto, geral, eventos | `GET /api/validation/report` |
| Acurácia geral (unidades corretas ÷ validadas), com IC | relatório | mistura classes: só descritiva |
| P, R, mAP@50, mAP@50-95 | teste offline (Ultralytics `val`, IoU 0,5) | `docs/MODEL_CARD.md` |
| **MAE de contagem** = média de \|sistema − real\| por vídeo; acerto global = 1 − Σ\|erro\|/Σ real | gabarito de contagem | Equação 6 da monografia |
| Latência por modelo (média, DP, p95) e FPS | CPU Xeon E5-2620 v3, ONNX Runtime 1.32, 50 execuções após 5 de aquecimento | o pipeline completo mediu 6,3 q/s no vídeo A |
| Velocidade estimada: n, média, mín., máx., p95 | relatório (`speed`) | rotulada "estimada (proxy)" |

Toda métrica é apresentada com o **n**. Com n < 30 o painel exibe aviso, e o texto deve tratar o valor como indicativo.

## 7. Ablação (sem treino)

Script `scripts/ablation_eventos.py`, com saída em `validacao/ablacao/ablacao.{json,csv}`, também exibida no
relatório. Os modelos, a resolução e os limiares ficam fixos; cada vídeo é lido uma vez e todas as variantes
recebem as mesmas detecções.

| Variante | Contagem na linha | Capacete |
|---|---|---|
| 0 | detector sem rastreador (detecções por quadro na faixa de ±2% da linha) | cada inferência "sem capacete" vira alerta |
| 1 | + rastreador + evento único por track | por track, 1 voto |
| 2 | + histerese de 6 px | por track, 3 votos (atual) |
| 3 | + proteção contra movimento da câmera (atual) | — |
| R | contador do `CentroidTracker` (usado no processamento offline) | — |

Sem gabarito, a ablação mostra a **inflação de eventos** de cada variante. Com o gabarito de contagem, cada
variante ganha um MAE comparável.

## 8. Calibração do radar virtual e limitações

- Modelo: escala (m/px) = comprimento típico da classe ÷ extensão da caixa na direção do movimento (mediana na
  janela); v = 3,6 × mediana dos passos (px/s) na janela de 1 s × escala, com média móvel (α = 0,5) e teto de
  180 km/h. O tempo é o do próprio stream (carimbo do quadro), não o relógio de processamento.
- Por que não a escala fixa anterior (`dist_meters` / altura do quadro): ela supunha a mesma escala em toda a
  imagem. Medido em 12/12/2026 em 40 s de cada câmera pública: na BR-101 (Itajaí, pista da frente lenta) e
  na Tamoios (faixas da frente paradas, pista do fundo à direita fluindo) ela chegava a 180 e 139 km/h, com 7%
  e 10% das leituras acima de 60 km/h. A escala pelo tamanho do veículo deu máximo de 39 e 54 km/h e nenhuma
  leitura acima de 60; o máximo da Tamoios é de um carro pequeno na pista do fundo que flui (caixa de 32 px,
  onde o erro relativo é maior). Não há velocidade de referência nessas câmeras: é coerência, não acurácia.
- Mediana dos passos **projetados na direção do movimento** (o tremor lateral da caixa se cancela); andou menos
  que 1/10 do próprio tamanho em 1 s = parado. Movimento quase todo vertical (vindo de frente ou indo embora)
  **não é estimado**: a caixa inclui a altura do veículo e a medida sairia ~4× baixa. Sem medida nova (borda,
  troca de id), a última vale por no máximo 1 s e não marca excesso.
- Limitações: erra com veículos fora do tamanho típico (picape/van como "truck", carreta) e em vista de frente
  (a caixa no sentido do movimento não é o comprimento). Caixa cortada na borda e troca de id (salto ou
  mudança de tamanho na janela) são descartadas.
- Verificação recomendada: câmera **fixa**; um veículo em velocidade conhecida (velocímetro ou GPS) em pelo
  menos 3 passagens; reportar o erro.
- Sem homografia, o erro cresce longe da linha e com a inclinação da câmera. Em vídeos com câmera na mão
  (toda a coleta atual), a velocidade é **desativada**, e nenhum resultado de velocidade é reportado como medido.

## 9. Ameaças à validade

- **Interna**: o avaliador humano conhece a predição (viés de confirmação). Mitigação: a fila mostra a imagem
  com zoom; recomenda-se uma segunda revisão cega de 10% das unidades e o registro da concordância. Com o login,
  cada validação guarda o avaliador (`validated_by`), e a auditoria guarda o histórico (`docs/AUTENTICACAO.md`). Câmera na mão:
  há proteção de movimento, mas o contador usado no offline não a aplica (ver ablação).
- **Externa**: um campus, luz diurna, smartphone ao nível da rua, 12 vídeos. Não se generaliza para noite,
  chuva, câmeras elevadas nem outras instituições.
- **Construto**: a validação humana mede precisão, não revocação. "Sem cinto" depende de ver o interior do
  veículo, o que o ângulo da coleta raramente permite (0/5 corretos no campo). A velocidade é proxy.
- **Conclusão**: amostras pequenas de campo (capacete n = 27; cinto n = 5) dão IC largos. O lote de dataset
  não é independente do treino. Não se fazem testes de hipótese entre variantes com n tão pequeno.

## 10. LGPD e ética

- **Finalidade**: acadêmica e de apoio a ações educativas; **não há autuação** nem identificação de pessoas.
- **Minimização**: o sistema grava eventos agregados e o quadro do evento para conferência; não faz
  reconhecimento facial nem leitura de placas.
- **Fonte dos vídeos**: gravados pelo autor em vias internas do campus, para este estudo.
- **Armazenamento**: local (SQLite e pasta de frames fora do repositório). Imagens com pessoas não vão para os
  repositórios públicos (`.gitignore`: `models_local/test_sets/`, `videos_local/`).
- **Retenção e anonimização** (trabalho futuro/configuração): borrar rostos e placas antes de salvar o quadro;
  apagar quadros após a validação (`SAVE_FRAMES=false` desliga a gravação); prazo de retenção definido pela
  instituição. Questionário de percepção anônimo, enquadrado na Resolução CNS nº 510/2016 (art. 1º, parágrafo
  único, I).

## 11. Checklist de reprodutibilidade

- [ ] `GET /api/validation/export?format=json` salvo junto dos resultados. Ele inclui: commit git (e se há
      alterações não commitadas), data UTC, SHA-256/tamanho/mtime dos modelos, limiares, configuração da sessão
      Live (linha, sentido, `max_speed`, comprimentos de veículo da velocidade) e versões de Python/ONNX Runtime/OpenCV/NumPy.
- [ ] Modelos conferidos contra as releases: `helmet.onnx` = helmet-detect v1.0.0 (SHA-256 em `SHA256SUMS.txt`);
      `seatbelt.onnx` = seatbelt-training v1.0.0 (idêntico ao backup local de 2026-12-02).
- [ ] Listas dos conjuntos de teste versionadas (`splits/test_clean.txt`, `validacao/*.txt`).
- [ ] `scripts/process_videos.py` e `scripts/ablation_eventos.py` reexecutados com os mesmos parâmetros
      (registrados em `resumo.json` e `ablacao.json`).
- [ ] `validacao/ground_truth.json` versionado após o preenchimento.
- [ ] Testes: `python -m pytest -q vision-platform/tests`.
