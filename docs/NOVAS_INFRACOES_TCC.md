# Ampliação das infrações — análise crítica e decisões

Data: 2026-12-07. Branch `feat/protocolo-avaliacao-tcc`. Este documento registra quais infrações novas foram
avaliadas, por que sete entraram, por que as outras ficaram de fora e quais modelos prontos existem para elas.
Os artigos foram conferidos no texto compilado da Lei 9.503/1997
(<https://www.planalto.gov.br/ccivil_03/leis/l9503compilado.htm>).

## 1. Critérios usados para escolher

1. **A situação existe no campus.** Os frames de `validacao/fotos/frames` mostram:
   - avenida com canteiro central, pavimento intertravado e calçadas;
   - placas R-6a "Proibido estacionar", inclusive uma de "TÉRMINO";
   - lombada/travessia elevada e faixa de pedestres desbotada;
   - placa de 40 km/h e estacionamento de motos;
   - **nenhum semáforo**. Há um ponto com placa **PARE**, um com lombada e trechos com **conversão proibida**
     (informação do autor, 2026-12-07).
2. **Viável sem treinar modelo novo.** O tempo até a defesa não comporta um novo ciclo de coleta, rótulo, treino e
   validação, e um modelo novo sem validação no campus enfraqueceria o trabalho.
3. **Licença limpa.** Só entram modelos de terceiros com licença permissiva conferida na fonte (MIT, Apache-2.0, BSD,
   CC-BY).
4. **Validável pela fila existente.** Cada evento gera um registro com snapshot e entra na mesma métrica de precisão
   (Wilson) que capacete, cinto e contramão já usam.
5. **Risco LGPD baixo.** Não identificar pessoas nem veículos.

## 2. Decisão

| Prioridade | Infração | CTB | Situação | Por quê |
|---|---|---|---|---|
| 1 | Sem preferência ao pedestre na faixa | 214, I (gravíssima) | **Implementada** | Maior gravidade, relevância educativa direta para o campus, e só precisa de COCO `person` e veículo mais um polígono |
| 2 | Estacionamento em local proibido | 181, XVIII (R-6a, média) / XIX (R-6c, grave) / VIII (passeio, grave) | **Implementada** | As placas R-6a existem e a infração é a mais frequente em campus. Regra de tempo de permanência sobre o tracker |
| 3 | Veículo na calçada ou canteiro | 193 (gravíssima, multa ×3) | **Implementada** | Mesma infraestrutura de zona, regra simples e alta gravidade |
| 4 | Moto com mais de um passageiro | 231, VII (lotação excedente; gravidade a conferir no MBFT) | **Implementada** | Conta `person` associadas à moto, sem modelo novo. O ponto fraco é a oclusão, por isso a regra usa votação e exige ≥ 3 ocupantes |
| 5 | Parado sobre a faixa de pedestres | 182, VI (leve) | **Implementada** | Custo quase zero (mesma zona da regra 1). Valor pedagógico, gravidade baixa |
| — | Uso de celular ao volante | 252, V + parágrafo único (gravíssima) | **Não implementada** | Não há peso pronto com licença permissiva para câmera de via. O FPI-Det (MIT) tem só dados, de cena geral, sem pesos. O COCO `cell phone` é minúsculo atrás do para-brisa, e o cinto já mostrou o problema (0/5 em campo). Exigiria dataset próprio |
| 6 | Não parar no PARE | 208 (gravíssima) | **Implementada** | Há uma placa PARE no campus. A regra fica sobre o rastreador: o veículo cruza a linha de retenção sem ter ficado parado ≥ 1 s antes |
| 7 | Conversão/retorno em local proibido | 207 (grave) / 206, I (gravíssima) | **Implementada** | Há conversões proibidas no campus. O operador desenha uma linha onde o movimento proibido acontece, e quem a cruza comete a infração. Só geometria |
| — | Avanço de sinal vermelho | 208 (gravíssima) | **Não implementada** | Não há semáforo no campus. Se houver em outro local, o classificador de estado do semáforo do Autoware (Apache-2.0, ONNX) é utilizável citando a fonte |
| — | Velocidade na lombada | — | **Não implementada** | A lombada não é infração por si. O que interessaria é a velocidade sobre ela, e a velocidade do sistema é um proxy sem calibração (`dist_meters`) e desligado em vídeo gravado. Com câmera fixa e homografia calibrada com 4 pontos medidos no chão, vira trabalho futuro |
| — | Placa ausente ou ilegível | 230, IV/VI (gravíssima) | **Não implementada** | Existe detector pronto: open-image-models, MIT, `yolo-v9-*-license-plates` em ONNX, mAP50 de 0,86 a 0,97. Mas a origem dos pesos não está documentada, e a placa é dado pessoal indireto (LGPD), o que exigiria anonimização e parecer do CEP. Fica como trabalho futuro |
| — | Passageiro sem capacete | 244, II | **Coberta parcialmente** | O `helmet.onnx` já avalia o recorte da moto inteira, com piloto e garupa juntos. Separar por pessoa exigiria reavaliar o modelo |
| — | Criança menor de 10 anos na moto | 244, V | **Descartada** | A altura da caixa como indicador de idade não tem validade e é eticamente frágil |
| — | Farol apagado (moto, de dia) | 250, I, d | **Descartada** | A luminância do farol varia com sol e reflexos, e não há modelo nem dado rotulado |

## 3. O que foi implementado

- `vision-platform/services/inference-service/domain/zone_rules.py`: regras puras, sem I/O, testadas em
  `tests/unit/test_zone_rules.py` (23 testes). As definições operacionais estão na tabela do protocolo, eventos
  6 a 10.
- Live (`api/live.py`):
  - zonas por câmera em `GET/POST /api/live/zones`, gravadas em `validacao/zonas.json`;
  - desenho das zonas e do selo de infração no vídeo;
  - contagem por regra no `/status` e no SSE;
  - um registro por (infração, objeto) no banco, com `source_model="zone-rules"` e snapshot.
- Painel: cartão "Regras de zona e lotação". O operador desenha os polígonos clicando sobre o vídeo e termina com
  duplo clique. O cartão também ajusta o tempo de estacionamento. As cinco categorias novas entram nos filtros, na
  fila de validação, na correção de classe, no relatório científico (grupo "zonas") e no desempenho por modelo
  ("Zonas e lotação").
- Relatório (`/api/validation/report`) e gabarito: as cinco categorias são aceitas como infrações.

### Linhas de regra (PARE e conversão proibida)

- No painel, escolha "Linha: PARE" ou "Linha: conversão/retorno proibido" e clique nas duas pontas sobre o vídeo.
  A linha é **separada** da linha de contagem e da contramão, que continuam como estavam.
- **PARE**: desenhe a linha sobre a faixa de retenção. O sentido padrão é o primeiro da linha; ajuste na lista
  para o sentido de quem **chega** à placa. Quem sai pela via não deve ser cobrado.
- **Conversão proibida**: desenhe a linha atravessando a entrada da via em que a conversão é proibida. Se a via
  é de mão dupla e só a entrada é proibida, defina o sentido de entrada.
- Parâmetros (via `POST /api/live/zones`, `params`): `stop_min_s` (1 s), `stop_px` (1% do quadro) e
  `stop_window_s` (6 s).

## 4. Como validar no TCC (o que falta fazer em campo)

Os 12 vídeos atuais foram gravados com o **celular na mão**, e a câmera esteve em movimento em 4% a 83% dos
quadros. Nessas condições as regras de zona ficam pausadas. Para medir as regras 1, 2, 3 e 5:

1. Grave de 3 a 5 vídeos com o celular **num tripé**, 10 a 15 min cada, em pontos com placa R-6a, faixa de
   pedestres e calçada no enquadramento. Grave também o ponto do **PARE** (de lado, para ver a parada antes da
   faixa) e os pontos de **conversão proibida**.
2. Carregue cada vídeo no Live. Desenhe as zonas sobre a sinalização real: o polígono `no_parking` só no trecho
   coberto pela placa, entre a placa e a placa "TÉRMINO". Só então rode o vídeo.
3. Valide todos os eventos na fila (TP/FP) e registre o gabarito manual por vídeo (`ground_truth_events`), o que
   dá a revocação.
4. Declare os limiares (60 s, 5 quadros, 3 quadros, 5 s, 5 votos; PARE: 1 s parado, 1% do quadro, 6 s) como parâmetros fixados **antes** da coleta.
   Ajustá-los olhando o resultado é vazamento.

A regra da moto (4) funciona também com câmera na mão e pode ser avaliada nos vídeos atuais.

Limitações conhecidas:

- O `CentroidTracker` perde a trilha após cerca de 15 quadros sem detecção, então um veículo ocluído por mais tempo
  recomeça o cronômetro do estacionamento (subestima).
- Fila e trânsito lento sobre a faixa geram falsos positivos de "parado na faixa".
- Pessoa em pé na calçada junto à faixa pode cair dentro do polígono. Desenhe a faixa justa.

## 5. Modelos pesquisados (licença conferida na fonte)

| Uso | Recurso | Licença | Observação |
|---|---|---|---|
| Lotação/associação piloto–moto | iHubData-Mobility/public-motorcycle-violations | MIT | YOLOv4 Darknet; precisaria converter. Não usado: a regra COCO basta para o escopo |
| Estado do semáforo | AutowareFoundation/traffic_light_classifier (Hugging Face) | Apache-2.0 | ONNX MobileNetV2; semáforos japoneses |
| Detecção de semáforo | Kazuhito00/openlenda | Apache-2.0 | YOLOX |
| Placa | ankandrew/open-image-models | MIT (repositório) | Origem dos pesos não documentada |
| Placa | OpenCV Zoo YuNet LPD | Apache-2.0 | Só placas chinesas, sem métricas |
| Celular | FPI-Det | MIT | Só dataset, sem pesos, cenas gerais |

Os datasets do Roboflow Universe costumam ser CC BY 4.0, mas a licença do dataset não se estende aos pesos. Pesos
treinados lá com YOLOv8/11 continuam derivados da Ultralytics (AGPL-3.0). Ver `MODEL_CARD.md`, seção 6.

## 6. Valor jurídico

Nenhum evento do sistema tem valor de autuação. O CTB exige equipamento homologado e aferido. Todos os eventos são
triagem para validação humana e servem a ações educativas, como no restante do protocolo.

## 7. Desempenho (FPS) dos vídeos

Medição em 2026-12-07, Intel Xeon E5-2620 v3, CPU, sem GPU. O roteiro de medição mede cada etapa do laço do Live.

| Etapa (vídeo C003, 1280×720) | Antes | Depois |
|---|---|---|
| Detector COCO (pré + modelo + pós) | 114 ms | 66–78 ms |
| Laço completo | 134 ms (**7,5 fps**) | 100 ms (**10 fps**) |

O que foi feito:

1. **Pós-processamento do COCO vetorizado.** Um laço Python por 8.400 caixas custava cerca de 60 ms por quadro;
   com numpy, o custo caiu para cerca de 1 ms. A saída é **idêntica** à anterior: comparação feita em 120 quadros
   reais e 20 tensores aleatórios, com 0 diferenças.
2. **Painel limitado a 10 fps.** O canal SSE consultava o estado a cada 100 ms; agora consulta a cada 30 ms.
3. **Gravação em thread.** Os JPEGs e o SQLite agora são gravados numa fila com espera, sem descarte; o fim do
   vídeo só é anunciado depois que a fila esvazia. Os registros de duas execuções do mesmo vídeo, antes e depois
   da mudança, são idênticos (44 = 44).
4. **Caixa "Tempo real" no painel** (marcada por padrão; parâmetro `realtime` de `POST /api/live/start`).
   Quando o processamento não acompanha o vídeo, ela pula quadros para tocar na velocidade real (o C004, de
   16,5 s, rodou em 17,5 s, processando 93 de 394 quadros). **Nas rodadas de validação do TCC, desmarque**:
   processar todos os quadros dá resultados idênticos entre execuções e máquinas, e mais quadros por objeto
   (votos do capacete, sequências das zonas). Sem o parâmetro, a API usa `VIDEO_DROP_FRAMES` (padrão `false`).

O que limita agora: o tempo de inferência dos modelos. COCO leva cerca de 50–70 ms e o capacete (YOLO11s) cerca
de 115 ms por moto avaliada, em CPU. Com várias motos no quadro, o capacete domina (C004: 8,5 fps). Sem GPU, os
próximos ganhos exigem trocar de modelo (YOLO11n no capacete) ou reduzir a entrada para 480 px. As duas opções
mudam a acurácia e exigiriam revalidar, por isso não foram feitas.
