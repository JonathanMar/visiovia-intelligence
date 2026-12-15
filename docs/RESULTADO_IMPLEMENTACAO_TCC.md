# Resultado da implementação — protocolo de avaliação (TCC)

Branch `feat/protocolo-avaliacao-tcc` (a partir de `7aad78f`). Nenhum modelo foi treinado, nenhum peso foi
alterado e nenhum dado foi apagado.

## 1. O que foi feito

| Área | Arquivo | Mudança |
|---|---|---|
| Documentação | `docs/PROTOCOLO_AVALIACAO_TCC.md` | protocolo: escopo, definições operacionais, unidade de análise, TP/FP/FN, separação dos dados, métricas, ablação, calibração do radar, ameaças à validade, LGPD e checklist |
| Documentação | `docs/MODEL_CARD.md` | ficha dos 3 modelos, só com números verificados (SHA-256 conferido contra a release do capacete) |
| Métricas puras | `services/inference-service/domain/evaluation.py` | Wilson, P/R/F1, classe real, matriz de confusão, agrupamento por evento, MAE de contagem e estatísticas descritivas |
| API | `services/inference-service/api/reporting.py` | `GET /api/validation/report`, `GET /api/validation/export`, `GET`/`POST /api/validation/ground-truth` |
| Banco | `infrastructure/database/{models,database}.py` | colunas `pred_label`, `pred_category`, `pred_bbox` (migração leve com `ALTER TABLE`) e preenchimento retroativo dos registros já validados |
| Validação | `api/stats.py` | grava a predição original antes da correção; **corrige um bug**: os campos `original_*` do JSON exportado guardavam o valor já corrigido |
| Painel | `static/index.html` | seção "Relatório científico / validação (TCC)" e rótulos de velocidade "estimada (proxy)" |
| Ablação | `scripts/ablation_eventos.py` | variantes de contagem (L0–L3, LR) e de capacete (H0–H2), sem treino |
| Testes | `tests/unit/test_evaluation.py` | 26 testes (métricas e relatório com SQLite temporário) |

`api/model_metrics.py` passou a usar o mesmo `wilson_interval` do módulo puro; a saída continua a mesma.

## 2. Como usar

```bash
# reiniciar o serviço para carregar as rotas novas (a migração roda sozinha na partida)
./stop.sh && ./start.sh

# relatório (unidade: event = objeto rastreado | detection = registro)
curl 'http://localhost:8000/api/validation/report?by=event'
curl 'http://localhost:8000/api/validation/report?by=detection&camera_id=video:A001_1123339%E2%80%AFPM_C001.mov'

# exportação com snapshot de reprodutibilidade (commit, hora UTC, hash dos modelos, limiares, versões)
curl -OJ 'http://localhost:8000/api/validation/export?format=json'
curl -OJ 'http://localhost:8000/api/validation/export?format=csv'

# gabarito manual por vídeo/câmera (gera revocação, F1 e MAE de contagem)
curl -X POST localhost:8000/api/validation/ground-truth -H 'Content-Type: application/json' \
  -d '{"camera_id":"video:...C001.mov","ground_truth_vehicle_count":12,"ground_truth_events":{"helmet_violation":1}}'

# ablação (CPU; alguns minutos por vídeo)
~/.venvs/visiovia-dev/bin/python scripts/ablation_eventos.py

# testes
~/.venvs/visiovia-dev/bin/python -m pytest -q vision-platform/tests/unit
```

No painel, a seção fica logo acima da tabela de detecções. Ela tem: botões de exportação, seletor de unidade,
tabela por classe (n, TP, FP, FN, precisão e revocação com IC 95%, F1, quebra por origem, pendentes), matrizes
de confusão, bloco de configuração do experimento, formulário de gabarito com MAE, velocidade estimada e ablação.
Sem validações, o painel mostra "Sem dados suficientes".

## 3. Verificação feita

- `py_compile` em todos os arquivos alterados: ok.
- `pytest vision-platform/tests/unit`: 179 aprovados, 2 reprovados. As 2 falhas (`TestPostprocessHelmet`) já
  existiam antes desta branch e não foram tocadas.
- Sintaxe do JavaScript do painel verificada com QuickJS.
- Teste de fumaça: uvicorn em `127.0.0.1:8001` com **cópia** do banco (o servidor da porta 8000 não foi tocado).
  - `/health/live` retornou 200. A migração criou as 3 colunas e preencheu a predição original de 632 registros.
  - `/report` retornou 632 unidades validadas e acurácia 95,4% (IC 93,5–96,8).
    Sem capacete: 413/424 = 97,4% (95,4–98,5). Sem cinto: 190/208 = 91,3% (86,7–94,5). Os totais batem com
    o painel por modelo.
  - `by=bogus` retornou 422; a exportação CSV veio com `Content-Disposition` e 164 linhas.
  - O JSON traz o commit, a branch, o indicador de alterações não commitadas, os hashes e as versões.

## 4. Decisões tomadas (sem consulta, conforme pedido)

1. **Unidade padrão = evento** (`camera_id` + `track_id` + classe predita), correto por maioria estrita,
   empate = incorreto. Nas infrações, que já saem uma por objeto, coincide com a unidade "detecção".
2. **Revocação só com gabarito.** A fila de validação não vê o que o sistema perdeu. Por isso, sem gabarito o
   campo FN fica "—", e a revocação aparece num bloco separado (`with_ground_truth`), restrito às câmeras com
   gabarito, com aviso de cobertura parcial quando há pendentes nesse escopo.
3. **Predição original preservada** em colunas novas, sem alterar as existentes. O histórico anterior foi
   preenchido a partir dos JSON exportados (`original_*`) ou, na falta deles, do valor atual. Como havia o bug
   dos `original_*`, correções antigas de categoria podem não ser recuperáveis; os dados indicam um só caso
   (moto → nenhuma).
4. **Gabarito em arquivo** (`validacao/ground_truth.json`, gravação atômica, uma entrada por câmera), fora do
   SQLite: é versionável junto ao TCC e não depende do banco em `~/.local/share`.
5. **Contagem do sistema para o MAE**: o valor informado no gabarito ou, na falta dele, `veiculos_na_linha` de
   `videos_local/processados/resumo.csv`. Esse valor vem do contador do `CentroidTracker`, que **não** é o
   `LineCrossingDetector` do Live (com histerese e proteção de movimento). A ablação compara os dois.
6. **Origem dos dados separada** (`lote:` × `video:` × upload × ao vivo). As imagens de lote não são
   independentes do treino e não podem sustentar a conclusão sobre o campus.
7. **Velocidade = proxy.** Só os rótulos visíveis mudaram ("estimada", "estim."); a categoria interna
   `speed_violation` continua a mesma. O relatório traz o aviso de calibração.
8. **Valores não verificáveis descartados**: o cinto "0,938" não está em nenhum artefato, e
   `tcc_validation_results/` (removido na versão 1.0.0) era sintético. Ver `MODEL_CARD.md`, seção 4.
9. **Infrações novas**: cinco regras sem modelo novo foram acrescentadas depois (estacionamento proibido, calçada,
   preferência ao pedestre, parado na faixa e moto com mais de um passageiro). Celular, sinal vermelho, PARE e ANPR,
   além de homografia e borramento, continuam como trabalho futuro. Ver `docs/NOVAS_INFRACOES_TCC.md`.

## 5. Ablação

Executada em 2026-12-07 nos 12 vídeos do campus (6.115 quadros, cerca de 15 min de CPU). Os modelos e
limiares ficaram fixos. Resultado em `validacao/ablacao/ablacao.{json,csv}`, também exibido no painel.
**São contagens de eventos gerados, não acertos**: sem gabarito, não se sabe qual variante está mais perto
do real.

| Variante | Contagem na linha (total) | | Variante | Alertas "sem capacete" (total) |
|---|---|---|---|---|
| L0 detector sem rastreador | 868 | | H0 por inferência | 260 |
| L1 + rastreador, evento único | 55 | | H1 por moto, 1 voto | 58 |
| L2 + histerese 6 px | 47 | | **H2 por moto, 3 votos (atual)** | **27** |
| **L3 + proteção de movimento (atual)** | **22** | | | |
| LR contador do rastreador (offline) | 54 | | | |

Leitura:

- O rastreador com evento único reduz a contagem em cerca de 16 vezes (868 → 55): sem ele, cada quadro de um
  veículo parado perto da linha conta (C010/C011: 262 e 280 quadros contra 7–8 eventos).
- A histerese corta mais 15% (55 → 47), atribuível a oscilações junto à linha.
- A proteção de movimento corta mais da metade (47 → 22). A câmera estava em movimento em 4–83% dos quadros
  (fração por vídeo no CSV), e o bloqueio pode descartar cruzamentos reais. Só o gabarito diz se L3 corrige a
  supercontagem ou causa subcontagem. É a principal pergunta para o MAE.
- A votação reduz os alertas de capacete em cerca de 10 vezes (260 → 27). O total H2 = 27 coincide com as 27
  infrações de capacete validadas no campo (24 corretas). A comparação H0/H1 × H2 em precisão exige validar
  também os alertas extras de H0/H1, o que ainda não foi feito.
- LR (54), usado no `resumo.csv` e no MAE automático, fica próximo de L1, sem histerese nem proteção. Ao
  preencher o gabarito, compare-o também com L3.

## 6. Limitações que permanecem

- Sem gabarito manual preenchido: revocação, F1 e MAE ainda não têm valores. É preciso contar os 12 vídeos
  (protocolo, seção 5).
- Amostra de campo pequena (capacete n = 27; cinto n = 5). As 1.244 detecções COCO dos vídeos estão pendentes.
- Viés do avaliador único; recomenda-se uma revisão cega de 10%.
- Velocidade não validada contra referência (exige câmera fixa e passagens com velocidade conhecida).
- O servidor da porta 8000 roda o código antigo até ser reiniciado.
- Nada foi commitado.
