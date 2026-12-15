# Acoplar um modelo novo

O VisioVia aceita **modelos extras sem mudar o código**: um detector YOLO exportado em ONNX e descrito num arquivo
JSON passa a rodar junto com os modelos do sistema, grava as detecções no mesmo banco, aparece nos filtros e na fila de
validação do painel e ganha a sua linha em "Desempenho dos modelos", com precisão e IC 95% de Wilson.

O exemplo deste guia é um **detector de placas de trânsito** (por exemplo, o de outro TCC), mas vale para qualquer
detector: faixa de pedestres, semáforo, animal na pista, buraco, etc.

- [1. O que o modelo precisa ter](#1-o-que-o-modelo-precisa-ter)
- [2. Passo a passo](#2-passo-a-passo)
- [3. O arquivo plugins.json](#3-o-arquivo-pluginsjson)
- [4. Onde o modelo roda](#4-onde-o-modelo-roda)
- [5. Validar o modelo novo](#5-validar-o-modelo-novo)
- [6. Indo além: regras que usam o modelo](#6-indo-além-regras-que-usam-o-modelo)
- [7. Ao vivo](#7-ao-vivo)
- [8. Checklist para o pull request](#8-checklist-para-o-pull-request)

---

## 1. O que o modelo precisa ter

| Requisito | Por quê |
|---|---|
| **Detecção** (caixas) no formato **Ultralytics** (YOLOv5u, YOLOv8, YOLO11 ou mais novo) | o decodificador espera a saída `[1, 4 + nc, N]` (`cx, cy, w, h` + uma pontuação por classe) |
| Exportado para **ONNX sem NMS embutido** (padrão do `yolo export`) | o VisioVia faz o NMS (sem distinção de classe) |
| Entrada quadrada, `imgsz` múltiplo de 32 | o pré-processamento é letterbox RGB, valores em 0–1, borda 114 (igual ao treino Ultralytics) |
| Lista de classes na **mesma ordem do treino** (`names` do `data.yaml`) | a posição na lista é o `class_id` |

Não servem sem adaptação: modelos de segmentação, pose ou classificação; YOLOv5 "antigo" (saída `[1, N, 5 + nc]`);
RT-DETR e outros com saída diferente. Para eles, escreva um decodificador e um `detector_factory`
(ver `load_plugins` em [`plugins.py`](../vision-platform/services/inference-service/infrastructure/detectors/plugins.py)).

Exportação típica, depois do treino:

```bash
pip install ultralytics
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640
# gera best.onnx; confira as classes:
python -c "import onnxruntime as o; s=o.InferenceSession('best.onnx'); print(s.get_outputs()[0].shape, s.get_modelmeta().custom_metadata_map['names'])"
```

A saída deve ser `[1, 4 + nc, N]`: com 5 classes, `[1, 9, 8400]`.

---

## 2. Passo a passo

1. **Copie o modelo** para `models_local/` com um nome claro, por exemplo `models_local/placas_transito.onnx`.
2. **Crie o `models_local/plugins.json`** a partir do exemplo:

   ```bash
   cp models_local/plugins.example.json models_local/plugins.json      # Windows: copy
   ```

   e ajuste `file`, `classes` (mesma ordem do treino) e `title`. O `plugins.json` fica fora do Git: cada instalação
   tem o seu.
3. **Reinicie o serviço** (`Ctrl+C` e `./start.sh`, ou `.\start.ps1`).
4. **Confira se carregou**: entre no painel e abra <http://127.0.0.1:8000/api/models>. O modelo aparece em `plugins`
   com `"enabled": true`; se não, o campo `error` diz o motivo (arquivo não encontrado, número de classes diferente do
   ONNX, JSON inválido…). O log do serviço mostra o mesmo.
5. **Teste com uma foto**: no painel, envie uma imagem com o pipeline completo. As caixas do modelo novo aparecem
   desenhadas e as categorias dele surgem nos filtros da lista de detecções.

---

## 3. O arquivo `plugins.json`

```json
{
  "models": [
    {
      "name": "placas",
      "title": "Placas de trânsito",
      "file": "placas_transito.onnx",
      "input_size": 640,
      "conf": 0.45,
      "regions": ["full"],
      "video": true,
      "enabled": true,
      "classes": [
        { "label": "R-1",  "category": "traffic_sign_stop",       "display": "Placa PARE (R-1)" },
        { "label": "R-6a", "category": "traffic_sign_no_parking", "display": "Proibido estacionar (R-6a)" }
      ]
    }
  ]
}
```

| Campo | Obrigatório | Valores | O que faz |
|---|---|---|---|
| `name` | sim | 2–32 caracteres: minúsculas, dígitos e `_` | identifica o modelo; no banco vira `source_model = "plugin:<name>"` |
| `title` | sim | texto | nome no painel e nas métricas |
| `file` | sim | caminho | o `.onnx`; relativo à pasta do `plugins.json` ou absoluto |
| `classes` | sim | lista | uma entrada por classe, **na ordem do treino** |
| `classes[].label` | sim | texto | nome da classe no treino (vai para o campo `label` no banco) |
| `classes[].category` | sim | minúsculas, dígitos e `_` | categoria gravada; terminada em `_violation` = suspeita de infração |
| `classes[].display` | não | texto | rótulo no painel (padrão: `label`) |
| `input_size` | não (640) | múltiplo de 32 | o `imgsz` do export |
| `conf` | não (0,40) | entre 0 e 1 | confiança mínima das caixas |
| `regions` | não (`["full"]`) | `full`, `vehicles`, `motorcycles`, `persons` | onde rodar: imagem inteira e/ou recortes dos objetos achados pelo detector geral |
| `video` | não (`true`) | `true`/`false` | roda também nos vídeos enviados |
| `enabled` | não (`true`) | `true`/`false` | desliga o modelo sem apagar a configuração |

Regras de validação (o serviço recusa o arquivo inteiro e registra o erro se alguma falhar): nomes únicos; a mesma
categoria não pode aparecer em dois modelos; um modelo extra não pode usar nome ou categoria do sistema (`helmet`,
`seatbelt`, `vehicle`, `helmet_violation`, …), para que as métricas de um modelo nunca se misturem com as de outro.

**Categoria de infração ou de objeto?** Uma placa detectada é um **objeto** (`traffic_sign_stop`): ela sozinha não é
infração. Use `_violation` só quando a própria detecção já é a suspeita (por exemplo, `no_helmet_bicycle_violation`).
Infrações que dependem da placa **e** do comportamento do veículo são regras (seção 6).

Várias entradas em `models` = vários modelos extras ao mesmo tempo.

---

## 4. Onde o modelo roda

| Entrada | Roda? | O que é gravado |
|---|---|---|
| Foto enviada pelo painel (pipeline completo) | sim | todas as detecções |
| Página `/teste` (visitantes) | sim | nada: só mostra o resultado |
| Lote de imagens (validação) | sim | todas as detecções (no lote "só especialistas", também as dos modelos extras) |
| Vídeo enviado | se `"video": true` | só as categorias `_violation`, uma vez por ocorrência (como capacete e cinto) |
| Câmera ao vivo e vídeos gravados no modo ao vivo | **não** | ver seção 7 |

**Custo**: cada região é uma inferência. Com `"regions": ["full"]`, é uma inferência por imagem (ou por quadro
analisado, no vídeo). Com `"vehicles"`, uma por veículo. Em CPU, um YOLO pequeno (n/s) a 640 leva de 30 a 120 ms.

Um modelo extra com defeito (arquivo corrompido, erro numa imagem) **nunca** derruba os outros: ele é pulado e o
motivo vai para o log e para `GET /api/models`.

---

## 5. Validar o modelo novo

O mesmo protocolo dos modelos do TCC ([PROTOCOLO_AVALIACAO_TCC.md](PROTOCOLO_AVALIACAO_TCC.md)):

1. **Teste offline** em imagens que o modelo não viu no treino, sem cópias do treino (o TCC achou cópias com nome
   diferente: use hash perceptual, como em [`scripts/validacao_modelos/pares.py`](../scripts/validacao_modelos/pares.py)).
   Reporte precisão, revocação e mAP50 por classe.
2. **Validação em campo**: processe imagens ou vídeos do local de uso e confira as detecções na **Validação rápida**
   do painel (cada categoria `_violation` nova ganha um filtro na fila; as demais aparecem em "Todas"). A aba
   "Desempenho dos modelos" mostra a precisão com IC 95% de Wilson; com menos de 30 validações a amostra é marcada
   como pequena.
3. Para medir revocação em campo, use o gabarito por vídeo (`/api/validation/ground-truth`).

---

## 6. Indo além: regras que usam o modelo

Combinar a placa com o comportamento dos veículos (por exemplo, **veículo parado junto a uma placa R-6a** ou
**veículo que não para depois de uma placa R-1**) é uma **regra**: código em `domain/`, testável sem modelo. O caminho
mais curto reaproveita as regras de zona e de linha que já existem em
[`domain/zone_rules.py`](../vision-platform/services/inference-service/domain/zone_rules.py):

- as zonas de "proibido estacionar" e as linhas de "PARE" hoje são **desenhadas pelo operador**; uma regra nova pode
  **sugerir** a zona ou a linha a partir da placa detectada (a placa vira um ponto de referência na imagem);
- a infração continua sendo decidida pelo rastreador (tempo parado, travessia sem parar), com a votação e a
  conferência humana de sempre.

Para uma regra nova: escreva a função pura em `domain/`, um teste em `vision-platform/tests/unit/` com detecções
falsas (veja `test_zone_rules.py`), registre a categoria em `ZONE_CATEGORIES` e o rótulo em `api/model_metrics.py`
(`CATEGORY_NAMES`) e no painel.

---

## 7. Ao vivo

O modo ao vivo ([`api/live.py`](../vision-platform/services/inference-service/api/live.py)) roda capacete, cinto e
celular por **objeto rastreado**, com votação (`LiveHelmetChecker`, `LiveSeatbeltChecker` em
[`helmet_live.py`](../vision-platform/services/inference-service/infrastructure/detectors/helmet_live.py)). Os modelos
extras ainda não entram nesse laço, porque cada tipo de modelo pede uma política própria (uma placa é fixa e basta
detectá-la de tempos em tempos; uma infração por veículo precisa de votação por `track_id`).

Para ligar um modelo extra no ao vivo, o ponto de entrada é onde os verificadores são criados
(`_make_helmet_checker` e vizinhos, chamados no início da sessão ao vivo). Um verificador de placas, por exemplo:

```python
from infrastructure.detectors.plugins import get_plugins

class LiveSignChecker:
    """Placas são fixas: roda o modelo a cada EVERY quadros e guarda a última leitura."""
    EVERY = 30

    def __init__(self, name="placas"):
        self.plugin = next((p for p in get_plugins() if p.name == name and p.enabled), None)
        self.signs, self.n = [], 0

    def update(self, frame):
        self.n += 1
        if self.plugin and self.n % self.EVERY == 1:
            self.signs = self.plugin.model.detect(frame, full_frame=True)
        return self.signs
```

e as placas entram nas regras do quadro (seção 6). Escreva o teste com um detector falso, como
`FakeYOLO` em [`test_plugins.py`](../vision-platform/tests/unit/test_plugins.py).

---

## 8. Checklist para o pull request

- [ ] O modelo **não** vai para o Git (`*.onnx` está no `.gitignore`); publique-o numa *release* e, se for obrigatório,
      acrescente a entrada em [`models_local/manifest.json`](../models_local/manifest.json) com o SHA-256
      (`sha256sum arquivo.onnx`; no Windows `Get-FileHash arquivo.onnx`).
- [ ] O `plugins.example.json` (ou a documentação) mostra a configuração do modelo.
- [ ] Métricas offline em imagens fora do treino, com o tamanho do conjunto e a fonte.
- [ ] Licença do modelo e do dataset declaradas ([MODEL_CARD.md](MODEL_CARD.md)); modelos treinados com Ultralytics
      seguem a AGPL-3.0.
- [ ] Testes para qualquer regra ou código novo (`python -m pytest`).
