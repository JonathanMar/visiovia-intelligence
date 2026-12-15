# models_local/

Pasta dos modelos ONNX. Os pesos **não** ficam no Git (são grandes e seguem a AGPL-3.0 da
Ultralytics); baixe-os com:

```bash
python3 scripts/download_models.py         # Windows: py scripts\download_models.py
```

| Arquivo | Obrigatório | O que faz | Origem |
|---|---|---|---|
| `yolov8n.onnx` | sim | veículos, motos e pessoas (COCO) | pesos oficiais YOLOv8n |
| `helmet.onnx` | sim | com/sem capacete (YOLO11s) | [helmet-detect v1.0.0](https://github.com/JonathanMar/helmet-detect/releases/tag/v1.0.0) |
| `seatbelt.onnx` | sim | com/sem cinto (YOLOv8n) | [seatbelt-training v1.0.0](https://github.com/JonathanMar/seatbelt-training/releases/tag/v1.0.0) |
| `phone_yolo11s_1280.onnx` | não | celular ao volante em vídeos enviados (experimental) | pesos oficiais YOLO11s |

Endereços e SHA-256 em [`manifest.json`](manifest.json). O script confere o hash de cada arquivo.

## Modelos extras (plugins)

Para acoplar um modelo novo (por exemplo, placas de trânsito) sem mudar o código, copie
[`plugins.example.json`](plugins.example.json) para `plugins.json`, ajuste e coloque o `.onnx`
aqui. Passo a passo em [`docs/NOVOS_MODELOS.md`](../docs/NOVOS_MODELOS.md).
