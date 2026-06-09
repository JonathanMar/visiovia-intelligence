"""
MÓDULO LEGADO — NÃO UTILIZADO NO PIPELINE PRINCIPAL
=====================================================

Este módulo contém rotas da versão anterior do serviço que dependem de
componentes ainda não migrados para a arquitetura atual:

    - app.services.inference_service    (não existe)
    - app.repositories.detection_repository (não existe)
    - app.infra.database                (não existe)
    - app.infra.detectors.yolo_detector (não existe)
    - shared.schemas.prediction_response (pacote externo não instalado)

As rotas do pipeline atual estão em:
    - api/health.py     → /health/live, /health/ready
    - api/stats.py      → /api/stats, /api/timeline, /api/detections, /api/frames/{id}

Este arquivo é mantido apenas como referência histórica e NÃO é importado
pelo entrypoint principal (main.py na raiz).

Para reativar estas rotas, os módulos dependentes precisam ser recriados
na arquitetura atual (infrastructure/, domain/).
"""

# Nenhum código executável intencionalmente.
# Remova este arquivo quando as rotas legadas forem descontinuadas formalmente.