from typing import Optional
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    APP_NAME: str = "visiovia-edge"

    # --- Câmera ---
    RTSP_URL: str = Field(...)
    CAMERA_ID: str = "camera-01"

    # Resolução de captura do stream RTSP (entrada do pipeline, antes do resize do modelo)
    STREAM_WIDTH: int = 640
    STREAM_HEIGHT: int = 360

    # --- Modelos (padrão: <repo>/models_local; pode sobrescrever por env) ---
    _REPO_ROOT: str = str(Path(__file__).resolve().parents[4])
    _MODELS_DIR: str = str(Path(_REPO_ROOT) / "models_local")

    # --- Modelo Capacete (ONNX customizado) ---
    MODEL_PATH: str = str(Path(_MODELS_DIR) / "helmet.onnx")
    INPUT_WIDTH: int = 640   # helmet.onnx (YOLO11s, helmet-detect) espera [1,3,640,640]
    INPUT_HEIGHT: int = 640
    CONFIDENCE_THRESHOLD: float = 0.5

    # --- Modelo Cinto de Segurança (ONNX customizado) ---
    SEATBELT_MODEL_PATH: str = str(Path(_MODELS_DIR) / "seatbelt.onnx")
    SEATBELT_INPUT_WIDTH: int = 640
    SEATBELT_INPUT_HEIGHT: int = 640
    SEATBELT_QUEUE_SIZE: int = 4

    # --- Modelo Detecção de Pista (Segmentação) ---
    ROAD_MODEL_PATH: str = str(Path(_MODELS_DIR) / "road.onnx")
    ROAD_INPUT_WIDTH: int = 1024
    ROAD_INPUT_HEIGHT: int = 1024

    # --- Modelos extras (plugáveis): ver docs/NOVOS_MODELOS.md ---
    # JSON com a lista de modelos YOLO/ONNX adicionais (ex.: placas de trânsito). Sem o arquivo, nenhum.
    PLUGINS_PATH: str = str(Path(_MODELS_DIR) / "plugins.json")

    # --- Modelo Geral (YOLOv8n COCO) ---
    COCO_MODEL_PATH: str = str(Path(_MODELS_DIR) / "yolov8n.onnx")
    COCO_INPUT_WIDTH: int = 640
    COCO_INPUT_HEIGHT: int = 640
    COCO_CONFIDENCE_THRESHOLD: float = 0.25

    # --- Pipeline ---
    TARGET_FPS: int = 5
    FRAME_SKIP: int = 2          # processa 1 a cada N frames
    MAX_QUEUE_SIZE: int = 2      # frame_queue (sempre frames frescos)
    MOTO_QUEUE_SIZE: int = 4     # moto_queue
    DETECTION_QUEUE_SIZE: int = 200

    # --- Modos de execução ---
    # false → só API/dashboard: não inicia capture/primary/helmet/seatbelt/persistence
    ENABLE_BACKGROUND_PIPELINE: bool = True
    # false → a câmera sintética (demo_synthetic) some da lista e /api/live/start retorna 403
    ALLOW_SYNTHETIC_DEMO: bool = True

    # --- Vídeos gravados (aparecem como câmeras "video:<arquivo>" no modo Live) ---
    VIDEOS_DIR: str = str(Path(_REPO_ROOT) / "videos_local")
    # true → reproduz no ritmo do vídeo (apresentação); false → processa o mais rápido possível
    VIDEO_REALTIME: bool = True
    # Vídeo gravado: pula quadros quando o processamento não acompanha o tempo real (exibição
    # fluida). Desligado por padrão: processar todos os quadros mantém os resultados idênticos
    # entre execuções e máquinas, o que a validação do TCC exige.
    VIDEO_DROP_FRAMES: bool = False
    # Dispositivo do ONNX Runtime: auto (CUDA se houver, senão CPU), cuda ou cpu
    # Origens extras aceitas em requisições que alteram dados (ex.: o domínio do frontend na
    # Vercel que faz proxy para este backend), separadas por vírgula
    AUTH_ALLOWED_ORIGINS: str = ""
    # Segredo que um proxy confiável envia em X-Proxy-Secret para o backend aceitar o IP do
    # visitante em X-Vercel-Forwarded-For/X-Real-IP (vazio: usa só o IP da conexão)
    PROXY_SECRET: str = ""
    INFERENCE_DEVICE: str = "auto"
    # Lote por pasta: só dentro do projeto, dos datasets ou destas pastas extras (vírgula)
    BATCH_ALLOWED_DIRS: str = ""
    UPLOAD_VIDEO_MAX_MB: int = 2048
    CUDA_DEVICE_ID: int = 0
    # Datasets rotulados (lotes de validação no dashboard)
    HELMET_DATASET_DIR: str = str(Path.home() / "Downloads" / "all_datasets_helmet_detect_merged")
    SEATBELT_DATASET_DIR: str = str(Path.home() / "Documents" / "codes" / "seatbelt-training" / "dataset")
    SEATBELT_CLEAN_DATASET_DIR: str = str(Path.home() / "Documents" / "codes" / "seatbelt-training" / "dataset_clean")
    # Conjuntos de teste por contexto, montados a partir da validação
    TEST_SETS_DIR: str = str(Path(_REPO_ROOT) / "models_local" / "test_sets")
    # Protocolo de avaliação (docs/PROTOCOLO_AVALIACAO_TCC.md)
    GROUND_TRUTH_PATH: str = str(Path(_REPO_ROOT) / "validacao" / "ground_truth.json")
    # Zonas (polígonos) das regras de calçada, faixa e proibido estacionar, por câmera
    ZONES_PATH: str = str(Path(_REPO_ROOT) / "validacao" / "zonas.json")
    # Local (lat/lon no Campus Muzambinho) de cada câmera/vídeo de celular, para o mapa de pontos quentes
    CAMPUS_LOCATIONS_PATH: str = str(Path(_REPO_ROOT) / "validacao" / "locais_campus.json")
    ABLATION_PATH: str = str(Path(_REPO_ROOT) / "validacao" / "ablacao" / "ablacao.json")
    OFFLINE_VIDEO_SUMMARY: str = str(Path(_REPO_ROOT) / "videos_local" / "processados" / "resumo.csv")

    # Especialistas (capacete/cinto) em upload de imagem: confiança mínima das caixas
    SPECIALIST_CONF: float = 0.40
    # Capacete no Live: o modelo helmet.onnx roda em recortes das motos rastreadas
    # Imagem enviada ao navegador (não afeta a detecção): pelo site passam ~300 KB/s; 640 px e
    # qualidade 60 dão ~58 KB por quadro (1280 px/75 davam ~280 KB e ~1 quadro/s)
    LIVE_STREAM_MAX_WIDTH: int = 640
    # Stream ao vivo direto pelo túnel (a Vercel segura o SSE em ~1 quadro/s): "" automático, "off", ou origem
    LIVE_DIRECT_STREAM_ORIGIN: str = ""
    LIVE_STREAM_JPEG_QUALITY: int = 60
    LIVE_HELMET: bool = True
    LIVE_HELMET_CONF: float = 0.40        # confiança mínima da caixa do modelo de capacete
    LIVE_HELMET_EVERY_N: int = 4          # roda a cada N frames por moto (custo de CPU)
    LIVE_HELMET_MIN_VOTES: int = 3        # votos para decidir com/sem capacete
    LIVE_HELMET_MIN_BOX_PX: int = 48      # motos menores que isso (altura) não são avaliadas
    # Cinto no Live: seatbelt.onnx em recortes dos carros/caminhões/ônibus rastreados.
    # O modelo foi treinado com câmeras de trânsito elevadas (vista pelo para-brisa).
    LIVE_SEATBELT: bool = True
    LIVE_SEATBELT_MIN_BOX_PX: int = 96    # veículos menores que isso (altura) não são avaliados
    # Celular ao volante (experimental, docs/CELULAR_AO_VOLANTE.md): desligado por padrão porque o
    # detector COCO genérico não acha o celular em vistas externas; PHONE_MODEL_PATH aceita um modelo
    # especialista treinado com câmeras de via, com as classes (pessoa, celular) em PHONE_CLASS_IDS.
    LIVE_PHONE: bool = False
    PHONE_MODEL_PATH: str = ""            # vazio = YOLOv8n COCO (person = 0, cell phone = 67)
    PHONE_CLASS_IDS: tuple[int, int] = (0, 67)
    PHONE_CONF: float = 0.25
    LIVE_PHONE_MIN_BOX_PX: int = 160      # carros menores que isso (altura) não são avaliados
    # Vídeo enviado (infrastructure/detectors/phone_video.py): recorte do quadro ORIGINAL + YOLO11s
    # COCO a 1280. Sem o arquivo do modelo, fica desligado (o vídeo segue sem esta suspeita).
    VIDEO_PHONE: bool = True
    VIDEO_PHONE_MODEL_PATH: str = str(Path(_MODELS_DIR) / "phone_yolo11s_1280.onnx")

    # --- Login (api/auth.py, core/auth_middleware.py) ---
    AUTH_ENABLED: bool = True
    AUTH_SESSION_HOURS: float = 12.0      # validade máxima da sessão
    AUTH_IDLE_MINUTES: float = 120.0      # encerra a sessão após esse tempo sem uso
    AUTH_MAX_FAILED: int = 5              # tentativas erradas seguidas antes do bloqueio
    AUTH_LOCK_MINUTES: float = 15.0       # duração do bloqueio da conta
    AUTH_TEMP_PASSWORD_HOURS: int = 72   # validade da senha provisória
    AUTH_COOKIE_NAME: str = "visiovia_session"
    AUTH_COOKIE_SECURE: Optional[bool] = None   # None = automático (Secure quando a requisição é HTTPS)
    # Acesso de teste (papel "visitante": câmeras públicas + teste de imagens, sem os vídeos gravados)
    AUTH_SIGNUP_ENABLED: bool = True      # tela de login mostra "Criar conta"
    DEMO_ENABLED: bool = True             # /demo entra direto na conta de demonstração
    DEMO_USERNAME: str = "visitante"
    DEMO_SESSION_HOURS: float = 4.0
    DEMO_LIVE_MAX_MINUTES: float = 10.0   # câmera aberta por visitante para sozinha depois disso
    DEMO_LIVE_MAX_SESSIONS: int = 3       # câmeras públicas abertas por visitantes ao mesmo tempo (CPU)
    SURVEY_URL: str = ""                  # link do questionário (aparece na página de teste)

    # --- Linha de Contagem ---
    COUNTING_LINE_Y: float = 0.7      # posição Y normalizada (0=topo, 1=base)
    COUNTING_LINE_ROI_MARGIN: float = 0.15  # margem ± da linha para ROI prioritária

    # --- Armazenamento de frames ---
    SQLITE_PATH: str = "/data/visiovia.db"
    FRAMES_DIR: str = "/data/frames"
    SAVE_FRAMES: bool = True
    FRAME_JPEG_QUALITY: int = 80  # 0-100

    # --- Classes COCO relevantes ---
    PERSON_CLASS: int = 0
    MOTORCYCLE_CLASS: int = 3
    # bicycle=1, car=2, motorcycle=3, bus=5, truck=7
    VEHICLE_CLASSES: list[int] = [1, 2, 3, 5, 7]

    # --- Logging ---
    LOG_LEVEL: str = "INFO"
    ENABLE_DEBUG: bool = False

    class Config:
        env_file = ".env"


settings = Settings()