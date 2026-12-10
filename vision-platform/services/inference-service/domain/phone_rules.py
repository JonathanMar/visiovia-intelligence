"""
phone_rules.py — Celular ao volante (CTB, art. 252, parágrafo único; MBFT 763-31 e 763-32).

Fluxo por carro rastreado (ver infrastructure/detectors/phone_live.py):

1. **Frente do carro**: só a vista frontal mostra o motorista pelo para-brisa. Sem um
   classificador de orientação, usa-se o movimento: o carro que se APROXIMA da câmera cresce
   na imagem (altura da caixa aumenta) e mostra a frente; o que se afasta mostra a traseira, e
   o que cruza de lado não mostra o para-brisa. Só a aproximação habilita a verificação.
2. **Recorte do para-brisa**: parte de cima da caixa do carro, ampliada para o detector.
3. **Lado do motorista**: no Brasil o volante fica à ESQUERDA do carro; visto de frente, o
   motorista aparece na metade DIREITA da imagem do carro (``DRIVER_SEAT``).
4. **Celular junto do motorista**: o detector procura pessoas e celulares no recorte; conta
   só o celular dentro da caixa (ampliada) da pessoa do lado do motorista, fora da faixa de
   baixo do para-brisa (suporte no painel é permitido e não é "segurar ou manusear").
5. **Votação**: o celular aparece e some (mão, reflexo); decide-se com ``min_hits``
   observações positivas que sejam pelo menos ``min_frac`` das verificações do carro.

Limitações medidas (docs/CELULAR_AO_VOLANTE.md): o detector COCO genérico não encontrou o
celular em fotos externas reais nem com o recorte ampliado, e no quadro inteiro confunde
carros vistos de cima com celulares. Por isso a verificação vem DESLIGADA por padrão
(``LIVE_PHONE=false``) e aceita um modelo especialista (``PHONE_MODEL_PATH``) treinado com
imagens de câmeras de via. Toda saída é suspeita para validação humana, não autuação.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

PHONE_VIOLATION = "phone_violation"
DRIVER_SEAT = "left"            # Brasil: volante à esquerda do veículo


@dataclass
class PhoneParams:
    approach_growth: float = 0.12   # altura da caixa cresce ≥ 12% na janela = aproximando-se
    approach_window_s: float = 1.0  # ... medido em pelo menos isso de histórico
    windshield_top: float = 0.0     # faixa vertical do para-brisa (fração da altura do carro)
    windshield_bottom: float = 0.55
    dash_band: float = 0.15         # faixa de baixo do para-brisa: suporte no painel, não conta
    person_grow: float = 0.30       # caixa do motorista ampliada para pegar a mão com o celular
    min_hits: int = 3
    min_frac: float = 0.3


def view_of(history: list[tuple[float, float, float]], p: PhoneParams) -> str:
    """'frente' | 'traseira' | 'lado' | '?' a partir de [(t, altura, base_y)] da caixa do carro."""
    if len(history) < 2 or history[-1][0] - history[0][0] < p.approach_window_s:
        return "?"
    t0, h0, _ = history[0]
    t1, h1, _ = history[-1]
    g = (h1 - h0) / max(1e-6, h0)
    if g >= p.approach_growth:
        return "frente"
    if g <= -p.approach_growth:
        return "traseira"
    return "lado"


def windshield_box(car: list[float], p: PhoneParams) -> list[float]:
    """Caixa (normalizada) do para-brisa na vista frontal: faixa de cima do carro."""
    x1, y1, x2, y2 = car
    h = y2 - y1
    return [x1, y1 + p.windshield_top * h, x2, y1 + p.windshield_bottom * h]


def driver_half(region: list[float], seat: str = DRIVER_SEAT) -> list[float]:
    """Metade do para-brisa (vista frontal) onde fica o motorista; o centro tem 10% de folga."""
    x1, y1, x2, y2 = region
    mid, pad = (x1 + x2) / 2, 0.1 * (x2 - x1)
    # Visto de frente, o lado esquerdo do carro aparece à direita na imagem
    return [mid - pad, y1, x2, y2] if seat == "left" else [x1, y1, mid + pad, y2]


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside_pt(pt, b) -> bool:
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def _grow(b, f):
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] - f * w, b[1] - f * h, b[2] + f * w, b[3] + f * h]


def phone_in_driver_hand(region: list[float], persons: list[list[float]], phones: list[list[float]],
                         p: PhoneParams, seat: str = DRIVER_SEAT) -> bool:
    """Há celular junto do motorista? Caixas no MESMO sistema de coordenadas de ``region``."""
    half = driver_half(region, seat)
    drivers = [b for b in persons if _inside_pt(_center(b), half)]
    if not drivers:
        return False
    driver = max(drivers, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    zone = _grow(driver, p.person_grow)
    dash_y = region[3] - p.dash_band * (region[3] - region[1])
    for ph in phones:
        c = _center(ph)
        if _inside_pt(c, zone) and c[1] < dash_y:
            return True
    return False


@dataclass
class PhoneTrack:
    history: list = field(default_factory=list)   # [(t, altura, base_y)]
    checks: int = 0
    hits: int = 0
    reported: bool = False
    view: str = "?"

    def observe_box(self, t: float, bbox: list[float], keep_s: float = 3.0) -> None:
        self.history.append((t, bbox[3] - bbox[1], bbox[3]))
        while self.history and self.history[0][0] < t - keep_s:
            self.history.pop(0)

    def vote(self, positive: bool, p: PhoneParams) -> bool:
        """Registra uma verificação; True quando o carro acaba de ser confirmado (uma vez só)."""
        self.checks += 1
        self.hits += int(positive)
        if not self.reported and self.hits >= p.min_hits and self.hits >= p.min_frac * self.checks:
            self.reported = True
            return True
        return False


def status_text(tr: Optional[PhoneTrack]) -> Optional[str]:
    if tr is None:
        return None
    if tr.reported:
        return "CELULAR AO VOLANTE"
    return None
