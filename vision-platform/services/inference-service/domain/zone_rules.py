"""
zone_rules.py — Infrações por regra geométrica sobre zonas (polígonos) e trilhas.

Nenhuma regra aqui usa modelo novo: todas partem das detecções COCO já rastreadas
(saída do CentroidTracker: dicts com "track_id", "label", "category" e "bbox"
normalizado [x1, y1, x2, y2]) e de zonas desenhadas pelo operador na imagem.

Regras (CTB, Lei 9.503/1997)
----------------------------
- ``illegal_parking_violation`` — estacionar em local sinalizado com proibição
  (art. 181, XVIII: placa R-6a "Proibido estacionar", média; XIX: R-6c "Proibido
  parar e estacionar", grave; VIII: no passeio/faixa, grave). Veículo com o ponto de apoio dentro de uma zona ``no_parking``
  e parado (deslocamento ≤ ``stationary_px``) por ``parking_dwell_s`` segundos.
  O CTB distingue *parada* (embarque/desembarque) de *estacionamento*; o limiar de
  tempo é a definição operacional dessa diferença e deve ser declarado no texto.
- ``sidewalk_violation`` — transitar com o veículo em calçadas, passeios, canteiros
  ou gramados (art. 193). Ponto de apoio do veículo dentro de uma zona ``sidewalk``
  por ``sidewalk_min_frames`` quadros seguidos.
- ``pedestrian_priority_violation`` — deixar de dar preferência ao pedestre que se
  encontre na faixa (art. 214, I). Veículo em movimento com o ponto de apoio dentro
  de uma zona ``crosswalk`` enquanto há pessoa com os pés na mesma faixa, por
  ``crosswalk_min_frames`` quadros seguidos.
- ``crosswalk_stop_violation`` — parar sobre a faixa de pedestres (art. 182, VI,
  leve). Veículo parado com o ponto de apoio na zona ``crosswalk`` por
  ``crosswalk_stop_s`` segundos (congestionamento também gera: validar).
- ``forbidden_crossing_violation`` — conversão/retorno em local proibido pela
  sinalização (art. 207, conversão, grave; art. 206, I, retorno, gravíssima). O
  operador desenha uma linha ``forbidden`` onde o movimento proibido acontece;
  cruzá-la (no sentido configurado, ou em qualquer sentido) é a infração.
- ``stop_sign_violation`` — avançar o sinal de parada obrigatória (art. 208,
  gravíssima). Linha ``stop`` sobre a faixa de retenção da placa PARE: cruzar no
  sentido controlado sem ter ficado parado (deslocamento ≤ ``stop_px``) por
  ``stop_min_s`` segundos nos ``stop_window_s`` segundos anteriores.
- ``bike_lane_violation`` — transitar com veículo automotor em ciclovia/ciclofaixa (art. 193,
  gravíssima; MBFT 581-92). Ponto de apoio de carro/moto/caminhão/ônibus dentro de uma zona
  ``bike_lane`` por ``lane_min_frames`` quadros seguidos.
- ``bus_lane_violation`` — transitar na faixa exclusiva do transporte coletivo (art. 184, III,
  gravíssima; MBFT 758-70). Veículo que não é ônibus com o ponto de apoio numa zona ``bus_lane``
  por ``bus_lane_min_s`` segundos (a conversão à direita atravessa a faixa rápido; o tempo mínimo
  separa travessia de circulação). O COCO alterna "bus"/"truck" no mesmo ônibus: a trilha vista como
  "bus" em ``bus_vote_frac`` dos quadros é ônibus, e "truck" espera ``bus_confirm_s`` a mais antes de
  ser acusado. Micro-ônibus/vans do transporte coletivo não são distinguidos pelo COCO: validar.
  Nas regras novas, falha de detecção de até ``track_gap_s`` não zera a contagem; sumiço maior
  (oclusão) recomeça o tempo observado.
- ``bus_stop_violation`` — estacionar no ponto de embarque/desembarque do transporte coletivo
  (art. 181, XIII, média). Veículo que não é ônibus parado numa zona ``bus_stop`` por
  ``bus_stop_dwell_s`` segundos.
- ``intersection_block_violation`` — parar na área de cruzamento de vias prejudicando a circulação
  (art. 182, VII, média). Veículo parado numa zona ``intersection`` (a área do cruzamento) por
  ``intersection_stop_s`` segundos. Fila que trava o cruzamento é exatamente o caso; parada por
  semáforo dentro da área também gera: validar.
- ``solid_line_violation`` — transpor linha contínua. Linha de regra ``solid`` desenhada sobre a
  faixa contínua; cruzá-la (no sentido configurado, ou em qualquer sentido) é a suspeita. O
  enquadramento depende da linha: amarela de fluxos opostos = ultrapassagem pela contramão
  (art. 203, V, gravíssima); branca entre faixas do mesmo sentido: conferir no MBFT.
- ``red_light_violation`` — avançar o sinal vermelho (art. 208, gravíssima). Linha de regra
  ``red_light`` sobre a faixa de retenção, com a caixa do semáforo que controla a aproximação
  (``RuleLine.light``). O estado do semáforo é lido da imagem (domain/traffic_light.py); cruzar a
  linha no sentido configurado com o vermelho confirmado há ``red_grace_s`` segundos é a suspeita
  (a tolerância cobre quem já estava sobre a linha quando o amarelo virou vermelho e a latência
  da leitura). Amarelo e estado desconhecido nunca geram evento.
- ``moto_overload_violation`` — motocicleta com mais de um passageiro, isto é,
  lotação excedente (art. 231, VII; a gravidade deve ser conferida no MBFT).
  Pessoas associadas à caixa da moto, por votação: ``overload_votes`` contagens;
  decide pela maioria.

Animais (pensado para câmera de segurança ou celular filmando a rua, perto o bastante
para o modelo ver o animal; só com câmera parada). Dependem do que acontece no vídeo, não
de uma foto, para não marcar todo cachorro comunitário que passa:
- ``animal_abandoned_violation`` — abandono (Lei 9.605/1998, art. 32, com a pena maior da
  Lei 14.064/2020 para cães e gatos; o abandono é enquadrado como maus-tratos): um veículo
  CHEGA no vídeo e para; o animal é visto dentro dele, ou surge no chão ao lado dele logo
  depois de alguém estar junto do veículo (porta aberta); o veículo VAI EMBORA (andou mais
  que ``animal_leave_frac`` da largura, ou sumiu sem outro veículo no mesmo lugar) e o animal
  continua na imagem por ``animal_abandon_s`` sem pessoa ficando com ele. Não há alerta se
  ele volta para o veículo, se alguém fica com ele ou no ponto da descida, ou se o veículo
  já estava estacionado. Falso positivo conhecido: o dono desce, entra num prédio e o
  animal fica esperando na porta enquanto o carro (táxi, aplicativo) vai embora.
- ``animal_transport_violation`` — animal solto em veículo em movimento: o animal aparece na
  janela, na caçamba ou na moto (caixa da moto somada à do piloto) e se desloca JUNTO com o
  veículo, mantendo a posição relativa, por ``animal_ride_s`` (cachorro parado atrás de um
  carro que passa não conta).
  Num carro, se a câmera vê o animal, ele não está numa caixa de transporte. Infração de
  trânsito só quando está nas partes externas (CTB art. 235: caçamba, corpo para fora) ou
  no colo/à esquerda do condutor (art. 252, II, média, MBFT 732-32; inclui moto); dentro da cabine, solto no banco,
  é risco mas não infração no CTB: o alerta é para alguém conferir.
Coleira não é visível para o modelo COCO e não entra no critério.

Ponto de apoio
--------------
Para zonas no chão usa-se o ponto médio da borda INFERIOR da caixa (onde o veículo
toca o solo), não o centróide: em câmera oblíqua o centróide de um carro na pista
cai facilmente sobre a calçada desenhada mais acima.

Limitações (declarar no TCC)
----------------------------
- Válido só com câmera FIXA: com câmera na mão as zonas não acompanham a cena; o
  chamador deve passar ``camera_stable=False`` (CameraMotionGuard) e as regras de
  zona pausam e zeram os cronômetros.
- O CentroidTracker perde a trilha após ~15 quadros sem detecção; um carro
  estacionado ocluído por mais tempo recomeça a contagem de tempo (subestima).
- Todas as saídas são *suspeitas* para validação humana, não autuações.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Iterable, Optional

from domain.line_crossing import LineCrossingDetector, VirtualLine, image_direction_labels
from domain.traffic_light import RED, LightState, light_color

ZONE_KINDS = ("no_parking", "sidewalk", "crosswalk", "bike_lane", "bus_lane", "bus_stop", "intersection")
ZONE_KIND_LABELS = {"no_parking": "proibido estacionar", "sidewalk": "calçada/canteiro",
                    "crosswalk": "faixa de pedestres", "bike_lane": "ciclofaixa/ciclovia",
                    "bus_lane": "faixa exclusiva de ônibus", "bus_stop": "ponto de ônibus",
                    "intersection": "área do cruzamento"}

# Categorias de evento geradas por este módulo (mesmos nomes no banco e no painel)
ILLEGAL_PARKING = "illegal_parking_violation"
SIDEWALK = "sidewalk_violation"
PEDESTRIAN_PRIORITY = "pedestrian_priority_violation"
CROSSWALK_STOP = "crosswalk_stop_violation"
FORBIDDEN_CROSSING = "forbidden_crossing_violation"
STOP_SIGN = "stop_sign_violation"
MOTO_OVERLOAD = "moto_overload_violation"
ANIMAL_ABANDONED = "animal_abandoned_violation"
ANIMAL_TRANSPORT = "animal_transport_violation"
BIKE_LANE = "bike_lane_violation"
BUS_LANE = "bus_lane_violation"
BUS_STOP = "bus_stop_violation"
INTERSECTION_BLOCK = "intersection_block_violation"
SOLID_LINE = "solid_line_violation"
RED_LIGHT = "red_light_violation"
ZONE_CATEGORIES = (ILLEGAL_PARKING, SIDEWALK, PEDESTRIAN_PRIORITY, CROSSWALK_STOP, FORBIDDEN_CROSSING,
                   STOP_SIGN, MOTO_OVERLOAD, ANIMAL_ABANDONED, ANIMAL_TRANSPORT,
                   BIKE_LANE, BUS_LANE, BUS_STOP, INTERSECTION_BLOCK, SOLID_LINE, RED_LIGHT)
RULE_LINE_KINDS = ("forbidden", "stop", "solid", "red_light")
RULE_LINE_KIND_LABELS = {"forbidden": "conversão/retorno proibido", "stop": "PARE (parada obrigatória)",
                         "solid": "linha contínua", "red_light": "semáforo (avanço do vermelho)"}
# Espaço de trabalho das linhas: coordenadas normalizadas × 1000 (mesmo critério de sentido
# do painel, que usa coordenadas normalizadas). A histerese de 6 unidades = 0,6% do quadro.
_LINE_SPACE = 1000.0

# Rótulos COCO tratados como veículo automotor (bicicleta fica de fora: a calçada
# para bicicleta tem regra própria, art. 255, e é comum no campus)
MOTOR_VEHICLE_LABELS = ("car", "motorcycle", "bus", "truck")
PERSON_LABEL = "person"
ANIMAL_LABELS = ("dog", "cat")


def _teleported(hist) -> bool:
    """O último passo do ponto de apoio é um salto (troca de id de trilha antiga)? Passo grande e
    muito maior que o ritmo recente: carro de verdade acelera aos poucos."""
    if len(hist) < 3:
        return False
    pts = list(hist)[-6:]
    dts = [max(1e-3, b[0] - a[0]) for a, b in zip(pts, pts[1:])]
    if dts[-1] > 1.5 * sorted(dts[:-1])[len(dts[:-1]) // 2]:
        return False                      # veio depois de um vão de detecção: o passo junta vários quadros
    speeds = [((b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5 / dt for (a, b), dt in zip(zip(pts, pts[1:]), dts)]
    last, before = speeds[-1], speeds[:-1]
    return last > 0.3 and last > 4 * max(before)      # fração do quadro por segundo


def _line_side(ln: "RuleLine", x: float, y: float) -> float:
    """Distância com sinal (fração do quadro) do ponto à reta da linha de regra."""
    (x1, y1), (x2, y2) = ln.points
    dx, dy = x2 - x1, y2 - y1
    return ((x - x1) * dy - (y - y1) * dx) / max(1e-9, (dx * dx + dy * dy) ** 0.5)


def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Ray casting (pontos na borda podem cair para qualquer lado)."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_cross:
                inside = not inside
        j = i
    return inside


@dataclass(frozen=True)
class Zone:
    """Polígono em coordenadas NORMALIZADAS [0-1] da imagem."""
    name: str
    kind: str
    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if self.kind not in ZONE_KINDS:
            raise ValueError(f"Tipo de zona inválido: {self.kind!r}. Use um de {ZONE_KINDS}.")
        if len(self.points) < 3:
            raise ValueError(f"Zona {self.name!r} precisa de ao menos 3 pontos.")
        for x, y in self.points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"Zona {self.name!r}: pontos devem estar normalizados em [0, 1].")

    @classmethod
    def from_dict(cls, d: dict) -> "Zone":
        pts = tuple((float(p[0]), float(p[1])) for p in d.get("points", []))
        return cls(name=str(d.get("name") or d.get("kind")), kind=str(d.get("kind")), points=pts)

    def as_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "points": [list(p) for p in self.points]}

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, list(self.points))


@dataclass(frozen=True)
class RuleLine:
    """Linha de regra (independente da linha de contagem), pontos normalizados [0-1].

    ``direction``: sentido NA IMAGEM em que a regra vale ("descendo", "subindo",
    "para a direita", "para a esquerda"), ou None = qualquer sentido.
    """
    name: str
    kind: str
    points: tuple[tuple[float, float], tuple[float, float]]
    direction: Optional[str] = None
    light: Optional[tuple[float, float, float, float]] = None   # caixa do semáforo (só red_light)

    def __post_init__(self):
        if self.kind not in RULE_LINE_KINDS:
            raise ValueError(f"Tipo de linha inválido: {self.kind!r}. Use um de {RULE_LINE_KINDS}.")
        if len(self.points) != 2:
            raise ValueError(f"Linha {self.name!r} precisa de exatamente 2 pontos.")
        for x, y in self.points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"Linha {self.name!r}: pontos devem estar normalizados em [0, 1].")
        (x1, y1), (x2, y2) = self.points
        if abs(x2 - x1) + abs(y2 - y1) < 0.005:
            raise ValueError(f"Linha {self.name!r} degenerada.")
        if self.kind == "red_light":
            if self.light is None or len(self.light) != 4:
                raise ValueError(f"Linha {self.name!r}: marque a caixa do semáforo (4 números).")
            x1, y1, x2, y2 = self.light
            if not all(0.0 <= v <= 1.0 for v in self.light) or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Linha {self.name!r}: caixa do semáforo inválida.")
            if (x2 - x1) * (y2 - y1) > 0.05:
                raise ValueError(f"Linha {self.name!r}: caixa do semáforo grande demais; marque só o semáforo.")
            if x2 - x1 < 0.004 or y2 - y1 < 0.004:
                raise ValueError(f"Linha {self.name!r}: caixa do semáforo pequena demais; marque as luzes inteiras.")
            if self.direction is None:
                raise ValueError(f"Linha {self.name!r}: escolha o sentido de quem chega ao semáforo "
                                 "(em qualquer sentido, quem sai do cruzamento pela rua seria acusado).")
        elif self.light is not None:
            raise ValueError(f"Linha {self.name!r}: só a linha de semáforo tem caixa de semáforo.")
        if self.direction is not None and self.direction not in self.direction_labels():
            raise ValueError(f"Linha {self.name!r}: sentido {self.direction!r} não se aplica; "
                             f"use {list(self.direction_labels())} ou vazio.")

    def direction_labels(self) -> tuple[str, str]:
        (x1, y1), (x2, y2) = self.points
        return image_direction_labels((x1 * _LINE_SPACE, y1 * _LINE_SPACE), (x2 * _LINE_SPACE, y2 * _LINE_SPACE))

    def virtual_line(self) -> VirtualLine:
        (x1, y1), (x2, y2) = self.points
        p1, p2 = (x1 * _LINE_SPACE, y1 * _LINE_SPACE), (x2 * _LINE_SPACE, y2 * _LINE_SPACE)
        return VirtualLine(self.name, p1, p2, self.direction_labels())

    @classmethod
    def from_dict(cls, d: dict) -> "RuleLine":
        pts = tuple((float(p[0]), float(p[1])) for p in d.get("points", []))
        light = d.get("light")
        light = tuple(float(v) for v in light) if light else None
        return cls(name=str(d.get("name") or d.get("kind")), kind=str(d.get("kind")), points=pts,
                   direction=(d.get("direction") or None), light=light)

    def as_dict(self) -> dict:
        out = {"name": self.name, "kind": self.kind, "points": [list(p) for p in self.points],
               "direction": self.direction}
        if self.light is not None:
            out["light"] = list(self.light)
        return out


@dataclass
class ZoneRuleParams:
    parking_dwell_s: float = 60.0       # parado na zona por mais que isso = estacionado
    stationary_px: float = 0.02         # deslocamento máx. (fração da largura) para "parado"
    sidewalk_min_frames: int = 5
    crosswalk_min_frames: int = 3
    crosswalk_stop_s: float = 5.0       # parado sobre a faixa por mais que isso
    lane_min_frames: int = 5            # ciclofaixa: quadros seguidos dentro
    bus_lane_min_s: float = 3.0         # faixa de ônibus: tempo dentro (travessia para converter é rápida)
    bus_stop_dwell_s: float = 20.0      # ponto de ônibus: parado por mais que isso = estacionado
    intersection_stop_s: float = 5.0    # área do cruzamento: parado por mais que isso
    bus_vote_frac: float = 0.2          # trilha vista como "bus" em ao menos isso dos quadros = ônibus
    bus_confirm_s: float = 3.0          # "truck" (ou já visto como "bus"): espera mais isso antes de acusar
    red_grace_s: float = 1.0           # semáforo: vermelho confirmado há pelo menos isso ao cruzar
    light_confirm: int = 3              # semáforo: leituras iguais seguidas para trocar o estado
    line_confirm_dist: float = 0.025    # linhas: cruzamento só vale ao chegar a isso (fração) além da linha
    line_confirm_s: float = 3.0         # ... dentro desse tempo; voltar para o lado de origem cancela
    line_min_track_s: float = 0.6       # ... e só para trilha vista há isso (com 4+ pontos) antes da linha:
                                        # troca de id na fila "teletransporta" a caixa por cima da linha
    light_gap_s: float = 3.0            # semáforo: salto no tempo maior que isso zera a leitura
    track_gap_s: float = 1.0            # falha de detecção até isso não zera tempo/quadros das regras novas
    moving_min_px: float = 0.004        # deslocamento mín. por quadro (fração) para "em movimento"
    overload_votes: int = 5             # contagens de ocupantes antes de decidir
    overload_min_occupants: int = 3     # > 1 passageiro = 3 ou mais pessoas na moto
    overload_min_box_h: float = 0.06    # altura mín. da caixa da moto (fração) para contar
    stop_min_s: float = 1.0             # PARE: tempo parado exigido antes da linha
    stop_px: float = 0.01               # PARE: deslocamento máx. (fração) para considerar parado
    stop_window_s: float = 6.0          # PARE: janela de histórico antes do cruzamento
    animal_near_factor: float = 4.0     # "pessoa por perto": distância < fator × altura do animal
    animal_near_min: float = 0.12       # ... e nunca menos que isso (fração da largura)
    animal_stop_min_s: float = 1.0      # veículo "parado": sem andar por pelo menos isso
    animal_arrival_s: float = 120.0     # só vale veículo que CHEGOU no vídeo e parou há no máx. isso
    animal_door_s: float = 10.0         # animal que surge ao lado: alguém perto do veículo há no máx. isso
    animal_abandon_s: float = 20.0      # animal sozinho na imagem depois que o veículo foi embora
    animal_person_s: float = 2.0        # pessoa perto do animal por isso = alguém ficou com ele
    animal_leave_frac: float = 1.0      # veículo "foi embora": andou mais que isso × sua largura
    animal_leave_gone_s: float = 4.0    # ... ou sumiu por isso sem outro veículo no mesmo lugar
    animal_origin_s: float = 180.0      # o veículo precisa ir embora em até isso depois da descida
    animal_ride_s: float = 1.0          # animal andando junto com o veículo por pelo menos isso
    animal_ride_frac: float = 0.5       # ... e o veículo andou mais que isso × sua largura
    animal_grace_s: float = 3.0         # some por até isso (detecção falhou) sem zerar o tempo
    track_forget_s: float = 30.0        # trilha sumida há mais que isso: o estado dela é descartado

    # Os parâmetros chegam do painel (POST /api/live/zones) e ficam salvos em zonas.json: tipo e
    # faixa conferidos aqui, para um valor ruim não travar o laço ao vivo nem desligar uma regra
    _MAX = 86400.0
    _FRACTIONS = ("bus_vote_frac", "line_confirm_dist")
    _SHORT = ("line_confirm_s", "line_min_track_s")          # até 30 s (histórico e pendências em memória)
    _MIN_ONE = ("light_confirm", "sidewalk_min_frames", "crosswalk_min_frames", "lane_min_frames", "overload_votes",
                "overload_min_occupants")

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"Parâmetro {f.name!r} deve ser um número finito.")
            if f.type in ("int", int):
                if v != int(v):
                    raise ValueError(f"Parâmetro {f.name!r} deve ser inteiro.")
                v = int(v)
            hi = 1.0 if f.name in self._FRACTIONS else 30.0 if f.name in self._SHORT else self._MAX
            lo = 1 if f.name in self._MIN_ONE else 0
            if not (lo <= v <= hi):
                raise ValueError(f"Parâmetro {f.name!r} fora da faixa [{lo}, {hi:g}].")
            setattr(self, f.name, v)


@dataclass
class ZoneEvent:
    category: str
    track_id: int
    label: str
    zone: Optional[str]
    frame_idx: int
    timestamp_s: float
    detail: dict = field(default_factory=dict)
    bbox: Optional[list] = None      # última caixa vista (o veículo pode já ter sumido ao confirmar)
    seen_frame: object = field(default=None, repr=False, compare=False)  # quadro dessa caixa (se já sumiu)
    confidence: Optional[float] = None

    def as_dict(self) -> dict:
        return {"categoria": self.category, "track_id": self.track_id, "classe": self.label,
                "zona": self.zone, "frame": self.frame_idx, "tempo_s": round(self.timestamp_s, 2),
                **self.detail}


def _grow(bbox, frac: float) -> list[float]:
    """Caixa ampliada em ``frac`` da largura/altura de cada lado."""
    x1, y1, x2, y2 = bbox
    dw, dh = (x2 - x1) * frac, (y2 - y1) * frac
    return [x1 - dw, y1 - dh, x2 + dw, y2 + dh]


def _inside(inner, outer) -> float:
    """Fração da área de ``inner`` que fica dentro de ``outer``."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return ix * iy / max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _center(b) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _dist(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _animal_in(ab, vb) -> bool:
    """Animal DENTRO do veículo: a caixa cai na caixa do veículo e na faixa das janelas/assentos.

    Cachorro deitado ao lado, embaixo ou na frente de um carro estacionado também cai na caixa
    do carro na imagem 2D, mas fica na altura das rodas: centro baixo ou base colada no chão.
    """
    if _inside(ab, _grow(vb, 0.1)) < 0.5:
        return False
    h = vb[3] - vb[1]
    cy = (ab[1] + ab[3]) / 2
    return cy < vb[1] + 0.65 * h and ab[3] < vb[3] - 0.08 * h


def _foot(bbox) -> tuple[float, float]:
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def _occupants(moto_bbox, persons: list[list[float]]) -> int:
    """Pessoas sobre a moto: pés dentro da faixa horizontal da moto e caixa sobreposta.

    Ocupantes ficam acima do assento; aceitamos pés entre o topo da moto e um pouco
    abaixo da roda (a caixa da pessoa costuma descer até a pedaleira).
    """
    mx1, my1, mx2, my2 = moto_bbox
    mw, mh = mx2 - mx1, my2 - my1
    n = 0
    for p in persons:
        px1, py1, px2, py2 = p
        fx = (px1 + px2) / 2.0
        if not (mx1 - 0.1 * mw <= fx <= mx2 + 0.1 * mw):
            continue
        if not (my1 <= py2 <= my2 + 0.25 * mh):
            continue
        ix = max(0.0, min(mx2, px2) - max(mx1, px1))
        iy = max(0.0, min(my2, py2) - max(my1, py1))
        p_area = max(1e-9, (px2 - px1) * (py2 - py1))
        if ix * iy / p_area >= 0.2:
            n += 1
    return n


class ZoneRuleEngine:
    """Avalia as regras de zona e de lotação da moto quadro a quadro.

    ``update`` devolve só os eventos NOVOS; cada (categoria, track_id) gera no máximo um.
    """

    def __init__(self, zones: Iterable[Zone] = (), params: Optional[ZoneRuleParams] = None,
                 lines: Iterable[RuleLine] = ()):
        self.zones = list(zones)
        self.lines = list(lines)
        self.params = params or ZoneRuleParams()
        # Um detector por linha de regra (ponto de apoio do veículo, não o centróide)
        self._lights = {ln.name: LightState(self.params.light_confirm) for ln in self.lines if ln.kind == "red_light"}
        self._last_t: Optional[float] = None
        self._pending: dict[tuple[str, int], tuple] = {}     # (linha, tid) -> cruzamento a confirmar
        self._last_bbox: dict[int, list] = {}                  # tid -> última caixa vista
        self._last_conf: dict[int, float] = {}                 # tid -> confiança da última detecção
        self._seen_frame: dict[int, object] = {}               # tid com cruzamento pendente -> último quadro visto
        self._line_det = LineCrossingDetector([ln.virtual_line() for ln in self.lines],
                                              classes=MOTOR_VEHICLE_LABELS) if self.lines else None
        self._history: dict[int, deque] = {}           # tid -> deque[(t, x, y)] do ponto de apoio
        self.events: list[ZoneEvent] = []
        self._fired: set[tuple[str, int]] = set()
        self._park_anchor: dict[int, tuple[float, float, float, str]] = {}   # tid -> (x, y, t0, zona)
        self._cw_anchor: dict[int, tuple[float, float, float, str]] = {}
        self._stop_anchor: dict[int, tuple[float, float, float, str]] = {}    # ponto de ônibus
        self._box_anchor: dict[int, tuple[float, float, float, str]] = {}     # área do cruzamento
        self._bike_run: dict[int, int] = {}
        self._bus_since: dict[int, float] = {}
        self._bus_votes: dict[int, list[int]] = {}       # tid -> [quadros como "bus", quadros no total]
        self._track_seen: dict[int, float] = {}          # veículo tid -> último instante visto
        self._sidewalk_run: dict[int, int] = {}
        self._crosswalk_run: dict[int, int] = {}
        self._last_foot: dict[int, tuple[float, float]] = {}
        self._votes: dict[int, deque] = {}
        self._origin: dict[int, dict] = {}             # animal tid -> veículo de onde desceu
        self._ride: dict[int, tuple] = {}              # animal tid -> (veículo, t0, ponto inicial)
        self._veh_last: dict[int, tuple] = {}          # veículo tid -> (t, ponto, largura, label, caixa)
        self._veh_moved: set[int] = set()              # veículos vistos andando (chegaram no vídeo)
        self._door: dict[int, float] = {}              # veículo parado -> último instante com pessoa ao lado
        self._veh_anchor: dict[int, tuple[float, float]] = {}       # veículo tid -> ponto quando parou
        self._seen_at: dict[int, float] = {}           # tid -> último instante visto (animais e veículos)

    # ── utilidades ───────────────────────────────────────────────────────────
    def _zones(self, kind: str) -> list[Zone]:
        return [z for z in self.zones if z.kind == kind]

    def _zone_at(self, kind: str, x: float, y: float) -> Optional[Zone]:
        return next((z for z in self._zones(kind) if z.contains(x, y)), None)

    def _emit(self, out: list, category: str, tid: int, label: str, zone: Optional[str],
              frame_idx: int, t: float, bbox=None, seen_frame=None, confidence=None, **detail) -> None:
        key = (category, tid)
        if key in self._fired:
            return
        self._fired.add(key)
        ev = ZoneEvent(category, tid, label, zone, frame_idx, t, detail, bbox=bbox, seen_frame=seen_frame,
                       confidence=confidence)
        self.events.append(ev)
        out.append(ev)

    def reset_timers(self) -> None:
        """Câmera moveu: as zonas deixam de corresponder à cena; zera cronômetros e sequências."""
        self._park_anchor.clear()
        self._cw_anchor.clear()
        self._stop_anchor.clear()
        self._box_anchor.clear()
        self._bike_run.clear()
        self._bus_since.clear()
        self._sidewalk_run.clear()
        self._crosswalk_run.clear()
        self._last_foot.clear()
        self._history.clear()
        self._origin.clear()
        self._ride.clear()
        self._veh_last.clear()
        self._veh_moved.clear()
        self._door.clear()
        self._veh_anchor.clear()
        self._seen_at.clear()
        if self._line_det is not None:
            self._line_det.reset_positions()
        self._pending.clear()
        self._seen_frame.clear()
        self._lights = {ln.name: LightState(self.params.light_confirm) for ln in self.lines if ln.kind == "red_light"}

    def light_states(self) -> dict[str, str]:
        """Estado confirmado de cada semáforo (nome da linha -> red/yellow/green/unknown)."""
        return {k: v.state for k, v in self._lights.items()}

    def counts(self) -> dict:
        out = {c: 0 for c in ZONE_CATEGORIES}
        for ev in self.events:
            out[ev.category] += 1
        return out

    def flagged(self) -> dict[int, str]:
        """track_id -> categoria (última) dos objetos já sinalizados, para destaque visual."""
        return {ev.track_id: ev.category for ev in self.events}

    def _stationary_for(self, anchors: dict, tid: int, zone: Optional[Zone], fx: float, fy: float,
                        t: float) -> Optional[float]:
        """Segundos parado dentro de ``zone`` (None se fora dela ou se acabou de se mover)."""
        if zone is None:
            anchors.pop(tid, None)
            return None
        anc = anchors.get(tid)
        moved = anc is not None and ((fx - anc[0]) ** 2 + (fy - anc[1]) ** 2) ** 0.5 > self.params.stationary_px
        if anc is None or moved or anc[3] != zone.name:
            anchors[tid] = (fx, fy, t, zone.name)
            return 0.0
        return t - anc[2]

    def _animals(self, detections: list[dict], vehicles: list[dict], persons: list[list[float]],
                 frame_idx: int, t: float, new: list) -> None:
        """Animal abandonado ao sair de um veículo e animal solto em veículo em movimento."""
        p = self.params
        animals = [d for d in detections
                   if d.get("track_id") is not None and d.get("label") in ANIMAL_LABELS and d.get("bbox")]

        # Veículos: parado = sem andar por animal_stop_min_s; "chegou" = foi visto andando antes
        stopped, arrived = set(), set()
        boxes = {}
        for v in vehicles:
            vt, foot, bb = v["track_id"], _foot(v["bbox"]), list(v["bbox"])
            if v["label"] == "motorcycle":           # piloto e garupa fazem parte do "veículo"
                for pb in persons:
                    if _inside(pb, _grow(bb, 0.2)) >= 0.3:
                        bb = [min(bb[0], pb[0]), min(bb[1], pb[1]), max(bb[2], pb[2]), max(bb[3], pb[3])]
            boxes[vt] = bb
            anc = self._veh_anchor.get(vt)
            if anc is None or _dist(foot, anc) > p.stationary_px:
                if anc is not None:
                    self._veh_moved.add(vt)
                self._veh_anchor[vt] = (foot[0], foot[1], t)
            elif t - anc[2] >= p.animal_stop_min_s:
                stopped.add(vt)
                if vt in self._veh_moved and t - anc[2] <= p.animal_arrival_s:
                    arrived.add(vt)
                if any(_inside(pb, _grow(v["bbox"], 0.25)) >= 0.3 for pb in persons):
                    self._door[vt] = t
            self._veh_last[vt] = (t, foot, v["bbox"][2] - v["bbox"][0], v["label"], list(v["bbox"]))
        new_animals = {a["track_id"] for a in animals if a["track_id"] not in self._seen_at}

        def person_near(ab):
            c = _center(ab)
            near = max(p.animal_near_min, p.animal_near_factor * (ab[3] - ab[1]))
            return any(_dist(c, _center(pb)) < near for pb in persons)

        def origin(tid, v):
            self._origin[tid] = {"veh": v["track_id"], "t": t, "label": v["label"], "pos": _foot(v["bbox"]),
                                 "bbox": list(v["bbox"]), "left": None, "near": None}

        for a in animals:
            tid, ab = a["track_id"], a["bbox"]
            hosts = [v for v in vehicles if _animal_in(ab, boxes[v["track_id"]])]
            host = max(hosts, key=lambda v: _inside(ab, boxes[v["track_id"]]), default=None)

            # ── transporte: o animal anda JUNTO com o veículo (mesma posição relativa) ──
            if host is not None and host["track_id"] not in stopped:
                hb = boxes[host["track_id"]]
                vf, ac = _foot(host["bbox"]), _center(ab)
                off = (ac[0] - _center(hb)[0], ac[1] - _center(hb)[1])
                r = self._ride.get(tid)
                if r is None or r[0] != host["track_id"]:
                    self._ride[tid] = (host["track_id"], t, vf, ac, off)
                else:
                    w = host["bbox"][2] - host["bbox"][0]
                    vdisp, adisp = _dist(vf, r[2]), _dist(ac, r[3])
                    if (t - r[1] >= p.animal_ride_s and vdisp > p.animal_ride_frac * w
                            and adisp >= 0.5 * vdisp and _dist(off, r[4]) < 0.25 * w):
                        self._emit(new, ANIMAL_TRANSPORT, tid, a["label"], None, frame_idx, t,
                                   veiculo=host["label"])
            else:
                self._ride.pop(tid, None)

            # ── abandono: desceu de um veículo que acabou de chegar e parar ──
            if host is not None:
                if host["track_id"] in arrived:
                    origin(tid, host)                       # visto dentro dele
                elif host["track_id"] not in stopped:
                    self._origin.pop(tid, None)             # está indo embora junto com o veículo
                continue
            o = self._origin.get(tid)
            if o is None and tid in new_animals:
                # surgiu no chão, ao lado de um veículo recém-chegado, logo depois de alguém estar
                # junto dele (porta aberta do outro lado, vidro escuro)
                for v in vehicles:
                    vb, vt = v["bbox"], v["track_id"]
                    h = vb[3] - vb[1]
                    if (vt in arrived and t - self._door.get(vt, -1e9) <= p.animal_door_s
                            and _inside(ab, _grow(vb, 0.3)) >= 0.5
                            and vb[1] + 0.4 * h <= ab[3] <= vb[3] + 0.3 * h):
                        origin(tid, v)
                        o = self._origin[tid]
                        break
            if o is None:
                continue
            if o["left"] is None:                          # (quem desce junto e volta não conta)
                last = self._veh_last.get(o["veh"])
                if last is not None and last[0] == t:
                    o["bbox"] = last[4]
                moved = last is not None and _dist(last[1], o["pos"]) > p.animal_leave_frac * last[2]
                gone = last is None or t - last[0] > p.animal_leave_gone_s
                if gone and not moved:
                    # outro id no mesmo lugar = o rastreador trocou o id do veículo parado
                    same = next((v for v in vehicles if _iou(v["bbox"], o["bbox"]) > 0.3), None)
                    if same is not None:
                        o["veh"], gone = same["track_id"], False
                if moved or gone:
                    o["left"] = t
                    # alguém ficou no ponto da descida, fora do veículo que saiu: não é abandono
                    cur = last[4] if last is not None and last[0] == t else None
                    if any(_inside(pb, _grow(o["bbox"], 0.5)) >= 0.5 and (cur is None or _inside(pb, cur) < 0.5)
                           for pb in persons):
                        self._origin.pop(tid, None)
                elif t - o["t"] > p.animal_origin_s:
                    self._origin.pop(tid, None)            # o veículo ficou: não é descida para abandonar
                continue
            if person_near(ab):
                o["near"] = o["near"] if o["near"] is not None else t
                if t - o["near"] >= p.animal_person_s:
                    self._origin.pop(tid, None)            # alguém ficou com o animal
                continue
            o["near"] = None
            if t - o["left"] >= p.animal_abandon_s:
                self._emit(new, ANIMAL_ABANDONED, tid, a["label"], None, frame_idx, t,
                           veiculo=o["label"], segundos=round(t - o["left"]))

        # Detecção falha num quadro ou outro: só esquece quem sumiu há mais que a tolerância
        for d in animals + vehicles:
            self._seen_at[d["track_id"]] = t
        gone = {k for k, ts in self._seen_at.items() if t - ts > p.animal_grace_s}
        for k in gone:
            del self._seen_at[k]
            for store in (self._origin, self._ride, self._veh_anchor, self._door):
                store.pop(k, None)
        for k in [k for k, v in self._veh_last.items() if t - v[0] > p.animal_origin_s]:
            del self._veh_last[k]
            self._veh_moved.discard(k)

    def _drop_crossing(self, name: str, tid: int) -> None:
        """Cruzamento descartado: o detector volta a aceitar a trilha nesta linha (só avisa uma vez
        por trilha; sem isso, o tremor na fila "gastaria" o cruzamento de verdade logo depois)."""
        self._pending.pop((name, tid), None)
        if self._line_det is not None:
            self._line_det.forget(name, tid)

    def _confirm_crossings(self, vehicles: list[dict], frame_idx: int, t: float, new: list, frame=None) -> None:
        """Confirma cruzamentos pendentes de quem se afastou ``line_confirm_dist`` do outro lado e
        descarta quem voltou para o lado de origem. Trilha que some (oclusão, troca de id) ou não se
        afasta a tempo: decide pela última posição vista, do outro lado já basta."""
        if not self._pending:
            self._seen_frame.clear()
            return
        p = self.params
        by_name = {ln.name: ln for ln in self.lines}
        feet = {d["track_id"]: _foot(d["bbox"]) for d in vehicles}
        pend = {tid for _, tid in self._pending}
        for tid in [k for k in self._seen_frame if k not in pend]:
            del self._seen_frame[tid]             # só guarda quadro de quem tem cruzamento pendente
        for _, tid in self._pending:
            if tid in feet and frame is not None:
                self._seen_frame[tid] = frame     # evidência: se sumir antes de confirmar, usa este quadro
        for key, (t0, label, direction, side, red_s) in list(self._pending.items()):
            name, tid = key
            ln = by_name.get(name)
            if ln is None:
                self._pending.pop(key, None)
                continue
            if tid in feet:
                dist = _line_side(ln, *feet[tid]) * side
                if dist < 0 or (dist < p.line_confirm_dist and abs(t - t0) > p.line_confirm_s):
                    self._drop_crossing(name, tid)        # voltou, ou parou colado na linha: não conta
                    continue
                if dist < p.line_confirm_dist:
                    continue
            else:
                # sumiu (oclusão, troca de id): decide pela última posição vista, se ela já estava
                # bem do outro lado e o veículo vinha andando para lá; senão descarta
                hist = self._history.get(tid)
                last_t = hist[-1][0] if hist else t0
                if abs(t - t0) <= p.line_confirm_s and t - last_t <= p.track_gap_s:
                    continue
                ok = False
                if hist and len(hist) >= 2:
                    d1 = _line_side(ln, hist[-1][1], hist[-1][2]) * side
                    d0 = _line_side(ln, hist[-2][1], hist[-2][2]) * side
                    ok = d1 >= p.line_confirm_dist / 2 and d1 - d0 >= p.moving_min_px
                if not ok:
                    self._drop_crossing(name, tid)
                    continue
            del self._pending[key]
            bbox = self._last_bbox.get(tid)
            ev_kw = {"bbox": bbox, "confidence": self._last_conf.get(tid),
                     "seen_frame": None if tid in feet else self._seen_frame.get(tid)}
            if ln.kind == "forbidden":
                self._emit(new, FORBIDDEN_CROSSING, tid, label, name, frame_idx, t, **ev_kw, sentido=direction)
            elif ln.kind == "solid":
                self._emit(new, SOLID_LINE, tid, label, name, frame_idx, t, **ev_kw, sentido=direction)
            elif ln.kind == "red_light":
                # o vermelho vale o do instante do cruzamento, não o da confirmação
                self._emit(new, RED_LIGHT, tid, label, name, frame_idx, t, **ev_kw, sentido=direction,
                           vermelho_ha_s=round(red_s, 1))

    def _stopped_before(self, tid: int, t_cross: float) -> bool:
        """Houve um trecho de ≥ stop_min_s parado (deslocamento ≤ stop_px) antes do cruzamento?"""
        p = self.params
        pts = [h for h in self._history.get(tid, ()) if h[0] >= t_cross - p.stop_window_s]
        for i, (ti, xi, yi) in enumerate(pts):
            for tj, xj, yj in pts[i + 1:]:
                if ((xj - xi) ** 2 + (yj - yi) ** 2) ** 0.5 > p.stop_px:
                    break
                if tj - ti >= p.stop_min_s:
                    return True
        return False

    # ── laço principal ───────────────────────────────────────────────────────
    def update(self, detections: list[dict], frame_idx: int, timestamp_s: float,
               camera_stable: bool = True, frame=None, light_colors: Optional[dict] = None) -> list[ZoneEvent]:
        """``frame`` (BGR) é usado só para ler os semáforos das linhas ``red_light``; em teste,
        ``light_colors`` ({nome da linha: "red"/"yellow"/"green"/"unknown"}) substitui a leitura."""
        p = self.params
        new: list[ZoneEvent] = []
        vehicles = [d for d in detections
                    if d.get("track_id") is not None and d.get("label") in MOTOR_VEHICLE_LABELS and d.get("bbox")]
        persons = [d["bbox"] for d in detections if d.get("label") == PERSON_LABEL and d.get("bbox")]

        # Lotação da moto não depende de zona nem de câmera parada
        for d in vehicles:
            if d["label"] != "motorcycle":
                continue
            tid = d["track_id"]
            if (MOTO_OVERLOAD, tid) in self._fired:
                continue
            bb = d["bbox"]
            if bb[3] - bb[1] < p.overload_min_box_h:
                continue
            votes = self._votes.setdefault(tid, deque(maxlen=p.overload_votes))
            votes.append(_occupants(bb, persons))
            if len(votes) == p.overload_votes:
                over = sum(1 for v in votes if v >= p.overload_min_occupants)
                if over * 2 > len(votes):
                    self._emit(new, MOTO_OVERLOAD, tid, "motorcycle", None, frame_idx, timestamp_s,
                               ocupantes_max=max(votes), votos=f"{over}/{len(votes)}")

        if not camera_stable:
            self.reset_timers()
            return new

        # Transmissão travou/reconectou (salto no tempo): a leitura dos semáforos recomeça
        if self._lights and self._last_t is not None and timestamp_s - self._last_t > p.light_gap_s:
            self._lights = {k: LightState(p.light_confirm) for k in self._lights}
        self._last_t = timestamp_s
        for ln in self.lines:                      # semáforos: leitura antes dos cruzamentos deste quadro
            if ln.kind != "red_light":
                continue
            if light_colors is not None and ln.name in light_colors:
                color = light_colors[ln.name]
            elif frame is not None:
                color = light_color(frame, ln.light)
            else:
                continue
            self._lights[ln.name].update(color, timestamp_s)

        self._animals(detections, vehicles, persons, frame_idx, timestamp_s, new)

        if not self.zones and not self.lines:
            return new

        # Linhas de regra: histórico do ponto de apoio e cruzamentos
        if self._line_det is not None:
            keep_s = max(self.params.stop_window_s, self.params.line_min_track_s, self.params.line_confirm_s) + 1.0
            for d in vehicles:
                fx, fy = _foot(d["bbox"])
                self._last_bbox[d["track_id"]] = list(d["bbox"])
                if d.get("confidence") is not None:
                    self._last_conf[d["track_id"]] = d["confidence"]
                hist = self._history.setdefault(d["track_id"], deque())
                hist.append((timestamp_s, fx, fy))
                while hist and hist[0][0] < timestamp_s - keep_s:
                    hist.popleft()
            pseudo = [{**d, "bbox": [_foot(d["bbox"])[0], _foot(d["bbox"])[1]] * 2} for d in vehicles]
            by_name = {ln.name: ln for ln in self.lines}
            for ev in self._line_det.update(pseudo, int(_LINE_SPACE), int(_LINE_SPACE), frame_idx, timestamp_s):
                ln = by_name[ev.line]
                if ln.direction is not None and ev.direction != ln.direction:
                    self._line_det.forget(ln.name, ev.track_id)    # sentido livre: não gasta o cruzamento
                    continue
                # Em Tubarão, 2 falsos "proibido seguir em frente" em 4 min: na fila parada sobre a
                # linha, o rastreador trocou o id e a caixa "saltou" para o outro lado (trilhas com
                # 0,5 s de vida). Por isso só conta trilha antiga, e o cruzamento fica pendente até o
                # veículo se afastar line_confirm_dist do outro lado (tremor volta e cancela).
                if ln.kind != "stop":
                    red_s = self._lights[ln.name].red_for(timestamp_s) if ln.kind == "red_light" else 0.0
                    if ln.kind == "red_light" and red_s < p.red_grace_s:
                        continue                          # não estava vermelho: cruzamento normal
                    hist = self._history.get(ev.track_id, ())
                    if (len(hist) < 4 or hist[0][0] > timestamp_s - p.line_min_track_s
                            or _teleported(hist)):
                        self._drop_crossing(ln.name, ev.track_id)   # troca de id: não conta, mas libera
                        continue
                    bbox = next((d["bbox"] for d in vehicles if d["track_id"] == ev.track_id), None)
                    if bbox is None:
                        continue
                    fx, fy = _foot(bbox)
                    side = 1 if _line_side(ln, fx, fy) >= 0 else -1
                    self._pending[(ln.name, ev.track_id)] = (timestamp_s, ev.label, ev.direction, side, red_s)
                    continue
                if not self._stopped_before(ev.track_id, timestamp_s):      # PARE
                    self._emit(new, STOP_SIGN, ev.track_id, ev.label, ln.name, frame_idx, timestamp_s,
                               sentido=ev.direction)

        self._confirm_crossings(vehicles, frame_idx, timestamp_s, new, frame)

        seen = set()
        for d in vehicles:
            tid, label = d["track_id"], d["label"]
            seen.add(tid)
            fx, fy = _foot(d["bbox"])
            prev = self._last_foot.get(tid)
            step = ((fx - prev[0]) ** 2 + (fy - prev[1]) ** 2) ** 0.5 if prev else 0.0
            self._last_foot[tid] = (fx, fy)

            # Estacionamento em local proibido
            z = self._zone_at("no_parking", fx, fy)
            still = self._stationary_for(self._park_anchor, tid, z, fx, fy, timestamp_s)
            if still is not None and still >= p.parking_dwell_s:
                self._emit(new, ILLEGAL_PARKING, tid, label, z.name, frame_idx, timestamp_s,
                           parado_s=round(still, 1))

            # Parado sobre a faixa de pedestres
            zc = self._zone_at("crosswalk", fx, fy)
            still = self._stationary_for(self._cw_anchor, tid, zc, fx, fy, timestamp_s)
            if still is not None and still >= p.crosswalk_stop_s:
                self._emit(new, CROSSWALK_STOP, tid, label, zc.name, frame_idx, timestamp_s,
                           parado_s=round(still, 1))

            # Sumiu por mais que track_gap_s (ocluído no cruzamento, p. ex.): o tempo observado recomeça;
            # falha de um ou dois quadros não zera nada
            if timestamp_s - self._track_seen.get(tid, timestamp_s) > p.track_gap_s:
                for st in (self._bike_run, self._bus_since, self._stop_anchor, self._box_anchor):
                    st.pop(tid, None)

            # Veículo automotor na ciclofaixa / ciclovia
            z = self._zone_at("bike_lane", fx, fy)
            run = self._bike_run.get(tid, 0) + 1 if z is not None else 0
            self._bike_run[tid] = run
            if z is not None and run >= p.lane_min_frames:
                self._emit(new, BIKE_LANE, tid, label, z.name, frame_idx, timestamp_s, quadros=run)

            # O COCO alterna "bus"/"truck" no mesmo ônibus (medido no vídeo C003 do campus): a trilha
            # que foi vista como ônibus em ao menos ``bus_vote_frac`` dos quadros conta como ônibus
            bv = self._bus_votes.setdefault(tid, [0, 0])
            bv[0] += label == "bus"
            bv[1] += 1
            is_bus = bv[0] >= max(1, p.bus_vote_frac * bv[1])
            # O ônibus que chega de longe costuma começar como "truck": quem é "truck" agora, ou já foi
            # visto como "bus", só é acusado depois de bus_confirm_s a mais de votos
            extra = p.bus_confirm_s if (label == "truck" or bv[0] > 0) else 0.0

            # Faixa exclusiva de ônibus (quem não é ônibus, por tempo: converter à direita é rápido)
            z = self._zone_at("bus_lane", fx, fy) if not is_bus else None
            if z is None:
                self._bus_since.pop(tid, None)
            else:
                t0 = self._bus_since.setdefault(tid, timestamp_s)
                if timestamp_s - t0 >= p.bus_lane_min_s + extra:
                    self._emit(new, BUS_LANE, tid, label, z.name, frame_idx, timestamp_s,
                               dentro_s=round(timestamp_s - t0, 1))

            # Parado no ponto de ônibus (ônibus pode)
            z = self._zone_at("bus_stop", fx, fy) if not is_bus else None
            still = self._stationary_for(self._stop_anchor, tid, z, fx, fy, timestamp_s)
            if still is not None and still >= p.bus_stop_dwell_s + extra:
                self._emit(new, BUS_STOP, tid, label, z.name, frame_idx, timestamp_s, parado_s=round(still, 1))

            # Parado na área do cruzamento
            z = self._zone_at("intersection", fx, fy)
            still = self._stationary_for(self._box_anchor, tid, z, fx, fy, timestamp_s)
            if still is not None and still >= p.intersection_stop_s:
                self._emit(new, INTERSECTION_BLOCK, tid, label, z.name, frame_idx, timestamp_s,
                           parado_s=round(still, 1))

            # Veículo na calçada / canteiro
            z = self._zone_at("sidewalk", fx, fy)
            run = self._sidewalk_run.get(tid, 0) + 1 if z is not None else 0
            self._sidewalk_run[tid] = run
            if z is not None and run >= p.sidewalk_min_frames:
                self._emit(new, SIDEWALK, tid, label, z.name, frame_idx, timestamp_s, quadros=run)

            # Preferência ao pedestre na faixa
            z = self._zone_at("crosswalk", fx, fy)
            ped_on = z is not None and any(z.contains(*_foot(pb)) for pb in persons)
            moving = prev is not None and step >= p.moving_min_px
            run = self._crosswalk_run.get(tid, 0) + 1 if (ped_on and moving) else 0
            self._crosswalk_run[tid] = run
            if run >= p.crosswalk_min_frames:
                self._emit(new, PEDESTRIAN_PRIORITY, tid, label, z.name, frame_idx, timestamp_s, quadros=run)

        # Esquece estados de trilhas que sumiram neste quadro (o tracker reaproveita ids nunca)
        for store in (self._sidewalk_run, self._crosswalk_run):
            for tid in [t for t in store if t not in seen]:
                store[tid] = 0
        self._forget_tracks(seen, timestamp_s)
        return new

    def _forget_tracks(self, seen: set, t: float) -> None:
        """Descarta o estado de trilhas sumidas há mais de ``track_forget_s`` (memória limitada 24/7).

        O tracker não reaproveita ids, então uma trilha esquecida não volta: apagar também a
        marca de "já sinalizada" não gera evento repetido.
        """
        for tid in seen:
            self._track_seen[tid] = t
        old = [k for k, ts in self._track_seen.items() if t - ts > self.params.track_forget_s]
        if not old:
            return
        stores = (self._bus_votes, self._sidewalk_run, self._crosswalk_run, self._bike_run, self._stop_anchor,
                  self._box_anchor, self._park_anchor, self._cw_anchor, self._last_foot, self._votes,
                  self._history, self._bus_since, self._last_bbox, self._last_conf, self._seen_frame)
        gone = set(old)
        for k in old:
            del self._track_seen[k]
            for st in stores:
                st.pop(k, None)
            if self._line_det is not None:
                self._line_det.forget_track(k)
        self._pending = {key: v for key, v in self._pending.items() if key[1] not in gone}
        self._fired = {key for key in self._fired if key[1] not in gone}



# ── Imagem parada (teste com foto) ───────────────────────────────────────────
# Numa foto só não há movimento: não dá para saber se o veículo está andando, quanto tempo
# ficou parado, o sentido ou se parou antes da linha. Por isso PARE, conversão proibida,
# contramão, faixa de pedestres e estacionamento ficam só no vídeo/câmera ao vivo; na foto
# vale apenas a lotação da moto, que aparece num quadro só.
def still_image_rules(detections: list[dict], params: Optional[ZoneRuleParams] = None) -> list[dict]:
    """Regras que cabem numa imagem parada (bbox normalizadas [0-1]); devolve detecções novas.

    - moto com 3 ou mais pessoas.
    Abandono e transporte de animal dependem do movimento: só no vídeo.
    """
    p = params or ZoneRuleParams()
    persons = [d["bbox"] for d in detections if d.get("label") == PERSON_LABEL and d.get("bbox")]
    vehicles = [d for d in detections if d.get("label") in MOTOR_VEHICLE_LABELS and d.get("bbox")]
    out = []

    def add(label: str, cat: str, d: dict, **extra):
        out.append({"label": label, "category": cat, "bbox": list(d["bbox"]),
                    "confidence": d.get("confidence", 0.0), "source_model": "regras", **extra})

    for d in vehicles:
        bb = d["bbox"]
        if d["label"] != "motorcycle" or bb[3] - bb[1] < p.overload_min_box_h:
            continue
        n = _occupants(bb, persons)
        if n >= p.overload_min_occupants:
            add("moto_overload", MOTO_OVERLOAD, d, ocupantes=n)

    return out
