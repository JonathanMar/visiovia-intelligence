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
- ``moto_overload_violation`` — motocicleta com mais de um passageiro, isto é,
  lotação excedente (art. 231, VII; a gravidade deve ser conferida no MBFT).
  Pessoas associadas à caixa da moto, por votação: ``overload_votes`` contagens;
  decide pela maioria.

Animais (não são infrações de trânsito; possível abandono ou maus-tratos, Lei 9.605/1998,
art. 32): independem de zonas e só valem com câmera parada.
- ``animal_loose_violation`` — cachorro sem nenhuma pessoa por perto (distância entre
  centros < ``animal_near_factor`` × altura da caixa do cachorro, mínimo
  ``animal_near_min``) por ``animal_alone_s`` segundos. Coleira não é visível para o
  modelo COCO: o critério é só a distância de pessoas.
- ``animal_in_vehicle_violation`` — cachorro ou gato dentro da caixa de um veículo
  parado, sem pessoa no veículo nem ao lado dele, por ``animal_vehicle_s`` segundos
  (ninguém desceu com o animal). Quem está atrás do vidro escuro pode não ser
  detectado: é indício para conferir, não prova.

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

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional

from domain.line_crossing import LineCrossingDetector, VirtualLine, image_direction_labels

ZONE_KINDS = ("no_parking", "sidewalk", "crosswalk")
ZONE_KIND_LABELS = {"no_parking": "proibido estacionar", "sidewalk": "calçada/canteiro",
                    "crosswalk": "faixa de pedestres"}

# Categorias de evento geradas por este módulo (mesmos nomes no banco e no painel)
ILLEGAL_PARKING = "illegal_parking_violation"
SIDEWALK = "sidewalk_violation"
PEDESTRIAN_PRIORITY = "pedestrian_priority_violation"
CROSSWALK_STOP = "crosswalk_stop_violation"
FORBIDDEN_CROSSING = "forbidden_crossing_violation"
STOP_SIGN = "stop_sign_violation"
MOTO_OVERLOAD = "moto_overload_violation"
ANIMAL_LOOSE = "animal_loose_violation"
ANIMAL_IN_VEHICLE = "animal_in_vehicle_violation"
ZONE_CATEGORIES = (ILLEGAL_PARKING, SIDEWALK, PEDESTRIAN_PRIORITY, CROSSWALK_STOP, FORBIDDEN_CROSSING,
                   STOP_SIGN, MOTO_OVERLOAD, ANIMAL_LOOSE, ANIMAL_IN_VEHICLE)
RULE_LINE_KINDS = ("forbidden", "stop")
RULE_LINE_KIND_LABELS = {"forbidden": "conversão/retorno proibido", "stop": "PARE (parada obrigatória)"}
# Espaço de trabalho das linhas: coordenadas normalizadas × 1000 (mesmo critério de sentido
# do painel, que usa coordenadas normalizadas). A histerese de 6 unidades = 0,6% do quadro.
_LINE_SPACE = 1000.0

# Rótulos COCO tratados como veículo automotor (bicicleta fica de fora: a calçada
# para bicicleta tem regra própria, art. 255, e é comum no campus)
MOTOR_VEHICLE_LABELS = ("car", "motorcycle", "bus", "truck")
PERSON_LABEL = "person"
ANIMAL_LABELS = ("dog", "cat")
LOOSE_ANIMAL_LABELS = ("dog",)        # gato solto na rua é comum e não indica abandono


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
        return cls(name=str(d.get("name") or d.get("kind")), kind=str(d.get("kind")), points=pts,
                   direction=(d.get("direction") or None))

    def as_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "points": [list(p) for p in self.points],
                "direction": self.direction}


@dataclass
class ZoneRuleParams:
    parking_dwell_s: float = 60.0       # parado na zona por mais que isso = estacionado
    stationary_px: float = 0.02         # deslocamento máx. (fração da largura) para "parado"
    sidewalk_min_frames: int = 5
    crosswalk_min_frames: int = 3
    crosswalk_stop_s: float = 5.0       # parado sobre a faixa por mais que isso
    moving_min_px: float = 0.004        # deslocamento mín. por quadro (fração) para "em movimento"
    overload_votes: int = 5             # contagens de ocupantes antes de decidir
    overload_min_occupants: int = 3     # > 1 passageiro = 3 ou mais pessoas na moto
    overload_min_box_h: float = 0.06    # altura mín. da caixa da moto (fração) para contar
    stop_min_s: float = 1.0             # PARE: tempo parado exigido antes da linha
    stop_px: float = 0.01               # PARE: deslocamento máx. (fração) para considerar parado
    stop_window_s: float = 6.0          # PARE: janela de histórico antes do cruzamento
    animal_alone_s: float = 30.0        # cachorro sem pessoa por perto por mais que isso
    animal_near_factor: float = 4.0     # "por perto": distância < fator × altura da caixa do animal
    animal_near_min: float = 0.12       # ... e nunca menos que isso (fração da largura)
    animal_vehicle_s: float = 60.0      # animal no veículo parado e sem pessoa por mais que isso
    animal_grace_s: float = 3.0         # some por até isso (detecção falhou) sem zerar o tempo


@dataclass
class ZoneEvent:
    category: str
    track_id: int
    label: str
    zone: Optional[str]
    frame_idx: int
    timestamp_s: float
    detail: dict = field(default_factory=dict)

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
        self._line_det = LineCrossingDetector([ln.virtual_line() for ln in self.lines],
                                              classes=MOTOR_VEHICLE_LABELS) if self.lines else None
        self._history: dict[int, deque] = {}           # tid -> deque[(t, x, y)] do ponto de apoio
        self.events: list[ZoneEvent] = []
        self._fired: set[tuple[str, int]] = set()
        self._park_anchor: dict[int, tuple[float, float, float, str]] = {}   # tid -> (x, y, t0, zona)
        self._cw_anchor: dict[int, tuple[float, float, float, str]] = {}
        self._sidewalk_run: dict[int, int] = {}
        self._crosswalk_run: dict[int, int] = {}
        self._last_foot: dict[int, tuple[float, float]] = {}
        self._votes: dict[int, deque] = {}
        self._alone_since: dict[int, float] = {}       # animal tid -> início do "sem pessoa por perto"
        self._in_vehicle_since: dict[int, tuple[float, int]] = {}   # animal tid -> (início, tid do veículo)
        self._veh_anchor: dict[int, tuple[float, float]] = {}       # veículo tid -> ponto quando parou
        self._seen_at: dict[int, float] = {}           # tid -> último instante visto (animais e veículos)

    # ── utilidades ───────────────────────────────────────────────────────────
    def _zones(self, kind: str) -> list[Zone]:
        return [z for z in self.zones if z.kind == kind]

    def _zone_at(self, kind: str, x: float, y: float) -> Optional[Zone]:
        return next((z for z in self._zones(kind) if z.contains(x, y)), None)

    def _emit(self, out: list, category: str, tid: int, label: str, zone: Optional[str],
              frame_idx: int, t: float, **detail) -> None:
        key = (category, tid)
        if key in self._fired:
            return
        self._fired.add(key)
        ev = ZoneEvent(category, tid, label, zone, frame_idx, t, detail)
        self.events.append(ev)
        out.append(ev)

    def reset_timers(self) -> None:
        """Câmera moveu: as zonas deixam de corresponder à cena; zera cronômetros e sequências."""
        self._park_anchor.clear()
        self._cw_anchor.clear()
        self._sidewalk_run.clear()
        self._crosswalk_run.clear()
        self._last_foot.clear()
        self._history.clear()
        self._alone_since.clear()
        self._in_vehicle_since.clear()
        self._veh_anchor.clear()
        self._seen_at.clear()
        if self._line_det is not None:
            self._line_det.reset_positions()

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
        """Cachorro sem tutor por perto e animal deixado sozinho em veículo parado."""
        p = self.params
        animals = [d for d in detections
                   if d.get("track_id") is not None and d.get("label") in ANIMAL_LABELS and d.get("bbox")]
        # veículos parados: âncora do ponto de apoio; andou mais que stationary_px, recomeça
        stopped = set()
        for v in vehicles:
            fx, fy = _foot(v["bbox"])
            anc = self._veh_anchor.get(v["track_id"])
            if anc is None or ((fx - anc[0]) ** 2 + (fy - anc[1]) ** 2) ** 0.5 > p.stationary_px:
                self._veh_anchor[v["track_id"]] = (fx, fy)
            else:
                stopped.add(v["track_id"])
        seen = set()
        for a in animals:
            tid, ab = a["track_id"], a["bbox"]
            seen.add(tid)
            host = next((v for v in vehicles if _animal_in(ab, v["bbox"])), None)
            if host is not None:
                self._alone_since.pop(tid, None)
                hb = _grow(host["bbox"], 0.25)       # pessoa no veículo ou ao lado dele
                someone = any(_inside(pb, hb) >= 0.3 for pb in persons)
                start = self._in_vehicle_since.get(tid)
                if someone or host["track_id"] not in stopped or (start and start[1] != host["track_id"]):
                    self._in_vehicle_since[tid] = (t, host["track_id"])
                elif start is None:
                    self._in_vehicle_since[tid] = (t, host["track_id"])
                elif t - start[0] >= p.animal_vehicle_s:
                    self._emit(new, ANIMAL_IN_VEHICLE, tid, a["label"], None, frame_idx, t,
                               veiculo=host["label"], segundos=round(t - start[0]))
                continue
            prev = self._in_vehicle_since.get(tid)
            if prev is not None and prev[1] in self._seen_at and prev[1] not in {v["track_id"] for v in vehicles}:
                continue                         # o veículo só não foi detectado neste quadro
            self._in_vehicle_since.pop(tid, None)
            if a["label"] not in LOOSE_ANIMAL_LABELS:
                continue
            ax, ay = (ab[0] + ab[2]) / 2, (ab[1] + ab[3]) / 2
            near = max(p.animal_near_min, p.animal_near_factor * (ab[3] - ab[1]))
            if any((((pb[0] + pb[2]) / 2 - ax) ** 2 + ((pb[1] + pb[3]) / 2 - ay) ** 2) ** 0.5 < near
                   for pb in persons):
                self._alone_since[tid] = t
                continue
            t0 = self._alone_since.setdefault(tid, t)
            if t - t0 >= p.animal_alone_s:
                self._emit(new, ANIMAL_LOOSE, tid, a["label"], None, frame_idx, t, segundos=round(t - t0))
        # Detecção falha num quadro ou outro: só esquece quem sumiu há mais que a tolerância
        for tid in seen | {v["track_id"] for v in vehicles}:
            self._seen_at[tid] = t
        gone = {k for k, ts in self._seen_at.items() if t - ts > p.animal_grace_s}
        for k in gone:
            del self._seen_at[k]
            for store in (self._alone_since, self._in_vehicle_since, self._veh_anchor):
                store.pop(k, None)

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
               camera_stable: bool = True) -> list[ZoneEvent]:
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

        self._animals(detections, vehicles, persons, frame_idx, timestamp_s, new)

        if not self.zones and not self.lines:
            return new

        # Linhas de regra: histórico do ponto de apoio e cruzamentos
        if self._line_det is not None:
            for d in vehicles:
                fx, fy = _foot(d["bbox"])
                hist = self._history.setdefault(d["track_id"], deque())
                hist.append((timestamp_s, fx, fy))
                while hist and hist[0][0] < timestamp_s - self.params.stop_window_s - 1.0:
                    hist.popleft()
            pseudo = [{**d, "bbox": [_foot(d["bbox"])[0], _foot(d["bbox"])[1]] * 2} for d in vehicles]
            by_name = {ln.name: ln for ln in self.lines}
            for ev in self._line_det.update(pseudo, int(_LINE_SPACE), int(_LINE_SPACE), frame_idx, timestamp_s):
                ln = by_name[ev.line]
                if ln.direction is not None and ev.direction != ln.direction:
                    continue
                if ln.kind == "forbidden":
                    self._emit(new, FORBIDDEN_CROSSING, ev.track_id, ev.label, ln.name, frame_idx, timestamp_s,
                               sentido=ev.direction)
                elif not self._stopped_before(ev.track_id, timestamp_s):
                    self._emit(new, STOP_SIGN, ev.track_id, ev.label, ln.name, frame_idx, timestamp_s,
                               sentido=ev.direction)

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
        return new



# ── Imagem parada (teste com foto) ───────────────────────────────────────────
# Numa foto só não há movimento: não dá para saber se o veículo está andando, quanto tempo
# ficou parado, o sentido ou se parou antes da linha. Por isso PARE, conversão proibida,
# contramão, faixa de pedestres e estacionamento ficam só no vídeo/câmera ao vivo; na foto
# vale apenas a lotação da moto, que aparece num quadro só.
def still_image_rules(detections: list[dict], params: Optional[ZoneRuleParams] = None) -> list[dict]:
    """Regras que cabem numa imagem parada (bbox normalizadas [0-1]); devolve detecções novas.

    - moto com 3 ou mais pessoas;
    - animal dentro de um veículo sem nenhuma pessoa no veículo nem ao lado (possível abandono);
    - cachorro sem nenhuma pessoa por perto (possível abandono; coleira não é verificada).
    Numa foto não há tempo: os dois casos de animal são indícios, não confirmação.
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

    for a in detections:
        ab = a.get("bbox")
        if a.get("label") not in ANIMAL_LABELS or not ab:
            continue
        host = next((v for v in vehicles if _animal_in(ab, v["bbox"])), None)
        if host is not None:
            hb = _grow(host["bbox"], 0.25)
            if not any(_inside(pb, hb) >= 0.3 for pb in persons):
                add("animal_in_vehicle", ANIMAL_IN_VEHICLE, a, veiculo=host["label"])
            continue
        if a["label"] in LOOSE_ANIMAL_LABELS:
            ax, ay = (ab[0] + ab[2]) / 2, (ab[1] + ab[3]) / 2
            near = max(p.animal_near_min, p.animal_near_factor * (ab[3] - ab[1]))
            if not any((((pb[0] + pb[2]) / 2 - ax) ** 2 + ((pb[1] + pb[3]) / 2 - ay) ** 2) ** 0.5 < near
                       for pb in persons):
                add("animal_loose", ANIMAL_LOOSE, a)
    return out
