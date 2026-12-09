"""Cenas simuladas de câmera de segurança para demonstrar as regras de animal.

Uma câmera fixa na fachada filma a rua. Cada cena gera, quadro a quadro, as caixas que o
detector e o rastreador entregariam (com pequenos tremores e algumas falhas de detecção) e
as passa pelo MESMO ``ZoneRuleEngine`` usado nos vídeos. A decisão não é roteirizada: se a
regra mudar, a demonstração muda junto.

Coordenadas normalizadas [0-1]; a rua corre da esquerda para a direita:
  0,00–0,30 fachada · 0,30–0,44 calçada do outro lado · 0,44–0,74 pista · 0,74–1,00 calçada.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from typing import Callable

from domain.zone_rules import ANIMAL_ABANDONED, ANIMAL_TRANSPORT, ZoneRuleEngine

FPS = 4
DT = 1.0 / FPS

CAR_W, CAR_Y1, CAR_Y2 = 0.26, 0.50, 0.72
PARK_X = 0.34                                       # onde o carro para (borda esquerda)
DOG_WIN = (0.155, 0.04, 0.205, 0.105)               # cabeça do cão na janela traseira (rel. ao carro)
DOG_W, DOG_H, DOG_Y2 = 0.075, 0.085, 0.86           # cão em pé na calçada
PERSON_W, PERSON_H = 0.045, 0.30

SCENES = {
    "abandono": {
        "titulo": "Abandono ao descer do veículo",
        "descricao": "O carro chega e para, o cão desce com o motorista, o motorista volta ao carro e vai "
                     "embora. O cão fica sozinho na calçada.",
        "esperado": ANIMAL_ABANDONED,
    },
    "tutor": {
        "titulo": "Tutor fica com o cão (não é infração)",
        "descricao": "Mesma chegada, mas quem desce fica com o cão e os dois seguem a pé depois que o "
                     "carro (um táxi, por exemplo) vai embora.",
        "esperado": None,
    },
    "transporte": {
        "titulo": "Animal solto em veículo andando",
        "descricao": "Um carro passa com o cão para fora da janela, sem caixa de transporte nem cinto "
                     "próprio para animais.",
        "esperado": ANIMAL_TRANSPORT,
    },
}


def _ease(a: float, b: float, t0: float, t1: float, t: float) -> float:
    """Interpolação suave de a (em t0) para b (em t1)."""
    if t <= t0:
        return a
    if t >= t1:
        return b
    u = (t - t0) / (t1 - t0)
    u = u * u * (3 - 2 * u)
    return a + (b - a) * u


def _car(x: float) -> list[float]:
    return [x, CAR_Y1, x + CAR_W, CAR_Y2]


def _person(cx: float, y2: float = 0.88) -> list[float]:
    return [cx - PERSON_W / 2, y2 - PERSON_H, cx + PERSON_W / 2, y2]


def _dog_ground(cx: float, y2: float = DOG_Y2) -> list[float]:
    return [cx - DOG_W / 2, y2 - DOG_H, cx + DOG_W / 2, y2]


def _dog_window(car_x: float) -> list[float]:
    return [car_x + DOG_WIN[0], CAR_Y1 + DOG_WIN[1], car_x + DOG_WIN[2], CAR_Y1 + DOG_WIN[3]]


# Cada cena: função t -> lista de objetos {id, label, bbox, look} e a duração em segundos
def _abandono(t: float) -> list[dict]:
    out = []
    car_x = _ease(-0.30, PARK_X, 0.0, 4.0, t) if t < 16 else _ease(PARK_X, 1.25, 16.0, 21.0, t)
    if car_x < 1.0:
        out.append({"id": 5, "label": "car", "bbox": _car(car_x), "look": "car"})
    if 5.5 <= t < 9.0:
        out.append({"id": 1, "label": "dog", "bbox": _dog_window(car_x), "look": "dog_window"})
    if 7.0 <= t < 15.0:                              # motorista desce, abre a porta de trás, volta
        if t < 8.5:
            px = _ease(0.57, 0.50, 7.0, 8.5, t)
        elif t < 12.0:
            px = 0.50
        else:
            px = _ease(0.50, 0.57, 12.0, 14.5, t)
        out.append({"id": 2, "label": "person", "bbox": _person(px), "look": "person"})
    if t >= 9.0:
        if t < 12.5:
            dx = _ease(0.48, 0.555, 9.0, 10.5, t)
        else:                                         # depois fica cheirando a calçada, sem sair dali
            dx = _ease(0.555, 0.60, 22.0, 26.0, t) if t < 30 else _ease(0.60, 0.57, 30.0, 33.0, t)
        out.append({"id": 1, "label": "dog", "bbox": _dog_ground(dx), "look": "dog"})
    if 26.0 <= t < 34.0:                             # pedestre passa do outro lado da rua (longe)
        px = _ease(-0.05, 1.05, 26.0, 34.0, t)
        out.append({"id": 3, "label": "person", "bbox": _person(px, 0.42), "look": "person_far"})
    return out


def _tutor(t: float) -> list[dict]:
    out = []
    car_x = _ease(-0.30, PARK_X, 0.0, 4.0, t) if t < 16 else _ease(PARK_X, 1.25, 16.0, 21.0, t)
    if car_x < 1.0:
        out.append({"id": 5, "label": "car", "bbox": _car(car_x), "look": "car"})
    if 5.5 <= t < 9.0:
        out.append({"id": 1, "label": "dog", "bbox": _dog_window(car_x), "look": "dog_window"})
    if t >= 7.0:                                      # passageiro desce e fica
        if t < 8.5:
            px = _ease(0.57, 0.50, 7.0, 8.5, t)
        else:
            px = _ease(0.50, -0.10, 24.0, 34.0, t)
        out.append({"id": 2, "label": "person", "bbox": _person(px), "look": "person"})
    if t >= 9.0:
        dx = _ease(0.48, 0.555, 9.0, 10.5, t) if t < 24 else _ease(0.555, -0.05, 24.0, 34.0, t)
        out.append({"id": 1, "label": "dog", "bbox": _dog_ground(dx), "look": "dog"})
    return out


def _transporte(t: float) -> list[dict]:
    out = []
    car_x = _ease(-0.30, 1.05, 0.0, 9.0, t)
    if car_x < 1.0:
        out.append({"id": 5, "label": "car", "bbox": _car(car_x), "look": "car"})
        if car_x > -0.12:
            out.append({"id": 1, "label": "dog", "bbox": _dog_window(car_x), "look": "dog_window_out"})
    return out


_SCRIPTS: dict[str, tuple[Callable[[float], list[dict]], float]] = {
    "abandono": (_abandono, 44.0),
    "tutor": (_tutor, 36.0),
    "transporte": (_transporte, 5.5),      # termina com o carro ainda na imagem
}


def _status(eng: ZoneRuleEngine, dets: list[dict], t: float, fired: dict, dog_in_scene: bool,
            cancelled: bool) -> tuple[str, int]:
    """Texto do que a regra está 'pensando' sobre o cão e a etapa (0–5) do abandono; -1 = cancelada."""
    p = eng.params
    if (ANIMAL_ABANDONED, 1) in eng._fired:
        return f"Alerta: animal abandonado (sozinho há {fired.get('segundos', 20)} s depois que o carro saiu).", 5
    if (ANIMAL_TRANSPORT, 1) in eng._fired:
        return "Alerta: animal solto em carro em movimento.", 5
    o = eng._origin.get(1)
    car = next((d for d in dets if d["label"] == "car"), None)
    dog = next((d for d in dets if d["label"] == "dog"), None)
    if dog is None and dog_in_scene:
        return "O detector não achou o cão neste quadro; a regra tolera falhas de até 3 s.", -2
    if cancelled:
        return "Uma pessoa ficou com o cão depois que o carro saiu: não é abandono, nenhum alerta.", -1
    if 1 in eng._ride and car is not None:
        return "Cão visto junto ao carro em movimento: conferindo se anda junto com ele…", 1
    if o is None:
        if dog is None and car is not None:
            return "Carro em movimento." if t < 4.0 else "Carro parado.", 0
        if dog is None:
            return "Nenhum carro nem animal na cena.", 0
        return "Cão na cena, mas não veio de um carro que acabou de chegar: nada a conferir.", 0
    if o["left"] is None:
        if dog is not None and dog.get("look", "").startswith("dog_window"):
            return "Cão visto dentro do carro que chegou e parou: o sistema anota de qual carro ele veio.", 2
        return "Cão fora do carro de onde desceu; aguardando para ver se o carro fica ou vai embora.", 3
    c = ((dog["bbox"][0] + dog["bbox"][2]) / 2, (dog["bbox"][1] + dog["bbox"][3]) / 2)
    near = max(p.animal_near_min, p.animal_near_factor * (dog["bbox"][3] - dog["bbox"][1]))
    if o["near"] is not None or any(
            ((c[0] - (d["bbox"][0] + d["bbox"][2]) / 2) ** 2 + (c[1] - (d["bbox"][1] + d["bbox"][3]) / 2) ** 2) ** 0.5
            < near for d in dets if d["label"] == "person"):
        secs = t - o["near"] if o["near"] is not None else 0
        return f"O carro foi embora; uma pessoa está com o cão há {secs:.0f} s.", 4
    alone = t - o["left"]
    return f"O carro foi embora; cão sozinho há {alone:.0f} s de {p.animal_abandon_s:.0f} s.", 4


@lru_cache(maxsize=8)
def simulate(scene: str) -> bytes:
    """Cena já serializada em JSON (bytes imutáveis: o cache não pode ser alterado por quem chama)."""
    return json.dumps(run(scene), ensure_ascii=False, separators=(",", ":")).encode()


def run(scene: str) -> dict:
    """Roda a cena no motor de regras; devolve quadros (objetos + caixas detectadas) e eventos."""
    if scene not in _SCRIPTS:
        raise KeyError(scene)
    script, duration = _SCRIPTS[scene]
    rnd = random.Random(42)
    eng = ZoneRuleEngine()
    frames, events = [], []
    fired: dict = {}
    had = False
    n = int(duration * FPS) + 1
    for i in range(n):
        t = round(i * DT, 3)
        objs = script(t)
        dets = []
        for o in objs:
            # o detector erra às vezes: cão some em ~4% dos quadros; caixas tremem um pouco
            if o["label"] == "dog" and rnd.random() < 0.04:
                o["detected"] = False
                continue
            j = [round(v + rnd.uniform(-0.003, 0.003), 4) for v in o["bbox"]]
            o["detected"] = True
            o["det_bbox"] = j
            o["conf"] = round(rnd.uniform(0.62, 0.93), 2)
            dets.append({"label": o["label"], "category": o["label"], "bbox": j, "confidence": o["conf"],
                         "track_id": o["id"], "look": o["look"]})
        for ev in eng.update(dets, i, t):
            d = ev.as_dict()
            events.append(d)
            if ev.track_id == 1:
                fired = d
        had = had or 1 in eng._origin
        cancelled = had and 1 not in eng._origin and not fired
        status, stage = _status(eng, dets, t, fired, any(o["label"] == "dog" for o in objs), cancelled)
        miss = stage == -2                    # falha de detecção: mantém o texto anterior e só marca
        if miss and frames:
            status, stage = frames[-1]["status"], frames[-1]["stage"]
        frames.append({
            "t": t,
            "objs": [{"id": o["id"], "label": o["label"], "look": o["look"], "bbox": [round(v, 4) for v in o["bbox"]],
                      **({"det": o["det_bbox"], "conf": o["conf"]} if o["detected"] else {})} for o in objs],
            "status": status,
            "stage": stage,
            "falha": miss,
            "alert": any(e["track_id"] == 1 for e in events),
        })
    meta = SCENES[scene]
    return {"cena": scene, "titulo": meta["titulo"], "descricao": meta["descricao"], "fps": FPS,
            "esperado": meta["esperado"], "eventos": events, "quadros": frames,
            "parametros": {"abandono_s": eng.params.animal_abandon_s, "pessoa_s": eng.params.animal_person_s}}
