"""
traffic_light.py — Estado do semáforo lido da própria imagem (sem modelo novo).

O operador marca uma caixa justa em volta do grupo focal do semáforo que controla a
aproximação. Em cada quadro, contam-se os pixels ACESOS (brilho e saturação altos) com tom
de vermelho, amarelo e verde (o LED "verde" brasileiro é ciano: tom 45-100 no OpenCV). Vence a
cor com mais pixels, se passar de um mínimo; senão o estado é desconhecido.

Medido no cruzamento de Tubarão (câmera pública, noite, 43 quadros ao longo de 70 s, dois
semáforos): o estado lido bateu com o observado em todos os quadros. Em 4 min de vídeo
(3 ciclos), o amarelo, apagado na câmera, sai quase sempre como "desconhecido": seguro, só o
vermelho conta. Com a faixa de vermelho larga (tom < 12) ele piscava como vermelho.

Limitações (declarar no TCC): a caixa precisa ser justa (uma parede turquesa iluminada por
farol caiu como "verde" numa caixa folgada); sol batendo de frente no semáforo pode apagar
as cores; semáforo de pedestres ou de outra aproximação dentro da caixa confunde a leitura.
Nesta câmera o amarelo da lâmpada da direita alterna com o vermelho por ~3 s antes do vermelho
fixo: cada piscada recomeça a contagem, então ninguém é acusado nessa transição (conservador).
Na transmissão ao vivo o tempo é o do processamento, não o do vídeo: se o processamento fica
mais lento que a transmissão, a tolerância de ``red_grace_s`` encolhe em tempo de vídeo.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

RED, YELLOW, GREEN, UNKNOWN = "red", "yellow", "green", "unknown"


def light_color(frame: np.ndarray, box: tuple[float, float, float, float], min_px: int = 4,
                v_min: int = 170, s_min: int = 90) -> str:
    """Cor acesa do semáforo dentro de ``box`` (normalizada [x1, y1, x2, y2])."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    xa, xb = sorted((int(x1 * w), int(round(x2 * w))))
    ya, yb = sorted((int(y1 * h), int(round(y2 * h))))
    xa, ya = max(0, xa), max(0, ya)
    xb, yb = min(w, max(xb, xa + 1)), min(h, max(yb, ya + 1))
    crop = frame[ya:yb, xa:xb]
    if crop.size == 0:
        return UNKNOWN
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype(np.int16)
    lit = (hsv[..., 2] > v_min) & (hsv[..., 1] > s_min)
    counts = {
        # vermelho medido em Tubarão: tom 0-3 e 170-179; o amarelo (laranja, apagado) dá 7-11, então
        # a faixa do vermelho é estreita para o amarelo não virar vermelho
        RED: int((lit & ((hue <= 6) | (hue >= 165))).sum()),
        YELLOW: int((lit & (hue > 6) & (hue < 35)).sum()),
        GREEN: int((lit & (hue >= 45) & (hue < 100)).sum()),
    }
    best = max(counts, key=counts.get)
    return best if counts[best] >= min_px else UNKNOWN


class LightState:
    """Suaviza a leitura quadro a quadro e guarda desde quando o vermelho está aceso.

    Uma cor só passa a valer depois de ``confirm`` leituras iguais seguidas (reflexo de farol
    num quadro não troca o estado). ``red_since`` é o instante da primeira leitura vermelha da
    sequência confirmada.
    """

    def __init__(self, confirm: int = 3):
        self.confirm = max(1, int(confirm))
        self.state = UNKNOWN
        self.raw = UNKNOWN                       # leitura do último quadro, sem suavização
        self.red_since: Optional[float] = None
        self._cand, self._cand_n, self._cand_t = UNKNOWN, 0, 0.0

    def update(self, color: str, t: float) -> str:
        self.raw = color
        if color == self._cand:
            self._cand_n += 1
        else:
            self._cand, self._cand_n, self._cand_t = color, 1, t
        if self._cand_n >= self.confirm and self._cand != self.state:
            self.state = self._cand
            self.red_since = self._cand_t if self.state == RED else None
        return self.state

    def red_for(self, t: float) -> float:
        """Segundos de vermelho confirmado até ``t``; 0 se não está vermelho OU se o quadro atual
        já não lê vermelho (o estado suavizado demora ``confirm`` leituras para sair do vermelho:
        sem isso, quem cruza no primeiro quadro do verde seria acusado)."""
        if self.state != RED or self.raw != RED or self.red_since is None:
            return 0.0
        return t - self.red_since
