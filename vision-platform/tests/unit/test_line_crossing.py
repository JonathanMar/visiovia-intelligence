"""Testes de domain/line_crossing.py (eventos de circulação em linhas virtuais)."""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))

from domain.line_crossing import (  # noqa: E402
    CameraMotionGuard, LineCrossingDetector, VirtualLine, image_direction_labels,
)

W, H = 1000, 1000


def det(tid, cx, cy, label="car", size=40):
    """Detecção rastreada com centróide (cx, cy) em pixels; bbox normalizado."""
    s = size / 2
    return {"track_id": tid, "label": label, "bbox": [(cx - s) / W, (cy - s) / H, (cx + s) / W, (cy + s) / H]}


def run(detector, path, tid=1, label="car", start=0):
    events = []
    for i, (x, y) in enumerate(path):
        events += detector.update([det(tid, x, y, label)], W, H, frame_idx=start + i, timestamp_s=(start + i) / 10)
    return events


@pytest.fixture
def horizontal():
    # y = 500, da esquerda para a direita: lado "+" = abaixo
    return VirtualLine("L1", (100, 500), (900, 500), direction_labels=("descendo", "subindo"))


class TestDirection:

    def test_descendo(self, horizontal):
        d = LineCrossingDetector([horizontal])
        ev = run(d, [(500, y) for y in range(400, 601, 20)])
        assert len(ev) == 1
        assert (ev[0].direction, ev[0].track_id, ev[0].label) == ("descendo", 1, "car")

    def test_subindo(self, horizontal):
        d = LineCrossingDetector([horizontal])
        ev = run(d, [(500, y) for y in range(600, 399, -20)])
        assert [e.direction for e in ev] == ["subindo"]

    def test_linha_vertical_e_diagonal(self):
        vert = VirtualLine("V", (500, 0), (500, 1000), direction_labels=("dir_esq", "esq_dir"))
        d = LineCrossingDetector([vert])
        ev = run(d, [(x, 300) for x in range(400, 601, 20)])
        # P1→P2 apontando para baixo: lado "+" fica à esquerda (x menor)
        assert [e.direction for e in ev] == ["esq_dir"]

    def test_registra_frame_e_tempo(self, horizontal):
        d = LineCrossingDetector([horizontal])
        ev = run(d, [(500, 400), (500, 450), (500, 550)], start=30)
        assert (ev[0].frame, ev[0].timestamp_s) == (32, 3.2)
        assert ev[0].as_dict()["sentido"] == "descendo"


class TestNoDuplicates:

    def test_um_evento_por_objeto_mesmo_indo_e_voltando(self, horizontal):
        d = LineCrossingDetector([horizontal])
        ev = run(d, [(500, 400), (500, 600), (500, 400), (500, 600)])
        assert len(ev) == 1

    def test_tremulacao_em_cima_da_linha_nao_gera_evento(self, horizontal):
        d = LineCrossingDetector([horizontal])
        ev = run(d, [(500, 500 + (3 if i % 2 else -3)) for i in range(30)])  # ±3 px < margem
        assert ev == []

    def test_objetos_diferentes_geram_eventos_separados(self, horizontal):
        d = LineCrossingDetector([horizontal])
        for i, y in enumerate((400, 600)):
            d.update([det(1, 300, y), det(2, 700, 1000 - y)], W, H, i, i / 10)
        assert sorted((e.track_id, e.direction) for e in d.events) == [(1, "descendo"), (2, "subindo")]

    def test_duas_linhas_contam_independente(self, horizontal):
        l2 = VirtualLine("L2", (100, 700), (900, 700))
        d = LineCrossingDetector([horizontal, l2])
        run(d, [(500, y) for y in range(400, 801, 50)])
        assert sorted(e.line for e in d.events) == ["L1", "L2"]


class TestGeometryAndFilters:

    def test_fora_do_segmento_nao_conta(self, horizontal):
        d = LineCrossingDetector([horizontal])
        assert run(d, [(950, 400), (950, 600)]) == []   # cruza a reta, fora do segmento (x>900)

    def test_filtro_de_classe(self, horizontal):
        d = LineCrossingDetector([horizontal], classes={"car", "motorcycle"})
        assert run(d, [(500, 400), (500, 600)], label="person") == []

    def test_classe_por_votacao(self, horizontal):
        d = LineCrossingDetector([horizontal])
        labels = ["truck", "car", "car", "car"]
        for i, (y, lbl) in enumerate(zip((400, 420, 440, 600), labels)):
            d.update([det(7, 500, y, lbl)], W, H, i, i / 10)
        assert d.events[0].label == "car"

    def test_sem_track_id_e_ignorado(self, horizontal):
        d = LineCrossingDetector([horizontal])
        d.update([{"label": "car", "bbox": [0.45, 0.35, 0.55, 0.45]}], W, H, 0, 0.0)
        assert d.events == []

    def test_from_normalized_e_linha_degenerada(self):
        ln = VirtualLine.from_normalized("N", [0, 0.6, 1, 0.6], 1280, 720)
        assert ln.p1 == (0, 432.0) and ln.p2 == (1280, 432.0)
        with pytest.raises(ValueError):
            VirtualLine("X", (10, 10), (10, 10))

    def test_reset_positions_impede_evento_entre_referenciais(self, horizontal):
        """Após movimento de câmera, posição antiga não pode ser usada para concluir cruzamento."""
        d = LineCrossingDetector([horizontal])
        run(d, [(500, 400)])
        d.reset_positions()
        assert run(d, [(500, 600)], start=1) == []

    def test_resumo(self, horizontal):
        d = LineCrossingDetector([horizontal])
        run(d, [(500, 400), (500, 600)], tid=1)
        run(d, [(300, 600), (300, 400)], tid=2, label="motorcycle")
        assert d.summary() == {"L1": {"descendo": {"car": 1}, "subindo": {"motorcycle": 1}}}


class TestCameraMotionGuard:

    @staticmethod
    def scene(shift_x=0):
        rng = np.random.default_rng(0)
        base = (rng.random((240, 320)) * 255).astype(np.uint8)
        base = cv2.GaussianBlur(base, (5, 5), 0)
        return np.roll(base, shift_x, axis=1)

    def test_camera_parada_fica_estavel(self):
        g = CameraMotionGuard(settle_frames=3)
        results = [g.is_stable(self.scene()) for _ in range(6)]
        assert results[-1] is True
        assert results[:3] == [False, False, False]

    def test_panoramica_fica_instavel(self):
        g = CameraMotionGuard(settle_frames=3)
        results = [g.is_stable(self.scene(shift_x=8 * i)) for i in range(8)]  # 8 px/frame em 320 px
        assert not any(results)
        assert g.unstable_ratio == 1.0

    def test_veiculo_grande_com_camera_parada_nao_e_movimento(self):
        """Regressão: um objeto grande atravessando a cena não pode parecer câmera em movimento."""
        rng = np.random.default_rng(1)
        bg = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (5, 5), 0)
        obj = cv2.GaussianBlur((rng.random((90, 110)) * 255).astype(np.uint8), (5, 5), 0)
        g = CameraMotionGuard(settle_frames=3)
        results = []
        for i in range(20):                          # 1/3 da largura, descendo 8 px/frame
            f = bg.copy(); y = 10 + 8 * i
            f[y:y + 90, 100:210] = obj[:min(90, 240 - y)]
            box = [100 / 320, y / 240, 210 / 320, min(y + 90, 240) / 240]
            results.append(g.is_stable(f, [box]))
        assert all(results[3:]), results

    def test_panoramica_com_objeto_continua_instavel(self):
        rng = np.random.default_rng(2)
        bg = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (5, 5), 0)
        g = CameraMotionGuard(settle_frames=3)
        box = [0.3, 0.3, 0.6, 0.6]
        results = [g.is_stable(np.roll(bg, 8 * i, axis=1), [box]) for i in range(8)]
        assert not any(results)


class TestDirectionLabels:

    @pytest.mark.parametrize("p1, p2, expected", [
        ((0, 500), (1000, 500), ("descendo", "subindo")),          # horizontal desenhada →
        ((1000, 500), (0, 500), ("subindo", "descendo")),          # horizontal desenhada ←
        ((500, 0), (500, 1000), ("para a esquerda", "para a direita")),
        ((500, 1000), (500, 0), ("para a direita", "para a esquerda")),
    ])
    def test_rotulos_pela_imagem(self, p1, p2, expected):
        assert image_direction_labels(p1, p2) == expected

    @pytest.mark.parametrize("p1, p2", [((100, 500), (900, 500)), ((900, 500), (100, 500)),
                                        ((100, 450), (900, 550))])
    def test_descer_e_sempre_descendo(self, p1, p2):
        """O nome do sentido não depende da ordem em que a linha foi desenhada."""
        ln = VirtualLine("L", p1, p2, direction_labels=image_direction_labels(p1, p2))
        d = LineCrossingDetector([ln])
        assert [e.direction for e in run(d, [(500, 300), (500, 700)])] == ["descendo"]
        assert [e.direction for e in run(d, [(400, 700), (400, 300)], tid=2)] == ["subindo"]
