"""Testes de domain/zone_rules.py (infrações por zona e lotação da moto)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))

from domain.zone_rules import (  # noqa: E402
    ILLEGAL_PARKING, MOTO_OVERLOAD, PEDESTRIAN_PRIORITY, SIDEWALK,
    Zone, ZoneRuleEngine, ZoneRuleParams, point_in_polygon,
)

SQUARE = ((0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6))


def veh(tid, fx, fy, label="car", w=0.1, h=0.1):
    """Veículo com o ponto de apoio (meio da borda inferior) em (fx, fy)."""
    return {"track_id": tid, "label": label, "bbox": [fx - w / 2, fy - h, fx + w / 2, fy]}


def person(fx, fy, w=0.04, h=0.12, tid=None):
    return {"track_id": tid, "label": "person", "bbox": [fx - w / 2, fy - h, fx + w / 2, fy]}


class TestGeometry:
    def test_point_in_polygon(self):
        assert point_in_polygon(0.5, 0.5, list(SQUARE))
        assert not point_in_polygon(0.7, 0.5, list(SQUARE))

    def test_zona_invalida(self):
        with pytest.raises(ValueError):
            Zone("x", "lava", SQUARE)
        with pytest.raises(ValueError):
            Zone("x", "sidewalk", SQUARE[:2])
        with pytest.raises(ValueError):
            Zone("x", "sidewalk", ((0, 0), (2, 0), (0, 1)))

    def test_from_dict_roundtrip(self):
        z = Zone.from_dict({"name": "calcada", "kind": "sidewalk", "points": [list(p) for p in SQUARE]})
        assert Zone.from_dict(z.as_dict()) == z


class TestParking:
    def eng(self, dwell=10.0):
        return ZoneRuleEngine([Zone("R6a", "no_parking", SQUARE)], ZoneRuleParams(parking_dwell_s=dwell))

    def test_parado_alem_do_limite_gera_um_evento(self):
        e = self.eng()
        evs = []
        for i in range(0, 30):
            evs += e.update([veh(1, 0.5, 0.5)], i, float(i))
        assert [ev.category for ev in evs] == [ILLEGAL_PARKING]
        assert evs[0].zone == "R6a" and evs[0].timestamp_s == 10.0

    def test_parada_curta_nao_e_estacionamento(self):
        e = self.eng()
        evs = []
        for i in range(0, 8):
            evs += e.update([veh(1, 0.5, 0.5)], i, float(i))
        assert evs == []

    def test_em_movimento_na_zona_nao_conta(self):
        e = self.eng()
        evs = []
        for i in range(0, 30):
            evs += e.update([veh(1, 0.41 + (i % 2) * 0.05, 0.5)], i, float(i))
        assert evs == []

    def test_fora_da_zona(self):
        e = self.eng()
        evs = []
        for i in range(0, 30):
            evs += e.update([veh(1, 0.8, 0.8)], i, float(i))
        assert evs == []

    def test_camera_instavel_zera_cronometro(self):
        e = self.eng()
        evs = []
        for i in range(0, 8):
            evs += e.update([veh(1, 0.5, 0.5)], i, float(i))
        evs += e.update([veh(1, 0.5, 0.5)], 8, 8.0, camera_stable=False)
        for i in range(9, 15):
            evs += e.update([veh(1, 0.5, 0.5)], i, float(i))
        assert evs == []   # recomeçou em t=9; precisaria chegar a t=19

    def test_usa_ponto_de_apoio_nao_centroide(self):
        # caixa alta: centróide dentro da zona, mas a roda (borda inferior) fora
        e = self.eng()
        evs = []
        for i in range(0, 30):
            evs += e.update([veh(1, 0.5, 0.75, h=0.4)], i, float(i))
        assert evs == []


class TestSidewalk:
    def test_veiculo_na_calcada(self):
        e = ZoneRuleEngine([Zone("passeio", "sidewalk", SQUARE)], ZoneRuleParams(sidewalk_min_frames=3))
        evs = []
        for i in range(6):
            evs += e.update([veh(7, 0.45 + i * 0.02, 0.5, label="motorcycle")], i, i / 10)
        assert [(ev.category, ev.track_id) for ev in evs] == [(SIDEWALK, 7)]

    def test_toque_rapido_nao_conta(self):
        e = ZoneRuleEngine([Zone("passeio", "sidewalk", SQUARE)], ZoneRuleParams(sidewalk_min_frames=3))
        evs = []
        for i, fx in enumerate([0.3, 0.45, 0.48, 0.7, 0.45, 0.8]):
            evs += e.update([veh(7, fx, 0.5)], i, i / 10)
        assert evs == []

    def test_bicicleta_e_pessoa_ignoradas(self):
        e = ZoneRuleEngine([Zone("passeio", "sidewalk", SQUARE)], ZoneRuleParams(sidewalk_min_frames=1))
        evs = []
        for i in range(5):
            evs += e.update([veh(1, 0.5, 0.5, label="bicycle"), person(0.5, 0.5, tid=2)], i, i / 10)
        assert evs == []


class TestCrosswalk:
    def eng(self):
        return ZoneRuleEngine([Zone("faixa", "crosswalk", SQUARE)], ZoneRuleParams(crosswalk_min_frames=3))

    def test_carro_avanca_com_pedestre_na_faixa(self):
        e = self.eng()
        evs = []
        for i in range(6):
            evs += e.update([veh(3, 0.42 + i * 0.03, 0.5), person(0.55, 0.45)], i, i / 10)
        assert [ev.category for ev in evs] == [PEDESTRIAN_PRIORITY]

    def test_carro_parado_aguardando(self):
        e = self.eng()
        evs = []
        for i in range(10):
            evs += e.update([veh(3, 0.45, 0.5), person(0.55, 0.45)], i, i / 10)
        assert evs == []

    def test_sem_pedestre(self):
        e = self.eng()
        evs = []
        for i in range(6):
            evs += e.update([veh(3, 0.42 + i * 0.03, 0.5), person(0.9, 0.9)], i, i / 10)
        assert evs == []


class TestMotoOverload:
    def moto_with(self, n_people, tid=5):
        m = veh(tid, 0.5, 0.8, label="motorcycle", w=0.12, h=0.12)
        ppl = [person(0.46 + k * 0.04, 0.79, h=0.2) for k in range(n_people)]
        return [m, *ppl]

    def test_tres_ocupantes(self):
        e = ZoneRuleEngine([], ZoneRuleParams(overload_votes=3))
        evs = []
        for i in range(5):
            evs += e.update(self.moto_with(3), i, i / 10)
        assert [(ev.category, ev.track_id) for ev in evs] == [(MOTO_OVERLOAD, 5)]
        assert evs[0].detail["ocupantes_max"] == 3

    def test_condutor_e_garupa_ok(self):
        e = ZoneRuleEngine([], ZoneRuleParams(overload_votes=3))
        evs = []
        for i in range(5):
            evs += e.update(self.moto_with(2), i, i / 10)
        assert evs == []

    def test_pedestre_ao_lado_nao_conta(self):
        e = ZoneRuleEngine([], ZoneRuleParams(overload_votes=3))
        evs = []
        for i in range(5):
            dets = self.moto_with(2) + [person(0.75, 0.79, h=0.2)]
            evs += e.update(dets, i, i / 10)
        assert evs == []

    def test_maioria_dos_votos(self):
        e = ZoneRuleEngine([], ZoneRuleParams(overload_votes=3))
        evs = []
        for i, n in enumerate([3, 2, 2, 2, 2]):   # um quadro com detecção duplicada não basta
            evs += e.update(self.moto_with(n), i, i / 10)
        assert evs == []

    def test_moto_pequena_ignorada(self):
        e = ZoneRuleEngine([], ZoneRuleParams(overload_votes=3, overload_min_box_h=0.2))
        evs = []
        for i in range(5):
            evs += e.update(self.moto_with(3), i, i / 10)
        assert evs == []


def test_um_evento_por_trilha_e_contagem():
    e = ZoneRuleEngine([Zone("passeio", "sidewalk", SQUARE)], ZoneRuleParams(sidewalk_min_frames=1))
    for i in range(10):
        e.update([veh(1, 0.5, 0.5), veh(2, 0.45, 0.45)], i, i / 10)
    assert e.counts()[SIDEWALK] == 2
    assert set(e.flagged()) == {1, 2}


class TestCrosswalkStop:
    def test_parado_sobre_a_faixa(self):
        from domain.zone_rules import CROSSWALK_STOP
        e = ZoneRuleEngine([Zone("faixa", "crosswalk", SQUARE)], ZoneRuleParams(crosswalk_stop_s=3.0))
        evs = []
        for i in range(10):
            evs += e.update([veh(4, 0.5, 0.5)], i, float(i))
        assert [ev.category for ev in evs] == [CROSSWALK_STOP]
        assert evs[0].detail["parado_s"] == 3.0

    def test_passando_pela_faixa_nao_conta(self):
        e = ZoneRuleEngine([Zone("faixa", "crosswalk", SQUARE)], ZoneRuleParams(crosswalk_stop_s=3.0))
        evs = []
        for i in range(8):
            evs += e.update([veh(4, 0.41 + i * 0.025, 0.5)], i, float(i))
        assert evs == []
