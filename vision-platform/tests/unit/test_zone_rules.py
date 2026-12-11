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


class TestRuleLines:
    """Linhas de regra (movimento proibido e PARE), independentes da linha de contagem."""

    def line(self, kind, direction=None):
        from domain.zone_rules import RuleLine
        # horizontal em y = 0,5: cruzar de cima para baixo = "descendo"
        return RuleLine("L", kind, ((0.2, 0.5), (0.8, 0.5)), direction)

    def drive(self, eng, ys, tid=1, dt=0.1, x=0.5):
        # chega andando devagar (0,6%/quadro, sem "parar") por 1,2 s antes: trilha nova perto da
        # linha não conta (troca de id)
        sign = 1 if ys[-1] >= ys[0] else -1
        ys = [ys[0] - sign * 0.006 * k for k in range(12, 0, -1)] + list(ys)
        evs = []
        for i, y in enumerate(ys):
            evs += eng.update([veh(tid, x, y)], i, i * dt)
        return evs

    def test_linha_proibida_qualquer_sentido(self):
        from domain.zone_rules import FORBIDDEN_CROSSING
        e = ZoneRuleEngine(lines=[self.line("forbidden")])
        evs = self.drive(e, [0.40, 0.45, 0.48, 0.52, 0.55, 0.60])
        assert [(ev.category, ev.detail["sentido"]) for ev in evs] == [(FORBIDDEN_CROSSING, "descendo")]

    def test_linha_proibida_so_no_sentido_configurado(self):
        e = ZoneRuleEngine(lines=[self.line("forbidden", "subindo")])
        assert self.drive(e, [0.40, 0.45, 0.55, 0.60]) == []
        e2 = ZoneRuleEngine(lines=[self.line("forbidden", "subindo")])
        assert len(self.drive(e2, [0.60, 0.55, 0.45, 0.40])) == 1

    def test_fora_do_segmento_nao_conta(self):
        e = ZoneRuleEngine(lines=[self.line("forbidden")])
        assert self.drive(e, [0.40, 0.45, 0.55, 0.60], x=0.9) == []

    def test_pare_sem_parar(self):
        from domain.zone_rules import STOP_SIGN
        e = ZoneRuleEngine(lines=[self.line("stop", "descendo")])
        evs = self.drive(e, [0.30 + i * 0.03 for i in range(12)])
        assert [ev.category for ev in evs] == [STOP_SIGN]

    def test_pare_com_parada_completa(self):
        e = ZoneRuleEngine(lines=[self.line("stop", "descendo")])
        ys = [0.40, 0.43, 0.46] + [0.47] * 15 + [0.50, 0.53, 0.56]   # 1,5 s parado antes da linha
        assert self.drive(e, ys) == []

    def test_pare_parada_curta_demais(self):
        e = ZoneRuleEngine(lines=[self.line("stop", "descendo")])
        ys = [0.40, 0.43, 0.46] + [0.47] * 5 + [0.50, 0.53, 0.56]    # 0,5 s parado
        assert len(self.drive(e, ys)) == 1

    def test_pare_sentido_oposto_livre(self):
        e = ZoneRuleEngine(lines=[self.line("stop", "descendo")])
        assert self.drive(e, [0.60 - i * 0.03 for i in range(8)]) == []

    def test_camera_instavel_pausa_linhas(self):
        e = ZoneRuleEngine(lines=[self.line("forbidden")])
        evs = []
        for i, y in enumerate([0.40, 0.45, 0.55, 0.60]):
            evs += e.update([veh(1, 0.5, y)], i, i / 10, camera_stable=False)
        assert evs == []

    def test_validacao_da_linha(self):
        from domain.zone_rules import RuleLine
        with pytest.raises(ValueError):
            RuleLine("x", "stop", ((0.5, 0.5), (0.5, 0.5)))
        with pytest.raises(ValueError):
            RuleLine("x", "stop", ((0.2, 0.5), (0.8, 0.5)), "para a direita")   # horizontal: só sobe/desce
        with pytest.raises(ValueError):
            RuleLine("x", "lava", ((0.2, 0.5), (0.8, 0.5)))
        ln = RuleLine("x", "forbidden", ((0.2, 0.5), (0.8, 0.5)), "subindo")
        assert RuleLine.from_dict(ln.as_dict()) == ln


# ── Ciclofaixa, faixa de ônibus, ponto de ônibus, cruzamento e linha contínua ─────────────
from domain.zone_rules import (  # noqa: E402
    BIKE_LANE, BUS_LANE, BUS_STOP, FORBIDDEN_CROSSING, INTERSECTION_BLOCK, SOLID_LINE, RuleLine,
)


def _run(eng, frames, fps=10.0):
    out = []
    for i, dets in enumerate(frames):
        out += eng.update(dets, i, i / fps)
    return out


class TestFaixasECruzamento:
    def test_ciclofaixa_carro_dispara_bicicleta_nao(self):
        eng = ZoneRuleEngine([Zone("ciclo", "bike_lane", SQUARE)])
        evs = _run(eng, [[veh(1, 0.5, 0.5), veh(2, 0.5, 0.55, label="bicycle")] for _ in range(6)])
        assert [(e.category, e.track_id) for e in evs] == [(BIKE_LANE, 1)]

    def test_ciclofaixa_passagem_rapida_nao_dispara(self):
        eng = ZoneRuleEngine([Zone("ciclo", "bike_lane", SQUARE)])
        frames = [[veh(1, 0.5, 0.5)]] * 3 + [[veh(1, 0.8, 0.8)]] * 5
        assert _run(eng, frames) == []

    def test_faixa_onibus_carro_por_tempo_onibus_nao(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE)])
        # carro andando dentro da faixa por 3,5 s; ônibus o tempo todo
        frames = [[veh(1, 0.45 + 0.001 * i, 0.5), veh(2, 0.5, 0.58, label="bus")] for i in range(36)]
        evs = _run(eng, frames)
        assert [(e.category, e.track_id) for e in evs] == [(BUS_LANE, 1)]
        assert evs[0].detail["dentro_s"] >= 3.0

    def test_onibus_que_o_coco_chama_de_caminhao_nao_dispara(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE)])
        # mesmo ônibus alternando "bus"/"truck" (2 de cada 5 quadros como bus); caminhão de verdade ao lado
        frames = [[veh(1, 0.5, 0.5, label="bus" if i % 5 < 2 else "truck"), veh(2, 0.45, 0.45, label="truck")]
                  for i in range(80)]
        evs = _run(eng, frames)
        assert [(e.category, e.track_id) for e in evs] == [(BUS_LANE, 2)]

    def test_faixa_onibus_conversao_rapida_nao_dispara(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE)])
        frames = [[veh(1, 0.5, 0.5)]] * 15 + [[veh(1, 0.8, 0.5)]] * 30   # 1,5 s dentro e sai
        assert _run(eng, frames) == []

    def test_ponto_onibus_parado(self):
        eng = ZoneRuleEngine([Zone("ponto", "bus_stop", SQUARE)], ZoneRuleParams(bus_stop_dwell_s=2.0))
        frames = [[veh(1, 0.5, 0.5), veh(2, 0.45, 0.45, label="bus")] for _ in range(25)]
        evs = _run(eng, frames)
        assert [(e.category, e.track_id) for e in evs] == [(BUS_STOP, 1)]

    def test_cruzamento_parado_dispara_passando_nao(self):
        eng = ZoneRuleEngine([Zone("cruz", "intersection", SQUARE)], ZoneRuleParams(intersection_stop_s=2.0))
        parado = [[veh(1, 0.5, 0.5), veh(2, 0.41 + 0.01 * i, 0.45)] for i in range(18)]
        evs = _run(eng, parado + [[veh(1, 0.5, 0.5)]] * 5)
        assert [(e.category, e.track_id) for e in evs] == [(INTERSECTION_BLOCK, 1)]

    def test_linha_continua_cruzar_dispara(self):
        ln = RuleLine("contínua", "solid", ((0.5, 0.1), (0.5, 0.9)))
        eng = ZoneRuleEngine(lines=[ln])
        frames = [[veh(1, 0.26 + 0.02 * i, 0.5)] for i in range(20)]
        evs = _run(eng, frames)
        assert [(e.category, e.track_id) for e in evs] == [(SOLID_LINE, 1)]

    def test_linha_continua_sentido_configurado(self):
        ln = RuleLine("contínua", "solid", ((0.5, 0.1), (0.5, 0.9)), "para a esquerda")
        eng = ZoneRuleEngine(lines=[ln])
        frames = [[veh(1, 0.40 + 0.02 * i, 0.5)] for i in range(10)]     # vai para a direita
        assert _run(eng, frames) == []

    def test_camera_moveu_zera_tempos(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE)])
        for i in range(20):
            eng.update([veh(1, 0.5, 0.5)], i, i / 10)
        eng.update([veh(1, 0.5, 0.5)], 20, 2.0, camera_stable=False)
        evs = []
        for i in range(21, 40):                                        # mais 1,9 s: não chega a 3 s
            evs += eng.update([veh(1, 0.5, 0.5)], i, i / 10)
        assert evs == []


class TestRevisaoFaixas:
    """Casos levantados na revisão (QA/segurança) das regras novas."""

    def test_onibus_que_comeca_como_caminhao_nao_dispara(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE)])
        # 3 s inteiros como "truck" (chegando de longe), depois metade dos quadros como "bus"
        frames = [[veh(1, 0.5, 0.5, label="truck" if i < 30 or i % 2 else "bus")] for i in range(100)]
        assert _run(eng, frames) == []

    def test_caminhao_de_verdade_dispara_depois_da_confirmacao(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE)])
        evs = _run(eng, [[veh(1, 0.5, 0.5, label="truck")] for _ in range(70)])
        assert [(e.category, e.track_id) for e in evs] == [(BUS_LANE, 1)]
        assert evs[0].detail["dentro_s"] >= 6.0          # 3 s + 3 s de confirmação

    def test_falha_de_um_quadro_nao_zera_faixa_de_onibus_nem_ciclofaixa(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE),
                              Zone("ciclo", "bike_lane", ((0.0, 0.0), (0.3, 0.0), (0.3, 0.3), (0.0, 0.3)))])
        frames = []
        for i in range(60):
            if i % 4 == 3:
                frames.append([])                          # detecção falhou neste quadro
            else:
                frames.append([veh(1, 0.5, 0.5), veh(2, 0.15, 0.2)])
        cats = {(e.category, e.track_id) for e in _run(eng, frames)}
        assert cats == {(BUS_LANE, 1), (BIKE_LANE, 2)}

    def test_cruzamento_oculto_nao_conta_tempo_sem_ver(self):
        eng = ZoneRuleEngine([Zone("cruz", "intersection", SQUARE)])
        frames = [[veh(1, 0.5, 0.5)]] * 10 + [[]] * 100 + [[veh(1, 0.5, 0.5)]]   # 1 s visto, 10 s oculto
        assert _run(eng, frames) == []

    def test_estado_de_trilha_sumida_e_descartado(self):
        eng = ZoneRuleEngine([Zone("bus", "bus_lane", SQUARE)])
        _run(eng, [[veh(i, 0.5, 0.5)] for i in range(1, 50)])
        assert len(eng._bus_votes) == 49
        eng.update([], 1000, 100.0)
        assert eng._bus_votes == {} and eng._track_seen == {} and eng._last_foot == {}

    @pytest.mark.parametrize("bad", [{"bus_vote_frac": float("nan")}, {"bus_vote_frac": 2.0},
                                     {"bus_vote_frac": "AAAA"}, {"bus_lane_min_s": -1},
                                     {"intersection_stop_s": float("inf")}, {"lane_min_frames": 0},
                                     {"lane_min_frames": 2.5}, {"parking_dwell_s": True}])
    def test_parametros_invalidos_rejeitados(self, bad):
        with pytest.raises(ValueError):
            ZoneRuleParams(**bad)

    def test_parametro_inteiro_aceita_float_integral(self):
        assert ZoneRuleParams(lane_min_frames=5.0).lane_min_frames == 5


class TestTremorNaLinha:
    """Carro parado na fila sobre a linha: o tremor da caixa não é cruzamento (Tubarão, 2026-12-10)."""

    def _linha(self, kind):
        return RuleLine("L", kind, ((0.2, 0.5), (0.8, 0.5)), "descendo")

    @pytest.mark.parametrize("kind", ["forbidden", "solid"])
    def test_parado_tremendo_sobre_a_linha_nao_dispara(self, kind):
        eng = ZoneRuleEngine(lines=[self._linha(kind)])
        evs = []
        for i in range(60):                       # ponto de apoio oscila ±1% em volta da linha
            evs += eng.update([veh(1, 0.5, 0.49 if i % 4 < 2 else 0.51)], i, i * 0.1)
        assert evs == []

    @pytest.mark.parametrize("kind", ["forbidden", "solid"])
    def test_andando_dispara(self, kind):
        eng = ZoneRuleEngine(lines=[self._linha(kind)])
        evs = []
        for i in range(20):
            evs += eng.update([veh(1, 0.5, 0.26 + 0.02 * i)], i, i * 0.1)
        assert len(evs) == 1

    def test_trilha_nova_que_salta_sobre_a_linha_nao_dispara(self):
        # troca de id na fila: a trilha nasce perto da linha e a caixa "salta" para o outro lado
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        evs = []
        for i, y in enumerate((0.47, 0.47, 0.56, 0.58, 0.58, 0.58)):
            evs += eng.update([veh(9, 0.5, y)], i, i * 0.1)
        assert evs == []

    def _seq(self, eng, ys, tid=1, t0=0.0, dt=0.1):
        evs = []
        for i, y in enumerate(ys):
            dets = [] if y is None else [veh(tid, 0.5, y)]
            evs += eng.update(dets, i, t0 + i * dt)
        return evs

    def test_tremor_e_depois_cruzamento_de_verdade_dispara_uma_vez(self):
        # parado sobre a linha tremendo 2 s (descartado) e depois segue: o cruzamento real conta
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        aprox = [0.40 + 0.01 * k for k in range(9)]
        tremor = [0.49 if i % 4 < 2 else 0.51 for i in range(20)]
        segue = [0.49] * 3 + [0.50 + 0.02 * k for k in range(8)]
        evs = self._seq(eng, aprox + tremor + segue)
        assert [e.category for e in evs] == [FORBIDDEN_CROSSING]

    def test_cruza_e_some_atras_de_outro_carro_ainda_dispara(self):
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        ys = [0.30 + 0.02 * k for k in range(12)]     # cruza andando e some em 0,52
        evs = self._seq(eng, ys + [None] * 20)
        assert [e.category for e in evs] == [FORBIDDEN_CROSSING]
        assert evs[0].bbox is not None                # o painel usa a última caixa vista

    def test_evidencia_e_o_ultimo_quadro_em_que_foi_visto(self):
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        ys = [0.30 + 0.02 * k for k in range(12)] + [None] * 20
        evs, quadros = [], []
        for i, y in enumerate(ys):
            q = object()                                   # o motor só guarda a referência
            quadros.append(q)
            dets = [] if y is None else [{**veh(1, 0.5, y), "confidence": 0.8}]
            evs += eng.update(dets, i, i * 0.1, frame=q)
        assert len(evs) == 1
        assert evs[0].seen_frame is quadros[11] and evs[0].confidence == 0.8
        assert eng._seen_frame == {}                       # não fica guardado depois

    def test_treme_e_some_colado_na_linha_nao_dispara(self):
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        aprox = [0.40 + 0.01 * k for k in range(9)]
        evs = self._seq(eng, aprox + [0.49, 0.51, 0.49, 0.51] + [None] * 20)
        assert evs == []

    def test_para_logo_depois_da_linha_e_fica_a_vista_nao_dispara(self):
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        ys = [0.40 + 0.01 * k for k in range(11)] + [0.51] * 50   # 1% além da linha por 5 s
        assert self._seq(eng, ys) == []

    def test_reaparece_depois_de_vao_de_deteccao_dispara(self):
        # parado antes da linha, 0,4 s sem detecção e volta 5% além (arrancou): conta
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        ys = [0.40 + 0.01 * k for k in range(8)] + [0.47] * 10 + [None] * 4 + [0.52 + 0.02 * k for k in range(8)]
        assert [e.category for e in self._seq(eng, ys)] == [FORBIDDEN_CROSSING]

    def test_tremor_no_sentido_livre_nao_gasta_o_cruzamento(self):
        # trilha nasce logo após a linha, treme para trás e volta (sentido livre); depois recua e
        # cruza de verdade no sentido vigiado
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        ys = [0.52, 0.49, 0.52] + [0.52 - 0.01 * k for k in range(1, 13)] + [0.40 + 0.02 * k for k in range(10)]
        assert [e.category for e in self._seq(eng, ys)] == [FORBIDDEN_CROSSING]

    def test_trilha_antiga_que_salta_sobre_a_linha_nao_dispara(self):
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        evs = self._seq(eng, [0.47] * 15 + [0.56] * 10)   # parada 1,5 s e salta 9% num quadro
        assert evs == []

    def test_tempo_voltando_nao_trava_pendencia(self):
        eng = ZoneRuleEngine(lines=[self._linha("forbidden")])
        ys = [0.40 + 0.01 * k for k in range(11)]       # cruza no último quadro (pendente)
        self._seq(eng, ys, t0=100.0)
        self._seq(eng, [0.30] * 3, tid=2, t0=0.0)        # vídeo recomeçou
        assert eng._pending == {}

    def test_parametros_novos_tem_limite(self):
        with pytest.raises(ValueError):
            ZoneRuleParams(line_confirm_dist=1.5)
        with pytest.raises(ValueError):
            ZoneRuleParams(line_min_track_s=100)
        with pytest.raises(ValueError):
            ZoneRuleParams(line_confirm_s=3600)
