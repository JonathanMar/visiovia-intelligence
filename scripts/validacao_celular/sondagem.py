#!/usr/bin/env python3
"""Sondagem: o YOLOv8n COCO (classe 67, "cell phone") serve para celular ao volante?

Sem treino nenhum, com o MESMO caminho do verificador ao vivo (phone_live.LivePhoneChecker):
recorte do para-brisa (windshield_box do carro detectado; se a foto já é um close do para-brisa,
a imagem inteira), ampliação para 640, pessoas + celulares no recorte e phone_in_driver_hand
(motorista na metade direita, celular na mão, fora da faixa do painel).

  A) falsos positivos: imagens de para-brisa das bases de cinto (sem celular rotulado);
     também mede o quadro inteiro, para mostrar por que o recorte é necessário.
  B) acerto: fotos reais de motorista ao celular (pasta --positivas), separadas pela vista
     (externa = de fora do veículo; interna = câmera dentro do carro) em VISTAS abaixo.

Uso (a partir de vision-platform/services/inference-service):
    RTSP_URL=x python ../../../scripts/validacao_celular/sondagem.py \
        --negativas ~/Documents/codes/seatbelt-training/dataset_clean --positivas pasta/ [--n 600]
"""
import argparse, glob, json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.getcwd())
from domain.phone_rules import PhoneParams, phone_in_driver_hand, windshield_box  # noqa: E402
from infrastructure.detectors.coco_detector import COCODetector                   # noqa: E402
from infrastructure.detectors.phone_live import LivePhoneChecker                  # noqa: E402

# Wikimedia Commons, baixadas em 2026-12-10 (vista conferida a olho)
VISTAS = {
    "Cell_phone_use_while_driving.jpg": "interna", "Hand_held_phone_in_car.JPG": "interna",
    "Texting_while_Driving__March_28__2013_.jpg": "interna",
    "Texting_while_at_the_wheel__4351110509_.jpg": "interna",
    "Man_texting_while_driving.jpg": "externa", "TEXTING_WHILE_DRIVING.jpg": "externa",
    "Riding_with_calling.jpg": "externa (moto)",
}
PHONE, CAR, LIM = 67, 2, 0.25
P = PhoneParams()
det = COCODetector()
infer = LivePhoneChecker(infer=lambda c: ([], []))._load()     # mesmo modelo/pré-processo do Live


def full_scores(im):
    raw = det.session.run(None, {det.input_name: det.preprocess(im)})[0][0].T
    car = raw[:, 4 + CAR]
    k = int(car.argmax())
    box = None
    if car[k] >= 0.4:
        cx, cy, w, h = raw[k, :4] / det._scale
        H, W = im.shape[:2]
        if w * h < 0.8 * W * H:                       # carro inteiro na foto, não close do vidro
            box = [(cx - w / 2) / W, (cy - h / 2) / H, (cx + w / 2) / W, (cy + h / 2) / H]
    return float(raw[:, 4 + PHONE].max()), box


def pipeline(im):
    """(decisão do verificador, maior confiança de celular no recorte)."""
    H, W = im.shape[:2]
    full, car = full_scores(im)
    if car is not None:
        x1, y1, x2, y2 = windshield_box(car, P)
        im = im[max(0, int(y1 * H)):int(y2 * H), max(0, int(x1 * W)):int(x2 * W)]
    persons, phones = infer(np.ascontiguousarray(im))
    region = [0.0, 0.0, float(im.shape[1]), float(im.shape[0])]
    return full, phone_in_driver_hand(region, persons, phones, P), len(phones)


ap = argparse.ArgumentParser()
ap.add_argument("--negativas", required=True)
ap.add_argument("--positivas", required=True)
ap.add_argument("--n", type=int, default=600)
ap.add_argument("--saida", default="validacao/celular/sondagem.json")
a = ap.parse_args()

neg = sorted(glob.glob(os.path.join(os.path.expanduser(a.negativas), "*/images/*.jpg")))
neg = list(np.random.default_rng(0).choice(neg, min(a.n, len(neg)), replace=False))
fp_full = fp_pipe = phones_any = 0
for f in neg:
    full, hit, nph = pipeline(cv2.imread(f))
    fp_full += full >= LIM
    fp_pipe += hit
    phones_any += nph > 0
pos = []
for f in sorted(glob.glob(os.path.join(a.positivas, "*"))):
    im = cv2.imread(f)
    if im is None:
        continue
    full, hit, nph = pipeline(im)
    pos.append({"arquivo": os.path.basename(f), "vista": VISTAS.get(os.path.basename(f), "?"),
                "celular_quadro_inteiro": round(full, 3), "celulares_no_recorte": nph,
                "verificador_acusou": bool(hit)})
res = {"limiar": LIM, "metodo": "recorte do para-brisa + phone_in_driver_hand (igual ao Live)",
       "negativas": {"imagens": len(neg), "quadro_inteiro_com_celular": int(fp_full),
                     "recorte_com_algum_celular": int(phones_any),
                     "verificador_acusou": int(fp_pipe)},
       "positivas": pos}
os.makedirs(os.path.dirname(a.saida), exist_ok=True)
json.dump(res, open(a.saida, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
