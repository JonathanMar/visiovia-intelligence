"""Análise de sensibilidade ao vazamento: métricas excluindo imagens de teste parecidas com o treino.

Rode depois de avaliar.py e pares.py.
"""
import json, numpy as np
from pathlib import Path
from ultralytics import YOLO
import avaliar as A
pares = json.load(open(A.OUT / 'pares.json'))
out = {}
for name, cfg in A.SETS.items():
    dist = {Path(t).name: d for d, t, _ in pares[name]}
    res = A.per_image(YOLO(str(cfg["model"]), task="detect"), cfg["test"])
    out[name] = {}
    for k in (-1, 0, 2, 5, 8):
        ix = [i for i, r in enumerate(res) if dist[r["file"]] > k]
        m = A.metrics(res, ix); ci = A.boot([res[i] for i in ix], 1000)
        out[name][f"dist>{k}"] = dict(n=len(ix), mAP50=m["mAP50"], mAP50_ic=ci["mAP50"], mAP50_95=m["mAP50_95"],
                                      P=m["P"], R=m["R"])
        print(name, k, len(ix), round(m["mAP50"], 3), [round(x, 3) for x in ci["mAP50"]], flush=True)
json.dump(out, open(A.OUT / 'sensibilidade.json', 'w'), indent=1)
