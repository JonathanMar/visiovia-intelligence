"""Validação complementar dos modelos de capacete e cinto (ONNX em uso).

1) auditoria de quase-duplicatas (dHash) entre teste e treino/validação
2) mAP/P/R com IC 95% por bootstrap de imagens (2000 reamostragens)
3) desempenho por fonte (exportação do Roboflow)
4) robustez a degradações (resolução, desfoque, JPEG, escuro, ruído)
5) comparação pareada (bootstrap) entre versões do modelo
6) F1 x limiar de confiança na VALIDAÇÃO (justifica o limiar 0,40)
"""
import json, os, re, sys, io, time
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou
import torch

H = Path.home()
REPO = H / "Documents/codes/visiovia-intelligence"
OUT = Path(__file__).resolve().parents[2] / "validacao" / "modelos"; OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)
IOUV = np.linspace(0.5, 0.95, 10)

HEL = H / "Downloads/all_datasets_helmet_detect_merged"
SB = H / "Documents/codes/seatbelt-training/dataset"
SETS = {
    "capacete": dict(model=REPO / "models_local/helmet.onnx",
                     test=[(HEL / "images/test" / f, HEL / "labels/test" / (f[:-4] + ".txt"))
                           for f in (REPO / "validacao/capacete_teste_limpo_181.txt").read_text().splitlines() if f.strip()],
                     val=[(HEL / "images/valid" / f, HEL / "labels/valid" / (os.path.splitext(f)[0] + ".txt"))
                          for f in sorted(os.listdir(HEL / "images/valid")) if not f.endswith(".npy")],
                     train_dirs=[HEL / "images/train", HEL / "images/valid"],
                     source=lambda f: f.split("__", 1)[0],
                     names={0: "com capacete", 1: "sem capacete"}),
    "cinto": dict(model=REPO / "models_local/seatbelt.onnx",
                  test=[(SB / "test/images" / f, SB / "test/labels" / (f[:-4] + ".txt"))
                        for f in (REPO / "validacao/cinto_v1_ineditas_57.txt").read_text().splitlines() if f.strip()],
                  val=None,
                  train_dirs=[SB / "train/images", SB / "valid/images"],
                  source=lambda f: re.sub(r"\.yolov8_\d+_.*$", "", f),
                  names={0: "sem cinto", 1: "com cinto"},
                  alt=REPO / "models_local/seatbelt.opencode-retrain-2026-12-06.onnx"),
}


def read_labels(p):
    out = []
    for ln in Path(p).read_text().splitlines():
        v = ln.split()
        if not v:
            continue
        c, xs = int(v[0]), list(map(float, v[1:]))
        if len(xs) == 4:
            x, y, w, h = xs; out.append([c, x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        else:
            px, py = xs[0::2], xs[1::2]; out.append([c, min(px), min(py), max(px), max(py)])
    return np.array(out, dtype=float).reshape(-1, 5)


def dhash(path, n=8):
    im = Image.open(path).convert("L").resize((n + 1, n), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def match(pred_cls, gt_cls, iou):
    """Mesma lógica do DetectionValidator.match_predictions (Ultralytics)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct
    iou = iou * (gt_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def degrade(img, kind):
    if kind == "original":
        return img
    h, w = img.shape[:2]
    if kind.startswith("resol"):
        f = float(kind.split("_")[1]); s = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "desfoque":
        return cv2.GaussianBlur(img, (0, 0), 2.0)
    if kind == "jpeg_q20":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], 1)
    if kind == "escuro":
        return np.clip(255 * (img / 255.0) ** 2.2 * 0.8, 0, 255).astype(np.uint8)
    if kind == "ruido":
        return np.clip(img + RNG.normal(0, 15, img.shape), 0, 255).astype(np.uint8)
    raise ValueError(kind)


def per_image(model, items, kind="original"):
    res = []
    for ip, lp in items:
        img = degrade(cv2.imread(str(ip)), kind)
        h, w = img.shape[:2]
        gt = read_labels(lp)
        r = model.predict(img, conf=0.001, iou=0.7, imgsz=640, max_det=300, verbose=False)[0]
        b = r.boxes
        pb, pc, pcls = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()
        gb = gt[:, 1:] * [w, h, w, h]
        iou = box_iou(torch.tensor(gb, dtype=torch.float32), torch.tensor(pb, dtype=torch.float32)).numpy() if len(gb) and len(pb) else np.zeros((len(gb), len(pb)))
        res.append(dict(tp=match(pcls, gt[:, 0], iou), conf=pc, pcls=pcls, tcls=gt[:, 0], file=ip.name))
    return res


def metrics(res, idx=None, nc=2):
    sel = res if idx is None else [res[i] for i in idx]
    tp = np.concatenate([r["tp"] for r in sel]); conf = np.concatenate([r["conf"] for r in sel])
    pc = np.concatenate([r["pcls"] for r in sel]); tc = np.concatenate([r["tcls"] for r in sel])
    if len(tc) == 0:
        return None
    o = ap_per_class(tp, conf, pc, tc)
    p, r, ap, uc = o[2], o[3], o[5], o[6]
    out = dict(P=float(p.mean()), R=float(r.mean()), mAP50=float(ap[:, 0].mean()), mAP50_95=float(ap.mean()))
    for k, c in enumerate(uc):
        out[f"AP50_c{int(c)}"] = float(ap[k, 0])
    return out


def boot(res, B=2000, fn=metrics):
    n = len(res); vals = []
    for _ in range(B):
        m = fn(res, RNG.integers(0, n, n))
        if m:
            vals.append(m)
    keys = vals[0].keys()
    return {k: [float(np.percentile([v[k] for v in vals if k in v], 2.5)),
                float(np.percentile([v[k] for v in vals if k in v], 97.5))] for k in keys}


def f1_vs_conf(res, cls_viol):
    """F1 da classe de infração por limiar (IoU 0,5), na validação."""
    out = []
    ntrue = sum(int((r["tcls"] == cls_viol).sum()) for r in res)
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        tp = fp = 0
        for r in res:
            m = (r["conf"] >= t) & (r["pcls"] == cls_viol)
            tp += int(r["tp"][m, 0].sum()); fp += int((~r["tp"][m, 0]).sum())
        p = tp / max(1, tp + fp); rc = tp / max(1, ntrue)
        out.append(dict(conf=float(t), P=p, R=rc, F1=2 * p * rc / max(1e-9, p + rc)))
    return out


if __name__ == "__main__":
    report = {}
    for name, cfg in SETS.items():
        t0 = time.time(); rep = report[name] = {}
        print(f"\n===== {name} =====", flush=True)
        # 1) quase-duplicatas
        th = {}
        for d in cfg["train_dirs"]:
            for f in os.listdir(d):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    th[str(d / f)] = dhash(d / f)
        keys = list(th); M = np.unpackbits(np.stack([th[k] for k in keys]), axis=1)
        dups = {}
        for ip, _ in cfg["test"]:
            h = np.unpackbits(dhash(ip)); dist = (M != h).sum(1); j = int(dist.argmin())
            dups[ip.name] = (int(dist[j]), keys[j])
        near = {k: v for k, v in dups.items() if v[0] <= 5}
        rep["quase_duplicatas"] = dict(n_teste=len(cfg["test"]), n_treino_val=len(keys), limiar_hamming=5,
                                       n_quase_dup=len(near), exemplos=[[k, v[0], Path(v[1]).name] for k, v in list(near.items())[:10]],
                                       hist_dist_min={str(b): int(sum(1 for v in dups.values() if v[0] == b)) for b in range(0, 11)})
        print("quase-duplicatas (dHash<=5):", len(near), "de", len(cfg["test"]), flush=True)

        model = YOLO(str(cfg["model"]), task="detect")
        base = per_image(model, cfg["test"])
        rep["teste"] = dict(n_imagens=len(base), n_caixas={cfg["names"][c]: int(sum((r["tcls"] == c).sum() for r in base)) for c in cfg["names"]},
                            pontual=metrics(base), ic95=boot(base))
        print("teste:", rep["teste"]["pontual"], flush=True)
        keep = [i for i, r in enumerate(base) if r["file"] not in near]
        if near:
            rep["teste_sem_quase_dup"] = dict(n=len(keep), pontual=metrics(base, keep), ic95=boot([base[i] for i in keep], 1000))
        # 3) por fonte
        by = {}
        for i, r in enumerate(base):
            by.setdefault(cfg["source"](r["file"]), []).append(i)
        rep["por_fonte"] = {s: dict(n=len(ix), **(metrics(base, ix) or {})) for s, ix in sorted(by.items(), key=lambda x: -len(x[1]))}
        # 4) robustez
        rep["robustez"] = {}
        for k in ["resol_0.5", "resol_0.25", "desfoque", "jpeg_q20", "escuro", "ruido"]:
            rr = per_image(model, cfg["test"], k)
            diff = boot_pair = None
            # diferença pareada vs original
            n = len(base); ds = []
            for _ in range(1000):
                ix = RNG.integers(0, n, n); a, b = metrics(base, ix), metrics(rr, ix)
                if a and b:
                    ds.append(b["mAP50"] - a["mAP50"])
            rep["robustez"][k] = dict(pontual=metrics(rr), delta_mAP50=float(metrics(rr)["mAP50"] - metrics(base)["mAP50"]),
                                      delta_ic95=[float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))])
            print("robustez", k, round(rep["robustez"][k]["pontual"]["mAP50"], 3), flush=True)
        # 5) comparação com versão alternativa
        if cfg.get("alt"):
            alt = per_image(YOLO(str(cfg["alt"]), task="detect"), cfg["test"])
            n = len(base); ds = []
            for _ in range(2000):
                ix = RNG.integers(0, n, n); a, b = metrics(base, ix), metrics(alt, ix)
                if a and b:
                    ds.append(a["mAP50"] - b["mAP50"])
            rep["comparacao"] = dict(modelo_alt=cfg["alt"].name, alt=metrics(alt), delta_mAP50_atual_menos_alt=float(metrics(base)["mAP50"] - metrics(alt)["mAP50"]),
                                     ic95=[float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
                                     p_unilateral=float(np.mean(np.array(ds) <= 0)))
        # 6) F1 x limiar na validação
        if cfg["val"]:
            vres = per_image(model, cfg["val"])
            viol = 1  # BikesNoHelmets
            rep["f1_limiar_validacao"] = dict(n_imagens=len(vres), classe=cfg["names"][viol], curva=f1_vs_conf(vres, viol))
        rep["tempo_s"] = round(time.time() - t0)
        json.dump(report, open(OUT / "relatorio.json", "w"), ensure_ascii=False, indent=1)
    print("ok")
