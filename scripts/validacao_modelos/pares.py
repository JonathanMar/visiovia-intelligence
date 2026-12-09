"""Par mais parecido (dHash) no treino/validação para cada imagem de teste; folhas de contato por distância."""
import json, os, numpy as np, cv2, sys
from pathlib import Path
sys.path.insert(0, '.')
H = Path.home()
OUT = Path(__file__).resolve().parents[2] / 'validacao' / 'modelos'
# recompute full pair list quickly using the same dhash
from PIL import Image
def dh(p):
    a = np.asarray(Image.open(p).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())
cfgs = {"capacete": (H/"Downloads/all_datasets_helmet_detect_merged", "validacao/capacete_teste_limpo_181.txt", ["images/train","images/valid"], "images/test"),
        "cinto": (H/"Documents/codes/seatbelt-training/dataset", "validacao/cinto_v1_ineditas_57.txt", ["train/images","valid/images"], "test/images")}
REPO = H/"Documents/codes/visiovia-intelligence"
allpairs = {}
for n,(root, lst, trs, te) in cfgs.items():
    keys=[]; hs=[]
    for t in trs:
        for f in os.listdir(root/t):
            if f.lower().endswith(('.jpg','.png','.jpeg')): keys.append(root/t/f); hs.append(dh(root/t/f))
    M = np.unpackbits(np.stack(hs), axis=1)
    pairs=[]
    for f in [l for l in (REPO/lst).read_text().splitlines() if l.strip()]:
        d=(M!=np.unpackbits(dh(root/te/f))).sum(1); j=int(d.argmin()); pairs.append((int(d[j]), str(root/te/f), str(keys[j])))
    allpairs[n]=sorted(pairs)
json.dump(allpairs, open(OUT / 'pares.json','w'))
def tile(p, s=220):
    im=cv2.imread(p); h,w=im.shape[:2]; f=s/max(h,w); im=cv2.resize(im,(int(w*f),int(h*f))); c=np.full((s,s,3),255,np.uint8); c[:im.shape[0],:im.shape[1]]=im; return c
for n,pairs in allpairs.items():
    sel=[]
    for d in (0,1,2,3,4,5,6,7,8):
        sel += [p for p in pairs if p[0]==d][:1]
    rows=[np.hstack([tile(a),tile(b)]) for _,a,b in sel]
    for i,(d,_,_) in enumerate(sel): cv2.putText(rows[i],f"d={d}",(5,20),0,0.6,(0,0,255),2)
    cv2.imwrite(str(OUT / f'pares_{n}.jpg'), np.vstack(rows))
