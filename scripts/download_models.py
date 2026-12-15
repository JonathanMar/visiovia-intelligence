#!/usr/bin/env python3
"""
Baixa os modelos ONNX do VisioVia para models_local/ e confere o SHA-256 de cada um.

Funciona igual no Linux, no macOS e no Windows (só biblioteca padrão do Python):

    python scripts/download_models.py              # obrigatórios + opcionais
    python scripts/download_models.py --required   # só os obrigatórios (COCO, capacete, cinto)
    python scripts/download_models.py --check      # só confere o que já está na pasta

A lista, os endereços e os hashes ficam em models_local/manifest.json. Um arquivo que já
existe com o hash certo não é baixado de novo; um com hash errado é substituído.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models_local"
MANIFEST = MODELS_DIR / "manifest.json"
CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def is_ok(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"] and sha256_of(path) == entry["sha256"]


def _progress(name: str, done: int, total: int) -> None:
    if not sys.stdout.isatty():
        return
    pct = 100 * done / total if total else 0
    sys.stdout.write(f"\r  {name}: {done / 1e6:6.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)")
    sys.stdout.flush()


def download(url: str, dest: Path, entry: dict, retries: int = 3) -> None:
    """Baixa para um arquivo temporário na mesma pasta e só renomeia se o hash bater."""
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
        tmp = Path(tmp_name)
        out = os.fdopen(fd, "wb")          # aberto já: no Windows o arquivo aberto não pode ser apagado
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "visiovia-download-models"})
            with urllib.request.urlopen(req, timeout=60) as resp, out:
                total = int(resp.headers.get("Content-Length") or entry["size"])
                done = 0
                for block in iter(lambda: resp.read(CHUNK), b""):
                    out.write(block)
                    done += len(block)
                    if done > entry["size"]:      # servidor mandando mais que o esperado: não enche o disco
                        raise ValueError(f"recebido mais que os {entry['size']} bytes do manifest")
                    _progress(dest.name, done, total)
            if sys.stdout.isatty():
                print()
            got = sha256_of(tmp)
            if got != entry["sha256"]:
                raise ValueError(f"SHA-256 diferente do manifest (baixado {got[:12]}…, esperado {entry['sha256'][:12]}…)")
            os.replace(tmp, dest)
            return
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            last = e
            print(f"  tentativa {attempt}/{retries} falhou: {e}")
            time.sleep(2 * attempt)
        finally:
            out.close()
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"não foi possível baixar {dest.name}: {last}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--required", action="store_true", help="baixa só os modelos obrigatórios")
    ap.add_argument("--check", action="store_true", help="só confere os arquivos, sem baixar")
    ap.add_argument("--dest", type=Path, default=MODELS_DIR, help="pasta de destino (padrão: models_local/)")
    args = ap.parse_args(argv)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    args.dest.mkdir(parents=True, exist_ok=True)
    missing_required = []
    for entry in manifest["models"]:
        if args.required and not entry["required"]:
            continue
        path = args.dest / entry["file"]
        tag = "obrigatório" if entry["required"] else "opcional"
        if is_ok(path, entry):
            print(f"[ok]      {entry['file']} ({tag})")
            continue
        if args.check:
            print(f"[falta]   {entry['file']} ({tag}){' — hash diferente' if path.exists() else ''}")
            if entry["required"]:
                missing_required.append(entry["file"])
            continue
        print(f"[baixando] {entry['file']} ({tag}, {entry['size'] / 1e6:.1f} MB) — {entry['description']}")
        urls = [manifest["base_url"] + entry["file"]] + ([entry["mirror"]] if entry.get("mirror") else [])
        for i, url in enumerate(urls):
            try:
                download(url, path, entry)
                print(f"[ok]      {entry['file']}")
                break
            except RuntimeError as e:
                print(f"  {e}")
                if i == len(urls) - 1:
                    if entry["required"]:
                        missing_required.append(entry["file"])
                    else:
                        print(f"  {entry['file']} é opcional: o serviço funciona sem ele.")
    if missing_required:
        print("\nFaltam modelos obrigatórios: " + ", ".join(missing_required))
        print("Baixe à mão de " + manifest["base_url"] + " e coloque em " + str(args.dest))
        return 1
    print("\nModelos prontos em " + str(args.dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
