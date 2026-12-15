"""scripts/download_models.py: hash conferido, espelho, limite de tamanho e --check (servidor HTTP local)."""

import hashlib
import importlib.util
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "download_models.py"


@pytest.fixture
def dm(monkeypatch):
    spec = importlib.util.spec_from_file_location("download_models", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "srv"
    root.mkdir()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(root)))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()
    httpd.server_close()


def _manifest(tmp_path, base_url, entries):
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"base_url": base_url, "models": entries}), encoding="utf-8")
    return p


def _entry(name, data, required=True, mirror=None):
    e = {"file": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
         "required": required, "description": "teste"}
    if mirror:
        e["mirror"] = mirror
    return e


def test_baixa_e_confere_hash(dm, server, tmp_path, monkeypatch):
    root, url = server
    data = b"modelo-onnx" * 1000
    (root / "a.onnx").write_bytes(data)
    monkeypatch.setattr(dm, "MANIFEST", _manifest(tmp_path, url, [_entry("a.onnx", data)]))
    dest = tmp_path / "models"
    dest.mkdir()
    assert dm.main(["--dest", str(dest)]) == 0
    assert (dest / "a.onnx").read_bytes() == data
    assert dm.main(["--dest", str(dest), "--check"]) == 0
    assert not list(dest.glob("*.part"))


def test_hash_errado_nao_fica_na_pasta(dm, server, tmp_path, monkeypatch):
    root, url = server
    (root / "a.onnx").write_bytes(b"x" * 10)
    entry = _entry("a.onnx", b"y" * 10)          # mesmo tamanho, conteúdo diferente
    monkeypatch.setattr(dm, "MANIFEST", _manifest(tmp_path, url, [entry]))
    dest = tmp_path / "models"
    dest.mkdir()
    assert dm.main(["--dest", str(dest)]) == 1
    assert list(dest.iterdir()) == []


def test_mais_bytes_que_o_manifest_aborta(dm, server, tmp_path, monkeypatch):
    root, url = server
    (root / "a.onnx").write_bytes(b"z" * 5000)
    entry = _entry("a.onnx", b"z" * 100)
    monkeypatch.setattr(dm, "MANIFEST", _manifest(tmp_path, url, [entry]))
    dest = tmp_path / "models"
    dest.mkdir()
    with pytest.raises(RuntimeError, match="não foi possível"):
        dm.download(url + "a.onnx", dest / "a.onnx", entry, retries=1)
    assert list(dest.iterdir()) == []


def test_usa_espelho_quando_o_principal_falta(dm, server, tmp_path, monkeypatch):
    root, url = server
    data = b"capacete" * 50
    (root / "espelho").mkdir()
    (root / "espelho" / "h.onnx").write_bytes(data)
    entry = _entry("h.onnx", data, mirror=url + "espelho/h.onnx")
    monkeypatch.setattr(dm, "MANIFEST", _manifest(tmp_path, url + "nao-existe/", [entry]))
    dest = tmp_path / "models"
    dest.mkdir()
    assert dm.main(["--dest", str(dest)]) == 0
    assert (dest / "h.onnx").read_bytes() == data


def test_opcional_ausente_nao_falha(dm, server, tmp_path, monkeypatch):
    _, url = server
    monkeypatch.setattr(dm, "MANIFEST", _manifest(tmp_path, url, [_entry("o.onnx", b"o", required=False)]))
    dest = tmp_path / "models"
    dest.mkdir()
    assert dm.main(["--dest", str(dest)]) == 0
    assert dm.main(["--dest", str(dest), "--check"]) == 0


def test_manifest_do_repositorio_e_valido(dm):
    m = json.loads(dm.MANIFEST.read_text(encoding="utf-8"))
    assert m["base_url"].startswith("https://github.com/")
    for e in m["models"]:
        assert len(e["sha256"]) == 64 and e["size"] > 0 and e["file"].endswith(".onnx")
    assert {e["file"] for e in m["models"] if e["required"]} >= {"yolov8n.onnx", "helmet.onnx", "seatbelt.onnx"}
