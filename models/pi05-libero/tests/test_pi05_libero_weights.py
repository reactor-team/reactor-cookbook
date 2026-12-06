import json
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

import prepare_weights
from pi05_libero_assets import resolve_assets

WORKSPACE = Path(__file__).resolve().parents[1]
CONFIG = WORKSPACE / "pi05_libero.yaml"


def test_prepared_weights_resolve_offline(tmp_path, monkeypatch):
    source = tmp_path / "openpi"
    git_directory = source / ".git"
    git_directory.mkdir(parents=True)
    revision = yaml.safe_load(CONFIG.read_text())["openpi_revision"]
    (git_directory / "HEAD").write_text(revision)
    monkeypatch.setenv("PI05_OPENPI_ROOT", str(source))
    monkeypatch.setenv("PI05_OPENPI_PYTHON", sys.executable)

    inventory_path = tmp_path / "weight_set.json"
    inventory = json.loads(prepare_weights.WEIGHT_SET.read_text())
    assert inventory
    generations = set()
    for item in inventory.values():
        assert item["generation"].isdigit()
        generations.add(item["generation"])
        item["size"] = 1
    inventory_path.write_text(json.dumps(inventory))
    monkeypatch.setattr(prepare_weights, "WEIGHT_SET", inventory_path)
    requests = []

    def download(url, **_kwargs):
        query = parse_qs(urlsplit(url).query)
        assert query["alt"] == ["media"]
        assert query["generation"][0] in generations
        requests.append(url)
        return BytesIO(b"x")

    monkeypatch.setattr(prepare_weights, "urlopen", download)
    weights = tmp_path / "weights"
    prepare_weights.prepare(weights)
    prepare_weights.prepare(weights)
    assert len(requests) == len(inventory)
    resolved = resolve_assets(CONFIG, weights)
    assert resolved.checkpoint == weights / "pi05_libero"
    assert resolved.tokenizer == weights / "paligemma_tokenizer.model"

    resolved.tokenizer.unlink()
    with pytest.raises(
        FileNotFoundError, match="paligemma_tokenizer.model.*prepare_weights.py"
    ):
        resolve_assets(CONFIG, weights)
    assert len(requests) == len(inventory)
    assert not resolved.tokenizer.exists()

    prepare_weights.prepare(weights)
    (git_directory / "HEAD").write_text("a" * 40)
    with pytest.raises(FileNotFoundError, match="Rebuild with reactor build"):
        resolve_assets(CONFIG, weights)


def test_manifest_matches_the_offline_port():
    manifest = yaml.safe_load((WORKSPACE / "reactor.yaml").read_text())
    config = yaml.safe_load(CONFIG.read_text())
    assert manifest["runtime"]["weights_path"] == "./weights"
    assert manifest["build"]["runtime_env"]["HF_HUB_OFFLINE"] == "1"
    assert config["openpi_revision"] in " ".join(manifest["build"]["run"])
