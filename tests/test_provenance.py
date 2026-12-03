import hashlib

import pytest

from napari_multi_segmenter import models
from napari_multi_segmenter.provenance import describe


def test_describe_pretrained():
    params = {"variant": "2D_versatile_fluo", "own_model": "", "prob_thresh": 0.5,
              "nms_thresh": 0.0, "pmin": 1.0, "pmax": 99.8}
    assert describe("stardist", params) == (
        "stardist:2D_versatile_fluo prob_thresh=0.5 nms_thresh=0 pmin=1 pmax=99.8"
    )


def test_describe_without_variant_is_pretrained():
    params = {"own_model": "", "diameter": 30.0, "flow_threshold": 0.4,
              "cellprob_threshold": 0.0, "stitch_threshold": 0.5}
    assert describe("cellpose4", params) == (
        "cellpose4:pretrained diameter=30 flow_threshold=0.4 cellprob_threshold=0 stitch_threshold=0.5"
    )


def test_describe_own_model_file(tmp_path):
    f = tmp_path / "cp_nuclei_v2"
    f.write_bytes(b"weights")
    params = {"own_model": str(f), "diameter": 0.0, "flow_threshold": 0.4,
              "cellprob_threshold": 0.0, "stitch_threshold": 0.5}
    text = describe("cellpose4", params)
    assert text.startswith("cellpose4:cp_nuclei_v2#" + hashlib.sha256(b"weights").hexdigest()[:12] + " ")
    assert "own_model" not in text


def _model_folder(root, weights):
    root.mkdir()
    (root / "config.json").write_text('{"n_rays": 32}')
    (root / "weights_best.h5").write_bytes(weights)
    return root


def test_describe_own_model_folder_hash_is_content_based(tmp_path):
    params = {"variant": "2D_versatile_fluo", "prob_thresh": 0.0, "nms_thresh": 0.0, "pmin": 1.0, "pmax": 99.8}
    a = describe("stardist", {**params, "own_model": str(_model_folder(tmp_path / "a" , b"w1"))})
    b = describe("stardist", {**params, "own_model": str(_model_folder(tmp_path / "b", b"w1"))})
    c = describe("stardist", {**params, "own_model": str(_model_folder(tmp_path / "c", b"w2"))})
    assert a.split("#")[1] == b.split("#")[1]
    assert a.split("#")[1] != c.split("#")[1]
    assert a.startswith("stardist:a#")


def test_prefix_names_segmenter_envs_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "ENVS", tmp_path)
    with pytest.raises(FileNotFoundError, match="SEGMENTER_ENVS"):
        models.prefix("stardist")


def test_installed_lists_only_models_with_an_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "ENVS", tmp_path)
    (tmp_path / "stardist" / ".pixi" / "envs" / "default").mkdir(parents=True)
    (tmp_path / "cellpose4" / ".pixi" / "envs" / "therock").mkdir(parents=True)
    assert models.installed() == ["cellpose4", "stardist"]


def test_installed_is_empty_without_environments(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "ENVS", tmp_path / "missing")
    assert models.installed() == []


def test_cellpose4_offers_its_built_in_models_and_records_the_choice():
    from napari_multi_segmenter.models import PARAMS, defaults

    assert PARAMS["cellpose4"]["variant"] == ["cpsam_v2", "cpsam", "cpdino", "cpdino-vitb"]
    assert describe("cellpose4", defaults("cellpose4")).startswith("cellpose4:cpsam_v2 ")
    chosen = {**defaults("cellpose4"), "variant": "cpdino"}
    assert describe("cellpose4", chosen).startswith("cellpose4:cpdino ")
