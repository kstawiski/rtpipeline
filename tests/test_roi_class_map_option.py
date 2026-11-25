"""The workflow binds the CT ROI class map named by ``radiomics.roi_class_map_file``."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from rtpipeline import radiomics_ct_contract as contract
from rtpipeline.config_dependencies import (
    configured_roi_class_map_path,
    materialize_stage_dependency,
    radiomics_parameter_manifest,
)

PACKAGE_DIR = Path(contract.__file__).parent
ROOT = PACKAGE_DIR.parent
PACKAGED = PACKAGE_DIR / "roi_class_map_v1.yaml"


def _governed_map(tmp_path: Path) -> Path:
    """A valid map that differs from the packaged one in version and in one name's class."""
    data = yaml.safe_load(PACKAGED.read_text(encoding="utf-8"))
    governed = copy.deepcopy(data)
    governed["map_version"] = "study-governed-map-v1"
    governed["manual_custom_crosswalk"]["Naciek testowy"] = {
        "roi_class": "target", "adjudication_status": "approved_computation_only"}
    path = tmp_path / "governed_map.yaml"
    path.write_text(yaml.safe_dump(governed, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _manifest(map_path: Path) -> dict:
    return radiomics_parameter_manifest(
        ct_params=PACKAGE_DIR / "radiomics_params.yaml",
        mr_params=PACKAGE_DIR / "radiomics_params_mr.yaml",
        roi_class_map=map_path,
        pet_params={"fdg": PACKAGE_DIR / "radiomics_params_pet_fdg.yaml",
                    "psma": PACKAGE_DIR / "radiomics_params_pet_psma.yaml"},
    )


@pytest.mark.parametrize("config", [None, {}, {"roi_class_map_file": None}, {"roi_class_map_file": ""}])
def test_without_the_key_the_packaged_map_is_bound(config):
    assert configured_roi_class_map_path(ROOT, config) == PACKAGED


def test_absolute_and_relative_paths_resolve(tmp_path):
    governed = _governed_map(tmp_path)
    assert configured_roi_class_map_path(ROOT, {"roi_class_map_file": str(governed)}) == governed.resolve()
    (tmp_path / "maps").mkdir()
    relative = tmp_path / "maps" / "m.yaml"
    relative.write_bytes(governed.read_bytes())
    assert configured_roi_class_map_path(tmp_path, {"roi_class_map_file": "maps/m.yaml"}) == relative.resolve()


def test_missing_configured_map_is_an_error_and_never_the_packaged_map(tmp_path):
    with pytest.raises(FileNotFoundError):
        configured_roi_class_map_path(ROOT, {"roi_class_map_file": str(tmp_path / "absent.yaml")})
    with pytest.raises(ValueError):
        configured_roi_class_map_path(ROOT, {"roi_class_map_file": 7})


def test_governed_map_reaches_the_stages_through_the_dependency(tmp_path, monkeypatch):
    governed = _governed_map(tmp_path)
    packaged_manifest, governed_manifest = _manifest(PACKAGED), _manifest(governed)
    packaged_identity = packaged_manifest["ct"]["roi_class_map"]
    governed_identity = governed_manifest["ct"]["roi_class_map"]
    assert governed_identity["version"] == "study-governed-map-v1"
    assert governed_identity["sha256"] != packaged_identity["sha256"]
    assert contract.classify_ct_roi("Manual", "Naciek testowy", map_path=governed).roi_class == "target"
    assert contract.classify_ct_roi("Manual", "Naciek testowy").roi_class != "target"

    dependency = materialize_stage_dependency(
        tmp_path / "dependencies", "radiomics",
        {"settings": {}, "parameter_provenance": governed_manifest}, source_paths=[governed])
    monkeypatch.setenv("RTPIPELINE_RADIOMICS_CONFIG_DEPENDENCY", str(dependency))
    contract._load_roi_class_map.cache_clear()
    try:
        data, digest = contract.load_roi_class_map()
        assert data["map_version"] == "study-governed-map-v1"
        assert digest == governed_identity["sha256"]
        assert contract.roi_class_map_identity() == ("study-governed-map-v1", governed_identity["sha256"])
        canonical = json.dumps(yaml.safe_load(governed.read_text(encoding="utf-8")), sort_keys=True,
                               separators=(",", ":"), ensure_ascii=False)
        assert digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    finally:
        contract._load_roi_class_map.cache_clear()

    monkeypatch.delenv("RTPIPELINE_RADIOMICS_CONFIG_DEPENDENCY")
    try:
        assert contract.roi_class_map_identity()[1] == packaged_identity["sha256"]
    finally:
        contract._load_roi_class_map.cache_clear()


def test_a_map_with_a_stale_vocabulary_hash_is_refused(tmp_path):
    governed = _governed_map(tmp_path)
    data = yaml.safe_load(governed.read_text(encoding="utf-8"))
    data["totalsegmentator"]["canonical_names_hash"] = "0" * 64
    governed.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError):
        _manifest(governed)


def test_workflow_takes_the_map_from_the_configuration_and_does_not_bind_its_path():
    snakefile = (ROOT / "Snakefile").read_text(encoding="utf-8")
    assert "_roi_class_map_path = configured_roi_class_map_path(ROOT_DIR, RADIOMICS_CONFIG)" in snakefile
    assert 'ROOT_DIR / "rtpipeline" / "roi_class_map_v1.yaml"' not in snakefile
    ignored = snakefile.split("_radiomics_scientific_config = {", 1)[1].split("),", 1)[0]
    assert '"roi_class_map_file"' in ignored


def _edited_map(tmp_path, edit):
    data = yaml.safe_load(PACKAGED.read_text(encoding="utf-8"))
    edit(data)
    path = tmp_path / "edited_map.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def test_a_map_declaring_a_window_the_release_does_not_apply_is_refused(tmp_path):
    def widen(data):
        windowed = [name for name, entry in data["classes"].items()
                    if isinstance(entry, dict) and entry.get("primary_resegment_range_hu")]
        assert windowed
        low, high = data["classes"][windowed[0]]["primary_resegment_range_hu"]
        data["classes"][windowed[0]]["primary_resegment_range_hu"] = [low, high - 350]
    with pytest.raises(ValueError, match="does not apply"):
        _manifest(_edited_map(tmp_path, widen))


def test_a_map_whose_crosswalk_is_not_a_mapping_is_refused(tmp_path):
    def empty_list(data):
        data["manual_custom_crosswalk"] = []
    with pytest.raises(ValueError, match="must be a mapping"):
        _manifest(_edited_map(tmp_path, empty_list))


def test_the_packaged_map_passes_the_load_checks():
    data, _ = contract.load_roi_class_map(str(PACKAGED))
    assert data["map_version"]


def test_standalone_radiomics_stage_with_a_governed_map_is_refused(tmp_path, monkeypatch):
    from rtpipeline import cli

    governed = _governed_map(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"radiomics": {"roi_class_map_file": str(governed)}}), encoding="utf-8")
    (tmp_path / "in").mkdir()
    monkeypatch.setenv("RTPIPELINE_CONFIGFILE", str(config))
    monkeypatch.delenv("RTPIPELINE_RADIOMICS_CONFIG_DEPENDENCY", raising=False)
    argv = ["--dicom-root", str(tmp_path / "in"), "--outdir", str(tmp_path / "out"),
            "--logs", str(tmp_path / "logs"), "--stage", "radiomics"]
    with pytest.raises((cli.ConfigValidationError, SystemExit)) as caught:
        cli.main(argv)
    assert "roi_class_map_file" in str(caught.value) or isinstance(caught.value, SystemExit)


def test_time_limits_are_workflow_settings_outside_the_bound_configuration():
    snakefile = (ROOT / "Snakefile").read_text(encoding="utf-8")
    assert 'RADIOMICS_TASK_TIMEOUT = _coerce_positive_int(RADIOMICS_CONFIG.get("task_timeout"))' in snakefile
    assert '--radiomics-task-timeout {RADIOMICS_TASK_TIMEOUT}' in snakefile
    assert 'SEG_TIMEOUT = _coerce_positive_int(SEG_CONFIG.get("timeout"))' in snakefile
    assert '--totalseg-timeout {SEG_TIMEOUT}' in snakefile
    radiomics_ignored = snakefile.split("_radiomics_scientific_config = {", 1)[1].split("),", 1)[0]
    assert '"task_timeout"' in radiomics_ignored
    segmentation_ignored = snakefile.split('SEGMENTATION_CONFIG_DEPENDENCY = _dependency_path(', 1)[1].split("),", 1)[0]
    assert '"timeout"' in segmentation_ignored
