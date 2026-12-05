from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib  # type: ignore[import-not-found]

import pytest
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

import rtpipeline
import rtpipeline.organize as organize
import rtpipeline.radiomics_conda as radiomics_conda
import rtpipeline.radiomics_robustness as robustness
import rtpipeline.segmentation as segmentation
from rtpipeline.custom_models import _safe_extract_network_archive
from rtpipeline.radiomics_robustness import PerturbationConfig, RobustnessConfig


ROOT = Path(__file__).resolve().parents[1]


def test_release_version_is_synchronized():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    version = project["project"]["version"]
    assert version == rtpipeline.__version__
    assert str(citation["version"]) == version
    assert str(citation["preferred-citation"]["version"]) == version
    assert f'LABEL version="{version}"' in dockerfile


DCM2NIIX_VERSION = "1.0.20260416"


def test_dcm2niix_download_is_pinned_and_checksum_verified():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert f"releases/download/v{DCM2NIIX_VERSION}/dcm2niix_lnx.zip" in dockerfile
    assert (
        "e88b40f6ebbcf9f47ebfdd7bb5f0127297cb7e8b06266a91a4642b5814031bd0"
        in dockerfile
    )
    assert "sha256sum -c -" in dockerfile
    assert f'grep -q "v{DCM2NIIX_VERSION}"' in dockerfile


def test_conda_environments_pin_the_container_dcm2niix():
    # The conda converter comes first on the container PATH, so it must be the pinned one.
    for name in ("rtpipeline.yaml", "rtpipeline-local.yaml"):
        spec = yaml.safe_load((ROOT / "envs" / name).read_text(encoding="utf-8"))
        converters = [
            item for item in spec["dependencies"]
            if isinstance(item, str) and item.split("=")[0].strip() == "dcm2niix"
        ]
        assert converters == [f"dcm2niix={DCM2NIIX_VERSION}"], name


def test_container_context_keeps_files_required_by_its_full_test_suite():
    ignored = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert "docs/" not in ignored


def test_release_docker_tag_is_synchronized_with_ci():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    reproducibility = (ROOT / "docs" / "user_guide" / "reproducibility.md").read_text(
        encoding="utf-8"
    )
    definition = (ROOT / "rtpipeline.def").read_text(encoding="utf-8")

    assert f"kstawiski/rtpipeline:{version}" in reproducibility
    assert f"kstawiski/rtpipeline:v{version}" not in reproducibility
    assert f"From: kstawiski/rtpipeline:{version}" in definition


def test_default_robustness_profile_is_complete_ntcv():
    direct = PerturbationConfig()
    parsed = RobustnessConfig.from_dict({"enabled": True}).perturbation
    configured = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))[
        "radiomics_robustness"
    ]["segmentation_perturbation"]

    for profile in (direct, parsed):
        assert profile.small_volume_changes == [-0.15, 0.0, 0.15]
        assert profile.max_translation_mm == 4.0
        assert profile.n_random_contour_realizations == 2
        assert profile.noise_levels == [0.0, 10.0, 20.0]
    assert configured["small_volume_changes"] == [-0.15, 0.0, 0.15]
    assert configured["max_translation_mm"] == 4.0
    assert configured["n_random_contour_realizations"] == 2
    assert configured["noise_levels"] == [0.0, 10.0, 20.0]


@pytest.mark.parametrize("intensity, expected", [("standard", 81), ("aggressive", 315)])
def test_ntcv_grid_has_documented_unique_count(intensity, expected, monkeypatch):
    image = sitk.GetImageFromArray(np.ones((3, 3, 3), dtype=np.float32))
    mask = sitk.GetImageFromArray(np.ones((3, 3, 3), dtype=np.uint8))
    monkeypatch.setattr(robustness, "add_noise_to_image", lambda value, _std, rng=None: value)
    monkeypatch.setattr(robustness, "translate_mask", lambda value, _translation: value)
    monkeypatch.setattr(robustness, "_validate_translated_mask", lambda *_args: None)

    contour_counter = iter(range(10_000))

    def unique_contour(value, _mm, rng=None):
        array = sitk.GetArrayFromImage(value).copy()
        array.ravel()[next(contour_counter) % array.size] = 0
        result = sitk.GetImageFromArray(array)
        result.CopyInformation(value)
        return result

    monkeypatch.setattr(robustness, "randomize_contour", unique_contour)
    monkeypatch.setattr(robustness, "volume_adapt_mask", lambda value, _tau: value)

    config = PerturbationConfig(intensity=intensity)
    masks, images = robustness.generate_ntcv_perturbations(mask, image, config, "ROI")
    assert len(masks) == expected
    assert set(masks) == set(images)
    assert robustness.expected_ntcv_perturbation_count(config) == expected


def test_standard_ntcv_is_an_unmocked_81_state_grid():
    image = sitk.GetImageFromArray(np.ones((19, 31, 31), dtype=np.float32))
    mask_array = np.zeros((19, 31, 31), dtype=np.uint8)
    mask_array[5:14, 8:23, 8:23] = 1
    mask = sitk.GetImageFromArray(mask_array)

    masks, images = robustness.generate_ntcv_perturbations(
        mask, image, PerturbationConfig(), "ROI"
    )

    assert len(masks) == 81
    assert set(masks) == set(images)


def test_ntcv_contour_and_noise_draws_are_factor_independent(monkeypatch):
    image = sitk.GetImageFromArray(np.ones((7, 9, 9), dtype=np.float32))
    mask = sitk.GetImageFromArray(np.ones((7, 9, 9), dtype=np.uint8))
    monkeypatch.setattr(robustness, "translate_mask", lambda value, _translation: value)
    monkeypatch.setattr(robustness, "_validate_translated_mask", lambda *_args: None)
    monkeypatch.setattr(robustness, "volume_adapt_mask", lambda value, _tau: value)

    contour_draws = []

    def tagged_contour(value, _mm, rng=None):
        tag = int(rng.integers(1, 2**31))
        contour_draws.append(tag)
        array = sitk.GetArrayFromImage(value).copy()
        array.ravel()[tag % array.size] = 0
        result = sitk.GetImageFromArray(array)
        result.CopyInformation(value)
        return result

    def tagged_noise(value, noise_std, rng=None):
        array = np.full(sitk.GetArrayFromImage(value).shape, noise_std, dtype=np.float32)
        result = sitk.GetImageFromArray(array)
        result.CopyInformation(value)
        return result

    monkeypatch.setattr(robustness, "randomize_contour", tagged_contour)
    monkeypatch.setattr(robustness, "add_noise_to_image", tagged_noise)

    masks, images = robustness.generate_ntcv_perturbations(
        mask, image, PerturbationConfig(), "ROI"
    )

    assert len(contour_draws) == 3 * 2
    for noise_suffix in ("", "_n10", "_n20"):
        key = f"ntcv{noise_suffix}_t0_0_4_c1_v0"
        assert np.array_equal(
            sitk.GetArrayFromImage(masks[key]),
            sitk.GetArrayFromImage(masks["ntcv_t0_0_4_c1_v0"]),
        )
    assert np.all(sitk.GetArrayFromImage(images["ntcv_n10_v0"]) == 10.0)
    assert np.all(sitk.GetArrayFromImage(images["ntcv_n20_t0_0_4_c1_v0"]) == 20.0)


def test_translation_realises_requested_physical_direction():
    array = np.zeros((17, 17, 17), dtype=np.uint8)
    array[6:11, 6:11, 6:11] = 1
    mask = sitk.GetImageFromArray(array)

    translated = robustness.translate_mask(mask, (0.0, 0.0, 4.0))
    robustness._validate_translated_mask(mask, translated, (0.0, 0.0, 4.0))

    before = np.argwhere(array > 0).mean(axis=0)
    after = np.argwhere(sitk.GetArrayFromImage(translated) > 0).mean(axis=0)
    assert after[0] - before[0] == pytest.approx(4.0)


def test_translation_fails_closed_on_boundary_clipping():
    array = np.zeros((17, 17, 17), dtype=np.uint8)
    array[0:5, 6:11, 6:11] = 1
    mask = sitk.GetImageFromArray(array)
    translated = robustness.translate_mask(mask, (0.0, 0.0, -4.0))

    with pytest.raises(RuntimeError, match="clipped"):
        robustness._validate_translated_mask(mask, translated, (0.0, 0.0, -4.0))


@pytest.mark.parametrize("tau", [-0.15, 0.15])
def test_volume_adaptation_hits_exact_rounded_target_on_anisotropic_grid(tau):
    array = np.zeros((9, 24, 24), dtype=np.uint8)
    array[2:7, 5:19, 5:19] = 1
    mask = sitk.GetImageFromArray(array)
    mask.SetSpacing((1.0, 1.0, 4.0))

    result = robustness.volume_adapt_mask(mask, tau)
    repeated = robustness.volume_adapt_mask(mask, tau)
    assert result is not None
    assert repeated is not None
    original_count = int(array.sum())
    expected_count = round(original_count * (1.0 + tau))
    assert int(sitk.GetArrayFromImage(result).sum()) == expected_count
    assert np.array_equal(
        sitk.GetArrayFromImage(result), sitk.GetArrayFromImage(repeated)
    )
    assert result.GetSpacing() == mask.GetSpacing()


def test_contour_randomization_uses_physical_distance_and_is_reproducible():
    array = np.zeros((7, 24, 24), dtype=np.uint8)
    array[2:5, 6:18, 6:18] = 1
    mask = sitk.GetImageFromArray(array)
    mask.SetSpacing((1.0, 1.0, 5.0))

    first = robustness.randomize_contour(
        mask, 2.0, rng=np.random.Generator(np.random.PCG64(7))
    )
    second = robustness.randomize_contour(
        mask, 2.0, rng=np.random.Generator(np.random.PCG64(7))
    )
    first_array = sitk.GetArrayFromImage(first)
    assert np.array_equal(first_array, sitk.GetArrayFromImage(second))
    assert not np.array_equal(first_array, array)
    # A 2 mm offset must not jump through the 5 mm slice direction.
    assert np.flatnonzero(first_array.any(axis=(1, 2))).tolist() == [2, 3, 4]


def _four_condition_config() -> RobustnessConfig:
    return RobustnessConfig(perturbation=robustness.PerturbationConfig(
        max_translation_mm=0.0, n_random_contour_realizations=0,
        small_volume_changes=[0.0], noise_levels=[0.0, 10.0, 20.0, 30.0],
    ))


def _stable_subject_frame() -> pd.DataFrame:
    rows = []
    for patient_id, value in (("P1", 1.0), ("P2", 100.0)):
        for perturbation_id in ("a", "b", "c", "d"):
            rows.append({
                "patient_id": patient_id,
                "course_id": "C1",
                "structure": "ROI",
                "segmentation_source": "manual",
                "perturbation_id": perturbation_id,
                "feature_name": "feature",
                "value": value,
            })
    return pd.DataFrame(rows)


def _publish_course_tables(
    root: Path, frame: pd.DataFrame, rob_config: RobustnessConfig, monkeypatch,
) -> list[Path]:
    """Publish the per-course tables a cohort aggregation is allowed to admit.

    Aggregation admits only run-bound, code-bound, configuration-bound and
    byte-bound course tables, so a subject frame is split into one table per
    patient/course, each under its own run identifier and each certified by the
    shipped disposition writer using the code and effective configuration in
    force now. The measured values stay the synthetic ones these tests reason
    about, and the sidecars bind no RTSTRUCT sources because these frames have
    none: this fixture certifies the aggregation binding, not source
    provenance, and it is not clinical evidence. The real publication path is
    exercised in ``tests/test_robustness_aggregation_admission.py``.
    """
    from types import SimpleNamespace
    from rtpipeline import radiomics as rm
    monkeypatch.setattr(robustness, "load_course_contract", lambda course: SimpleNamespace(
        planning_ct_dir=Path(course), planning_ct_nifti=None, planning_ct={"series_instance_uid": "1.2.3"},
    ))
    monkeypatch.setattr(rm, "_standard_rtstruct_sources", lambda *args: [])
    from rasterizer_test_utils import PINNED_RASTERIZER_ROW
    frame = frame.assign(**PINNED_RASTERIZER_ROW)
    output_name = "radiomics_robustness_ct.parquet"
    tables: list[Path] = []
    for patient_id, patient_frame in frame.groupby("patient_id", sort=True):
        for course_id, course_frame in patient_frame.groupby("course_id", sort=True):
            course_dir = root / str(patient_id) / str(course_id)
            course_dir.mkdir(parents=True)
            run_identifier = f"run-{patient_id}-{course_id}"
            table = course_dir / output_name
            course_frame.assign(run_identifier=run_identifier).to_parquet(
                table, index=False
            )
            robustness._write_robustness_source_dispositions(
                course_dir,
                run_identifier=run_identifier,
                rows=[],
                source_bindings=[],
                effective_configuration=robustness.effective_robustness_configuration(
                    rob_config, output_name=output_name
                ),
                code_identity=robustness._current_robustness_code_identity(),
                output_path=table,
                measured_output=table,
                extraction_parameters_binding=robustness._compute_extraction_parameters_binding(None),
            )
            tables.append(table)
    return tables


def test_cov_is_computed_within_subject_not_across_subjects():
    summary = robustness.summarize_feature_stability(
        _stable_subject_frame(), _four_condition_config()
    )
    assert len(summary) == 1
    assert summary.loc[0, "cov_pct"] == pytest.approx(0.0)
    assert summary.loc[0, "cov_pct_q1"] == pytest.approx(0.0)
    assert summary.loc[0, "cov_pct_q3"] == pytest.approx(0.0)
    assert summary.loc[0, "n_subjects_cov"] == 2
    assert summary.loc[0, "n_subjects_qcd"] == 2
    assert summary.loc[0, "cov_status"] == "complete"
    assert summary.loc[0, "qcd_status"] == "complete"
    assert summary.loc[0, "n_subjects_dropped"] == 0


@pytest.mark.parametrize("values", [[-4.0, -3.0, -2.0, -1.0], [-1.0, 1.0, 2.0, 3.0]])
def test_relative_dispersion_rejects_non_ratio_scale_values(values):
    array = np.asarray(values, dtype=float)
    assert np.isnan(robustness.compute_cov(array))
    assert np.isnan(robustness.compute_qcd(array))


def test_ineligible_relative_dispersion_is_not_misclassified_as_poor():
    frame = _stable_subject_frame()
    frame["value"] = -frame["value"]
    summary = robustness.summarize_feature_stability(
        frame, _four_condition_config()
    )
    assert summary.loc[0, "n_subjects_cov"] == 0
    assert summary.loc[0, "n_subjects_qcd"] == 0
    assert summary.loc[0, "cov_status"] == "not_evaluable"
    assert summary.loc[0, "qcd_status"] == "not_evaluable"
    assert summary.loc[0, "robustness_label"] == "not_evaluable"
    assert not bool(summary.loc[0, "pass_seg_perturb"])


def test_incomplete_subject_grid_fails_closed():
    frame = _stable_subject_frame()
    frame = frame[
        ~((frame["patient_id"] == "P2") & (frame["perturbation_id"] == "d"))
    ]
    with pytest.raises(ValueError, match="incomplete perturbation grid"):
        robustness.summarize_feature_stability(frame, _four_condition_config())


def test_aggregate_keeps_structure_source_rows_separate(tmp_path, monkeypatch):
    first = _stable_subject_frame()
    second = first.copy()
    second["structure"] = "OTHER_ROI"
    second["value"] = second["value"] * 10
    rob_config = _four_condition_config()
    tables = _publish_course_tables(
        tmp_path / "courses",
        pd.concat([first, second], ignore_index=True),
        rob_config, monkeypatch,
    )
    output_path = tmp_path / "summary.xlsx"

    robustness.aggregate_robustness_results(tables, output_path, rob_config)

    summary = pd.read_excel(output_path, sheet_name="global_summary")
    assert set(summary["structure"]) == {"ROI", "OTHER_ROI"}
    assert len(summary) == 2
    assert (tmp_path / "summary_raw_values.parquet").exists()


def test_aggregate_rejects_missing_course_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        robustness.aggregate_robustness_results(
            [tmp_path / "missing.parquet"],
            tmp_path / "summary.xlsx",
            _four_condition_config(),
        )


def test_aggregate_rejects_feature_missing_from_one_subject(tmp_path, monkeypatch):
    frame = _stable_subject_frame()
    extra = frame.copy()
    extra["feature_name"] = "second_feature"
    combined = pd.concat([frame, extra], ignore_index=True)
    combined = combined[
        ~(
            (combined["patient_id"] == "P2")
            & (combined["feature_name"] == "second_feature")
        )
    ]
    rob_config = _four_condition_config()
    tables = _publish_course_tables(tmp_path / "courses", combined, rob_config, monkeypatch)

    with pytest.raises(ValueError, match="inconsistent feature sets across subjects"):
        robustness.aggregate_robustness_results(
            tables,
            tmp_path / "summary.xlsx",
            rob_config,
        )


def test_incomplete_feature_extraction_fails_closed():
    frame = _stable_subject_frame().query("patient_id == 'P1'")
    with pytest.raises(RuntimeError, match="missing perturbations"):
        robustness._validate_extracted_feature_frame(
            frame,
            {"a", "b", "c", "d", "missing"},
            "manual/ROI",
        )


def test_supported_entrypoints_share_complete_standard_grid():
    web_manager = (ROOT / "webui" / "job_manager.py").read_text(encoding="utf-8")
    docker_setup = (ROOT / "setup_docker_project.sh").read_text(encoding="utf-8")
    web_template = (ROOT / "webui" / "templates" / "index.html").read_text(
        encoding="utf-8"
    )
    for text in (web_manager, docker_setup):
        assert "max_translation_mm': 4.0" in text or "max_translation_mm: 4.0" in text
        assert "[0.0, 10.0, 20.0]" in text
    assert 'id="robustness-intensity"' in web_template
    assert "Standard (81 states)" in web_template


def test_robustness_workflow_failure_is_not_converted_to_success():
    snakefile = (ROOT / "Snakefile").read_text(encoding="utf-8")
    assert "Don't fail the pipeline for robustness" not in snakefile
    assert snakefile.count("Radiomics robustness failed; see") == 2
    assert snakefile.count("upstream radiomics failed") == 2
    # A non-completing course is now excluded by evidence rather than by a
    # shell test on a sentinel's first line: the course step writes a bound
    # completion receipt only for an admitted terminal outcome, the rule fails
    # when a "successful" run leaves none, and cohort aggregation revalidates
    # every manifest course's receipt instead of scanning for sentinels.
    # Ten sentinel paths, each governed: two receipt-producing CLI
    # invocations, four upstream-refusal recorders (plain *failed* sentinel
    # with a ledger reason, never a success), and two failed-extraction
    # recorders (which revalidate the CLI-published failure receipt before
    # recording, and never overwrite it), plus two successful-stage recorders
    # that revalidate the receipt before recording its terminal outcome.
    assert snakefile.count('--sentinel "{output.sentinel}"') == 10
    assert snakefile.count("close-robustness-upstream") == 4
    assert snakefile.count("close-robustness-failed") == 2
    assert snakefile.count("close-robustness-complete") == 2
    assert snakefile.count(
        'Radiomics robustness returned success without a completion receipt'
    ) == 2
    assert 'echo "ok" > {output.sentinel}' not in snakefile
    aggregate_rule = snakefile[
        snakefile.index("rule aggregate_radiomics_robustness:") : snakefile.index(
            "rule aggregate_results:"
        )
    ]
    assert "--manifest {input.manifest}" in aggregate_rule
    assert "find " not in aggregate_rule


def test_dual_environment_contract_is_enforced_in_packaging_and_receipt():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "radiomics" not in project["project"]["optional-dependencies"]
    assert "dcmseg" not in project["project"]["optional-dependencies"]
    assert "numpy>=1.23,<3" in project["project"]["dependencies"]
    main_env = yaml.safe_load(
        (ROOT / "envs" / "rtpipeline-local.yaml").read_text(encoding="utf-8")
    )
    assert "numpy>=2.0,<3" in main_env["dependencies"]
    installer = (ROOT / "scripts" / "install_local.sh").read_text(encoding="utf-8")
    assert installer.count("python -m pip freeze --all") == 2
    assert installer.count("python -m pip inspect --local") == 2
    assert "python -m pip uninstall \\" in installer
    assert "--yes rtpipeline" in installer
    assert '--no-deps --editable "$PROJECT_DIR"' not in installer
    assert installer.count('PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"') == 3
    assert "env update --yes" in installer
    assert "--prune" in installer


def test_public_docs_do_not_overclaim_or_mix_roi_sources():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docs_index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    case_study = (ROOT / "docs" / "case_studies" / "index.md").read_text(
        encoding="utf-8"
    )
    reproducibility = (ROOT / "docs" / "user_guide" / "reproducibility.md").read_text(
        encoding="utf-8"
    )
    release_notes = (ROOT / "docs" / "release_notes.md").read_text(encoding="utf-8")
    public_federation_docs = (
        readme,
        docs_index,
        case_study,
        reproducibility,
        release_notes,
    )

    assert "IBSI-compliant" not in readme
    assert "inspired by but not identical" in readme
    assert "radiomics_robustness_ct\n" not in case_study
    assert 'features["roi_original_name"] == "GTV_primary"' in case_study
    assert 'features["segmentation_source"] == "Custom"' in case_study
    assert "[cite]" not in case_study
    for document in public_federation_docs:
        assert "distributed aggregate radiomics reliability analysis" in document.lower()
        assert "secure aggregation" in document
        assert "outcome federation" in document
    assert release_notes.startswith("# Release notes\n\n## Unreleased\n")


def test_citation_version_tracks_pyproject_and_does_not_overclaim_a_release():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))

    assert citation["version"] == version
    assert citation["preferred-citation"]["version"] == version

    # The citation must never imply a published release while none exists.
    # Until a public tag and archived DOI are in place, it must send the reader
    # to an immutable commit or container digest instead.
    message = citation["message"]
    assert version in message
    assert "immutable git commit or container digest" in message
    assert "published release" in message or "unreleased release candidate" in message


def test_related_series_metadata_helper_is_available_from_organize(tmp_path, monkeypatch):
    paths = [tmp_path / "one.dcm", tmp_path / "two.dcm"]
    for path in paths:
        path.touch()
    datasets = {
        "one.dcm": SimpleNamespace(
            StudyInstanceUID="1.2.3",
            SeriesInstanceUID="4.5.6",
            SOPInstanceUID="7.8.1",
            Modality="MR",
        ),
        "two.dcm": SimpleNamespace(
            StudyInstanceUID="1.2.3",
            SeriesInstanceUID="4.5.6",
            SOPInstanceUID="7.8.2",
            Modality="MR",
        ),
    }
    monkeypatch.setattr(
        segmentation.pydicom,
        "dcmread",
        lambda path, stop_before_pixels=True: datasets[Path(path).name],
    )

    metadata = organize._collect_series_metadata(tmp_path)
    assert metadata["study_instance_uid"] == "1.2.3"
    assert metadata["series_instance_uid"] == "4.5.6"
    assert metadata["modality"] == "MR"
    assert metadata["instance_count"] == 2
    expected = hashlib.sha256("7.8.17.8.2".encode()).hexdigest()
    assert metadata["sop_hash"] == expected


def test_model_archive_validation_is_fail_closed(tmp_path):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("valid/model.bin", b"weights")
        archive.writestr("../escape.bin", b"escape")
    payload.seek(0)

    destination = tmp_path / "weights"
    with zipfile.ZipFile(payload) as archive, pytest.raises(ValueError, match="Unsafe"):
        _safe_extract_network_archive(archive, destination)

    assert not (destination / "valid" / "model.bin").exists()
    assert not (tmp_path / "escape.bin").exists()


def test_model_archive_extracts_valid_members(tmp_path):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("Dataset001/model.bin", b"weights")
    payload.seek(0)

    with zipfile.ZipFile(payload) as archive:
        _safe_extract_network_archive(archive, tmp_path / "weights")
    assert (tmp_path / "weights" / "Dataset001" / "model.bin").read_bytes() == b"weights"


def test_model_archive_rejects_file_directory_collision_before_writing(tmp_path):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("Dataset001", b"not a directory")
        archive.writestr("Dataset001/model.bin", b"weights")
    payload.seek(0)

    destination = tmp_path / "weights"
    with zipfile.ZipFile(payload) as archive, pytest.raises(ValueError, match="collision"):
        _safe_extract_network_archive(archive, destination)
    assert not (destination / "Dataset001").exists()


def test_conda_resolver_accepts_micromamba(monkeypatch):
    monkeypatch.delenv("RTPIPELINE_CONDA_EXE", raising=False)
    monkeypatch.setattr(
        radiomics_conda.shutil,
        "which",
        lambda name: "/opt/micromamba" if name == "micromamba" else None,
    )
    assert radiomics_conda._conda_executable() == "/opt/micromamba"


@pytest.mark.parametrize(
    "command",
    [
        ["bash", "scripts/install_local.sh", "--plan", "--device", "cpu"],
        ["bash", "scripts/install_local.sh", "--help"],
        ["bash", "scripts/run_local.sh", "--help"],
    ],
)
def test_local_scripts_have_non_mutating_entrypoints(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_docker_runner_preserves_paths_with_spaces(tmp_path):
    input_dir = tmp_path / "input dicom"
    output_dir = tmp_path / "output results"
    log_dir = tmp_path / "pipeline logs"
    input_dir.mkdir()
    env = os.environ.copy()
    env["RTPIPELINE_LOG_DIR"] = str(log_dir)

    result = subprocess.run(
        [
            "bash",
            "run_rtpipeline.sh",
            "--dry-run",
            "--cpu-only",
            "--cores",
            "2",
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert f"{input_dir!s}".replace(" ", "\\ ") + ":/data/input:ro" in result.stdout
    assert f"{output_dir!s}".replace(" ", "\\ ") + ":/data/output:rw" in result.stdout
    assert f"{log_dir!s}".replace(" ", "\\ ") + ":/data/logs:rw" in result.stdout


def _init_boundary_fixture_repo(root: Path) -> None:
    """Create a minimal git repo that the public-boundary guard can inspect."""
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=root, check=True)
    (root / "README.md").write_text("public\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)


def _assert_git_hides(root: Path, relative: str) -> None:
    """Prove the .gitignore entry really blinds git to ``relative``.

    Without this the "finding persists" assertions below would be vacuous: they
    only mean something once git itself has stopped reporting the private file.
    """
    ignored = subprocess.run(
        ["git", "check-ignore", "--quiet", "--", relative], cwd=root, check=False
    )
    assert ignored.returncode == 0, f"{relative} should now be ignored by git"
    listed = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert relative not in listed.stdout.splitlines(), (
        "git's ignore-aware enumeration should no longer see the private file"
    )


def _load_boundary_checker():
    spec = importlib.util.spec_from_file_location(
        "_check_public_boundary", ROOT / "scripts" / "check_public_boundary.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_boundary_guard_detects_private_file_hidden_by_exclude(tmp_path):
    """A private manuscript file hidden by .gitignore/.git/info/exclude must fail.

    Regression: the guard only scanned `git ls-files --exclude-standard` output,
    so an ignored VERSION.md carrying manuscript identity and a private
    DICOMRT-datasets path passed the check while sitting in the public checkout.
    """
    checker = _load_boundary_checker()
    repo = tmp_path / "public"
    repo.mkdir()
    _init_boundary_fixture_repo(repo)

    assert checker.check(repo) == [], "clean fixture must pass"

    # Build the markers by concatenation so this test file does not itself trip
    # the very scan it exercises (the guard uses the same technique).
    heading = "Manuscript " + "Workspace Identity"
    private_path = "/umed-projekty/DICOMRT-" + "datasets/rtpipeline_" + "manuscript_x/y.md"
    private = repo / "VERSION.md"
    private.write_text(
        f"# {heading}\n\n- Source: {private_path}\n",
        encoding="utf-8",
    )
    (repo / ".git" / "info").mkdir(parents=True, exist_ok=True)
    (repo / ".git" / "info" / "exclude").write_text("VERSION.md\n", encoding="utf-8")

    # The file is invisible to the ignore-aware enumeration the guard used to rely on.
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert "VERSION.md" not in listed

    failures = checker.check(repo)
    assert any("VERSION.md" in failure for failure in failures), failures


def test_boundary_guard_detects_committable_review_artifacts(tmp_path):
    """An agent review directory holding manuscript prose must not be committable.

    Regression: `independent_reviews/` sat untracked and unignored in the public
    checkout with an 80 KB copy of the private manuscript inside it, squarely in
    the path of `git add -A`, and the guard reported success. The content scan
    could not catch it because manuscript prose carries none of the marker
    strings, so the rule has to be structural.

    .gitignore must NOT silence the finding. Ignoring the directory removes none
    of the private bytes from the public checkout; it only hides them from every
    ignore-aware enumeration, which is precisely the failure mode this guard
    exists to defeat.
    """
    checker = _load_boundary_checker()
    repo = tmp_path / "public"
    repo.mkdir()
    _init_boundary_fixture_repo(repo)

    reviews = repo / "independent_reviews" / "20260806T153114Z_run"
    reviews.mkdir(parents=True)
    artifact = reviews / "journal_submission_package.md"
    artifact.write_text(
        "# Abstract\n\nTo test whether CT radiomics added discrimination.\n",
        encoding="utf-8",
    )
    relative = artifact.relative_to(repo).as_posix()

    failures = checker.check(repo)
    assert any("independent_reviews" in failure for failure in failures), failures
    assert any(relative in failure for failure in failures), failures

    (repo / ".gitignore").write_text("independent_reviews/\n", encoding="utf-8")
    _assert_git_hides(repo, relative)

    ignored_failures = checker.check(repo)
    assert any(
        "regardless of ignore state" in failure and relative in failure
        for failure in ignored_failures
    ), f"ignoring the directory must NOT clear the finding: {ignored_failures}"
    assert artifact.is_file(), "the private bytes are still in the public checkout"


def test_boundary_guard_detects_committable_tmp_review_scratch(tmp_path):
    """Marker-free review prose under top-level tmp must not be committable.

    As above, ignoring the scratch root must not clear the finding: `/tmp/` in
    .gitignore hides the prose from git without deleting it from the checkout.
    """
    checker = _load_boundary_checker()
    repo = tmp_path / "public"
    repo.mkdir()
    _init_boundary_fixture_repo(repo)

    manuscript = repo / "tmp" / "review" / "manuscript.md"
    manuscript.parent.mkdir(parents=True)
    manuscript.write_text(
        "# Methods\n\nCohort-level reliability estimates were combined.\n",
        encoding="utf-8",
    )
    relative = manuscript.relative_to(repo).as_posix()

    failures = checker.check(repo)
    assert any("tmp" in failure for failure in failures), failures
    assert any(relative in failure for failure in failures), failures

    (repo / ".gitignore").write_text("/tmp/\n", encoding="utf-8")
    _assert_git_hides(repo, relative)

    ignored_failures = checker.check(repo)
    assert any(
        "regardless of ignore state" in failure and relative in failure
        for failure in ignored_failures
    ), f"ignoring the scratch root must NOT clear the finding: {ignored_failures}"
    assert manuscript.is_file(), "the private bytes are still in the public checkout"


def test_boundary_guard_ignores_large_binary_blobs(tmp_path):
    """Negative control: the ignored-file sweep must not choke on big binaries."""
    checker = _load_boundary_checker()
    repo = tmp_path / "public"
    repo.mkdir()
    _init_boundary_fixture_repo(repo)

    (repo / "core").write_bytes(b"\x00\xff" * (3 * 1024 * 1024))
    (repo / ".gitignore").write_text("core\n", encoding="utf-8")

    assert checker.check(repo) == []
