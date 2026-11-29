from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from rtpipeline.config_dependencies import (
    advance_dependency_past_unbound_outputs,
    configured_roi_class_map_path,
    content_sha256,
    file_content_or_absent,
    materialize_stage_dependency,
    radiomics_parameter_manifest,
    adopt_legacy_snakemake_inputs,
    semantic_yaml_or_absent,
)
from rtpipeline.stage_completion import validate_stage_completion_sentinel

configfile: "config.yaml"

ROOT_DIR = Path.cwd()

CPU_COUNT = os.cpu_count() or 2
try:
    _workflow_cores = getattr(workflow, "cores", None)
except NameError:
    _workflow_cores = None
if _workflow_cores in (None, "all"):
    WORKFLOW_CORES = CPU_COUNT
else:
    try:
        WORKFLOW_CORES = int(_workflow_cores)
    except Exception:
        WORKFLOW_CORES = CPU_COUNT
WORKFLOW_CORES = max(1, min(WORKFLOW_CORES, CPU_COUNT))
def _coerce_positive_int(value):
    if value in (None, "", "auto"):
        return None
    try:
        ivalue = int(value)
    except (TypeError, ValueError):
        return None
    return ivalue if ivalue > 0 else None

def _ensure_writable_dir(candidate: Path) -> Path:
    """Ensure a configured destination exists and is writable, failing closed.

    A unique temporary probe file (``tempfile.mkstemp``) verifies writability,
    so pre-existing user files — including a file named ``.write_test`` — are
    never overwritten or deleted. Any failure aborts startup with the original
    error preserved instead of silently redirecting output to a fallback
    directory.
    """
    probe_path = None
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe_fd, probe_name = tempfile.mkstemp(
            prefix=".rtpipeline-write-probe-", dir=candidate
        )
        probe_path = Path(probe_name)
        try:
            payload = b"rtpipeline write probe"
            if os.write(probe_fd, payload) != len(payload):
                raise OSError("Incomplete configured-directory write probe")
        except OSError:
            try:
                os.close(probe_fd)
            except OSError:
                # Preserve the write error if closing the probe also fails.
                pass
            raise
        else:
            os.close(probe_fd)
        probe_path.unlink()
    except OSError as exc:
        if probe_path is not None:
            try:
                probe_path.unlink(missing_ok=True)
            except OSError:
                # A failed cleanup must not mask the primary error.
                pass
        raise RuntimeError(
            f"Cannot start rtpipeline: configured directory {candidate} is "
            f"not writable; refusing to redirect output to a fallback "
            f"location. Fix the path or its permissions and rerun."
        ) from exc
    return candidate


DICOM_ROOT = (ROOT_DIR / config.get("dicom_root", "Example_data")).resolve()
OUTPUT_DIR = _ensure_writable_dir((ROOT_DIR / config.get("output_dir", "Data_Snakemake")).resolve())
LOGS_DIR = _ensure_writable_dir((ROOT_DIR / config.get("logs_dir", "Logs_Snakemake")).resolve())
RESULTS_DIR = OUTPUT_DIR / "_RESULTS"

_clinical_prescription_config = config.get("clinical_prescription_records")
if isinstance(_clinical_prescription_config, dict):
    _clinical_prescription_enabled = _clinical_prescription_config.get("enabled", True)
    _clinical_prescription_value = _clinical_prescription_config.get("path")
elif isinstance(_clinical_prescription_config, str):
    _clinical_prescription_enabled = True
    _clinical_prescription_value = _clinical_prescription_config
else:
    _clinical_prescription_enabled = False
    _clinical_prescription_value = None
if _clinical_prescription_enabled and _clinical_prescription_value:
    _clinical_prescription_path = Path(str(_clinical_prescription_value)).expanduser()
    if not _clinical_prescription_path.is_absolute():
        _clinical_prescription_path = ROOT_DIR / _clinical_prescription_path
    CLINICAL_PRESCRIPTION_RECORDS = _clinical_prescription_path.resolve()
else:
    CLINICAL_PRESCRIPTION_RECORDS = None


def _workflow_configfiles() -> list[Path]:
    try:
        configfiles = getattr(workflow, "configfiles", [])
    except NameError:
        configfiles = []
    paths: list[Path] = []
    for fp in configfiles or []:
        try:
            paths.append(Path(str(fp)).resolve())
        except Exception:
            paths.append(Path(str(fp)))
    return paths


RADIOMICS_CONFIG = config.get("radiomics", {})
_radiomics_params = RADIOMICS_CONFIG.get("params_file")
RADIOMICS_PARAMS = str((ROOT_DIR / _radiomics_params).resolve()) if _radiomics_params else ""


def _materialize_effective_config() -> Path:
    """Persist the merged Snakemake config for subprocess stages.

    Subprocess stages must run with the fully merged configuration; silently
    substituting a single source config file would change their behavior, so
    any persistence failure aborts startup with the original error.
    """
    target = LOGS_DIR / "_workflow" / "effective_config.yaml"
    try:
        import yaml

        target.parent.mkdir(parents=True, exist_ok=True)
        from rtpipeline.durable_progress import final_result_writer
        effective_config = config
        if RADIOMICS_PARAMS:
            # Stage subprocesses read this YAML beneath Logs. Keep the CT
            # parameter path anchored to the same workflow root as the DAG.
            effective_config = {
                **config,
                "radiomics": {**RADIOMICS_CONFIG, "params_file": RADIOMICS_PARAMS},
            }
        payload = yaml.safe_dump(effective_config, sort_keys=False).encode("utf-8")
        if not target.is_file() or target.read_bytes() != payload:
            final_result_writer(target, payload)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot start rtpipeline: unable to write merged workflow "
            f"config to {target}; subprocess stages require the merged "
            f"configuration, so no source config fallback is used."
        ) from exc
    return target.resolve()


EFFECTIVE_CONFIGFILE = _materialize_effective_config()
os.environ.update(RTPIPELINE_CONFIGFILE=str(EFFECTIVE_CONFIGFILE))

# Ensure pip build isolation is disabled so packages like pyradiomics can reuse the conda-provided numpy.
os.environ.setdefault("PIP_NO_BUILD_ISOLATION", "1")


def _resolve_env_python(env_name: str) -> str:
    """Resolve the full path to python for a named conda/micromamba environment.

    Searches configured and common user-level prefixes and fails closed with
    FileNotFoundError if the requested environment cannot be found.
    """
    candidates = []
    envs_cfg = config.get("environments", {}) if isinstance(config.get("environments"), dict) else {}
    rad_prefix = os.environ.get("RTPIPELINE_RADIOMICS_ENV_PREFIX")
    if rad_prefix and env_name == envs_cfg.get("radiomics", "rtpipeline-radiomics"):
        explicit = Path(rad_prefix) / "bin" / "python"
        if explicit.is_file() and os.access(explicit, os.X_OK):
            return str(explicit)
        raise FileNotFoundError(f"Configured radiomics interpreter is unavailable: {explicit}")
    # Try CONDA_PREFIX-based sibling envs
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(Path(conda_prefix).parent / env_name / "bin" / "python")
    try:
        exe_path = Path(sys.executable)
        exe_prefix = exe_path.resolve().parent.parent
        if exe_prefix.name == env_name:
            candidates.append(exe_path)
        candidates.append(exe_prefix.parent / env_name / "bin" / "python")
    except Exception:
        pass
    # Try common micromamba/conda locations
    home = Path.home()
    mamba_root = os.environ.get("MAMBA_ROOT_PREFIX")
    if mamba_root:
        candidates.append(Path(mamba_root) / "envs" / env_name / "bin" / "python")
    configured_prefix = config.get("container_env_prefix")
    if configured_prefix:
        candidates.append(Path(configured_prefix) / env_name / "bin" / "python")
    for base in [
        home / "micromamba" / "envs",
        home / "miniforge3" / "envs",
        home / "miniconda3" / "envs",
    ]:
        candidates.append(base / env_name / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    tried = ", ".join(str(c) for c in candidates) if candidates else "<none>"
    raise FileNotFoundError(
        f"Requested environment '{env_name}' python executable not found; tried: {tried}"
    )


# Resolve python executables for configured environments
_envs_cfg = config.get("environments", {})
_ENV_MAIN = _envs_cfg.get("main", "rtpipeline")
_ENV_RADIOMICS = _envs_cfg.get("radiomics", "rtpipeline-radiomics")
os.environ.update(
    RTPIPELINE_RADIOMICS_ENV=_ENV_RADIOMICS,
    PYTHONNOUSERSITE="1",
)
PYTHON_MAIN = _resolve_env_python(_ENV_MAIN)
PYTHON_RADIOMICS = _resolve_env_python(_ENV_RADIOMICS)
# Derive bin dirs for PATH export in shell rules
PYTHON_MAIN_BIN = str(Path(PYTHON_MAIN).parent)
PYTHON_RADIOMICS_BIN = str(Path(PYTHON_RADIOMICS).parent)
CONTAINER_ENV_PREFIX = Path(
    config.get("container_env_prefix")
    or (Path(os.sep) / "opt" / "conda" / "envs")
)
CONTAINER_MAIN_PYTHON = str(CONTAINER_ENV_PREFIX / _ENV_MAIN / "bin" / "python")
CONTAINER_RADIOMICS_PYTHON = str(
    CONTAINER_ENV_PREFIX / _ENV_RADIOMICS / "bin" / "python"
)
CONTAINER_MAIN_BIN = str(Path(CONTAINER_MAIN_PYTHON).parent)


def _coerce_int(value, default=None):
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default

SCHEDULER_CONFIG = config.get("scheduler", {})

_reserved_cfg = _coerce_positive_int(SCHEDULER_CONFIG.get("reserved_cores"))
if _reserved_cfg is None:
    RESERVED_CORES = 1
else:
    RESERVED_CORES = max(0, _reserved_cfg)
RESERVED_CORES = min(RESERVED_CORES, max(0, WORKFLOW_CORES - 1))
AUTO_WORKER_BUDGET = max(1, WORKFLOW_CORES - RESERVED_CORES)

config_max_workers = _coerce_positive_int(config.get("max_workers"))
env_max_workers = _coerce_positive_int(os.environ.get("RTPIPELINE_MAX_WORKERS"))
requested_max_workers = config_max_workers or env_max_workers

WORKER_BUDGET = AUTO_WORKER_BUDGET
if requested_max_workers is not None:
    WORKER_BUDGET = max(1, min(WORKFLOW_CORES, requested_max_workers))

if "workers" in config or "snakemake_job_threads" in config:
    sys.stderr.write(
        "[rtpipeline] Warning: 'workers' and 'snakemake_job_threads' config keys are deprecated. "
        "Parallelism now follows 'snakemake --cores N' (uses N-1). "
        "Use 'max_workers' if you need to cap concurrency.\n"
    )

SNAKEMAKE_THREADS = WORKER_BUDGET

_parallel_courses_raw = _coerce_positive_int(SCHEDULER_CONFIG.get("parallel_courses"))
if _parallel_courses_raw is None:
    # Auto-calculate parallel courses to maximize CPU utilization (target: n_cores - 1)
    #
    # Key insight: CPU-bound stages (DVH, CT crop) need sufficient threads per job
    # to efficiently parallelize internal work (ROI processing, I/O). Too few threads
    # per course hurts throughput more than additional course parallelism helps.
    #
    # Formula: parallel_courses = min(threads // MIN_THREADS, threads // TARGET_THREADS + 1)
    # - MIN_THREADS_PER_JOB = 4 ensures each job has enough internal parallelism
    # - TARGET_THREADS = 5 balances course concurrency with per-job efficiency
    #
    # CPU utilization calculation (threads × courses = active cores):
    #   24 cores → 23 threads → min(23//4=5, 23//5+1=5) = 5 courses × 4 threads = 20 (~87%)
    #   16 cores → 15 threads → min(15//4=3, 15//5+1=4) = 3 courses × 5 threads = 15 (100%)
    #   12 cores → 11 threads → min(11//4=2, 11//5+1=3) = 2 courses × 5 threads = 10 (~91%)
    #    8 cores →  7 threads → min(7//4=1, 7//5+1=2)  = 1 course  × 7 threads =  7 (100%)
    #
    # This formula ensures:
    # 1. Each job gets at least 4 threads for efficient internal parallelization
    # 2. Multiple courses run in parallel when resources allow
    # 3. Total thread usage approaches n_cores - 1
    MIN_THREADS_PER_JOB = 4
    TARGET_THREADS_PER_JOB = 5
    max_courses_by_min = max(1, SNAKEMAKE_THREADS // MIN_THREADS_PER_JOB)
    target_courses = max(1, SNAKEMAKE_THREADS // TARGET_THREADS_PER_JOB + 1)
    DEFAULT_PARALLEL_COURSES = max(
        1, min(SNAKEMAKE_THREADS, max_courses_by_min, target_courses)
    )
else:
    # Honor the override without declaring more concurrent courses than the
    # workflow can schedule with at least one thread apiece.
    DEFAULT_PARALLEL_COURSES = max(
        1, min(SNAKEMAKE_THREADS, _parallel_courses_raw)
    )

# Log the parallelization settings for debugging
_threads_per_course = SNAKEMAKE_THREADS // DEFAULT_PARALLEL_COURSES
_active_threads = DEFAULT_PARALLEL_COURSES * _threads_per_course
_utilization_pct = round(100 * _active_threads / max(1, SNAKEMAKE_THREADS))
sys.stderr.write(
    f"[rtpipeline] Parallelization: {DEFAULT_PARALLEL_COURSES} courses × {_threads_per_course} threads = "
    f"{_active_threads}/{SNAKEMAKE_THREADS} threads ({_utilization_pct}% utilization)\n"
)


def _auto_stage_threads() -> int:
    # Always divide threads among parallel courses for proper Snakemake scheduling
    return max(1, SNAKEMAKE_THREADS // DEFAULT_PARALLEL_COURSES)


def _stage_thread_target(key: str, fallback: int | None) -> int:
    value = _coerce_positive_int(SCHEDULER_CONFIG.get(key))
    if value is not None:
        target = value
    elif fallback is not None:
        target = fallback
    else:
        target = _auto_stage_threads()
    return max(1, min(SNAKEMAKE_THREADS, target))


# Stage-level thread budgets default to a shared pool (≈ cores / DEFAULT_PARALLEL_COURSES)
DVH_RULE_THREADS = _stage_thread_target("dvh_threads_per_job", None)
RAD_RULE_THREADS = _stage_thread_target("radiomics_threads_per_job", None)
QC_RULE_THREADS = _stage_thread_target("qc_threads_per_job", None)
CROP_CT_RULE_THREADS = _stage_thread_target("crop_ct_threads_per_job", None)
ROBUSTNESS_RULE_THREADS = _stage_thread_target("robustness_threads_per_job", None)
PRIORITIZE_SHORT_COURSES = bool(SCHEDULER_CONFIG.get("prioritize_short_courses", True))

SEG_CONFIG = config.get("segmentation", {})
SEG_EXTRA_MODELS = SEG_CONFIG.get("extra_models") or []
if isinstance(SEG_EXTRA_MODELS, str):
    SEG_EXTRA_MODELS = [m.strip() for m in SEG_EXTRA_MODELS.replace(",", " ").split() if m.strip()]
else:
    SEG_EXTRA_MODELS = [str(m).strip() for m in SEG_EXTRA_MODELS if str(m).strip()]
SEG_FAST = bool(SEG_CONFIG.get("fast", False))
# Execution-only limits: a loaded host needs more time for the same result.
SEG_TIMEOUT = _coerce_positive_int(SEG_CONFIG.get("timeout"))
_seg_subset = SEG_CONFIG.get("roi_subset")
if isinstance(_seg_subset, str):
    SEG_ROI_SUBSET = _seg_subset
elif _seg_subset:
    SEG_ROI_SUBSET = ",".join(str(x) for x in _seg_subset)
else:
    SEG_ROI_SUBSET = None
_seg_workers_raw = SEG_CONFIG.get("workers")
if _seg_workers_raw is None:
    _seg_workers_raw = SEG_CONFIG.get("max_workers")
if isinstance(_seg_workers_raw, str):
    seg_token = _seg_workers_raw.strip().lower()
    if seg_token in {"", "auto"}:
        SEG_MAX_WORKERS = None
    elif seg_token == "all":
        SEG_MAX_WORKERS = WORKER_BUDGET
    else:
        SEG_MAX_WORKERS = _coerce_int(_seg_workers_raw, None)
else:
    SEG_MAX_WORKERS = _coerce_int(_seg_workers_raw, None)
if SEG_MAX_WORKERS is not None and SEG_MAX_WORKERS < 1:
    SEG_MAX_WORKERS = 1
SEG_FORCE_SEGMENTATION = bool(SEG_CONFIG.get("force", False))
SEG_DEVICE = str(SEG_CONFIG.get("device") or "gpu")
SEG_FORCE_SPLIT = bool(SEG_CONFIG.get("force_split", True))
SEG_ALLOW_FALLBACK = bool(SEG_CONFIG.get("allow_fallback", False))
SEG_NR_THR_RESAMP = _coerce_int(SEG_CONFIG.get("nr_threads_resample"), None)
SEG_NR_THR_SAVING = _coerce_int(SEG_CONFIG.get("nr_threads_save"), None)
SEG_NUM_PROC_PRE = _coerce_int(SEG_CONFIG.get("num_proc_preprocessing"), None)
SEG_NUM_PROC_EXPORT = _coerce_int(SEG_CONFIG.get("num_proc_export"), None)

_seg_tmp_dir = SEG_CONFIG.get("temp_dir")
if _seg_tmp_dir:
    seg_tmp_path = Path(_seg_tmp_dir)
    if not seg_tmp_path.is_absolute():
        seg_tmp_path = ROOT_DIR / seg_tmp_path
    try:
        SEG_TEMP_DIR = str(seg_tmp_path.resolve())
    except FileNotFoundError:
        SEG_TEMP_DIR = str(seg_tmp_path)
else:
    SEG_TEMP_DIR = ""

CUSTOM_MODELS_CONFIG = config.get("custom_models", {})
CUSTOM_MODELS_ENABLED = bool(CUSTOM_MODELS_CONFIG.get("enabled", True))
_custom_root = CUSTOM_MODELS_CONFIG.get("root")
if _custom_root:
    cm_path = Path(_custom_root)
    if not cm_path.is_absolute():
        cm_path = ROOT_DIR / cm_path
    CUSTOM_MODELS_ROOT = str(cm_path.resolve())
else:
    default_custom_root = ROOT_DIR / "custom_models"
    CUSTOM_MODELS_ROOT = str(default_custom_root.resolve()) if default_custom_root.exists() else ""
_custom_models_raw = CUSTOM_MODELS_CONFIG.get("models") or []
if isinstance(_custom_models_raw, str):
    CUSTOM_MODELS_SELECTED = [item.strip() for item in _custom_models_raw.replace(",", " ").split() if item.strip()]
else:
    CUSTOM_MODELS_SELECTED = [str(item).strip() for item in _custom_models_raw if str(item).strip()]
CUSTOM_MODELS_FORCE = bool(CUSTOM_MODELS_CONFIG.get("force", False))
_custom_workers_raw = CUSTOM_MODELS_CONFIG.get("workers")
if _custom_workers_raw is None:
    _custom_workers_raw = CUSTOM_MODELS_CONFIG.get("max_workers")
if isinstance(_custom_workers_raw, str):
    custom_token = _custom_workers_raw.strip().lower()
    if custom_token in {"", "auto"}:
        CUSTOM_MODELS_WORKERS = None
    elif custom_token == "all":
        CUSTOM_MODELS_WORKERS = WORKER_BUDGET
    else:
        CUSTOM_MODELS_WORKERS = _coerce_int(_custom_workers_raw, None)
else:
    CUSTOM_MODELS_WORKERS = _coerce_int(_custom_workers_raw, None)
if CUSTOM_MODELS_WORKERS is not None and CUSTOM_MODELS_WORKERS < 1:
    CUSTOM_MODELS_WORKERS = 1
CUSTOM_MODELS_PREDICT = str(CUSTOM_MODELS_CONFIG.get("nnunet_predict") or "nnUNetv2_predict")
CUSTOM_MODELS_CONDA = CUSTOM_MODELS_CONFIG.get("conda_activate")
CUSTOM_MODELS_RETAIN = bool(CUSTOM_MODELS_CONFIG.get("retain_weights", True))

# RTsegmentator portal results are imported by the segmentation_custom stage into
# Segmentation_CustomModels/rtseg_<model>/ (see rtpipeline/rtsegmentator.py).
RTSEG_CONFIG = config.get("rtsegmentator") or {}
RTSEG_ENABLED = bool(RTSEG_CONFIG.get("enabled", False))
_rtseg_models_raw = RTSEG_CONFIG.get("models") or []
if isinstance(_rtseg_models_raw, str):
    RTSEG_MODELS = [item for item in _rtseg_models_raw.replace(",", " ").split() if item]
else:
    RTSEG_MODELS = [str(item).strip() for item in _rtseg_models_raw if str(item).strip()]
CUSTOM_STAGE_ENABLED = CUSTOM_MODELS_ENABLED or RTSEG_ENABLED

CAMPAIGN_MODE = bool(config.get("campaign_mode", False))
CAMPAIGN_MIN_COMPLETION_FRACTION = float(config.get("campaign_min_completion_fraction", 0.5))
CAMPAIGN_REQUIRE_ALL_COURSES = bool(config.get("campaign_require_all_courses", False))
RADIOMICS_ENABLED = bool(RADIOMICS_CONFIG.get("enabled", False))
RADIOMICS_SEQUENTIAL = bool(RADIOMICS_CONFIG.get("sequential", False))
RADIOMICS_TASK_TIMEOUT = _coerce_positive_int(RADIOMICS_CONFIG.get("task_timeout"))
_radiomics_params_mr_cfg = RADIOMICS_CONFIG.get("mr_params_file")
if _radiomics_params_mr_cfg:
    params_mr_path = Path(_radiomics_params_mr_cfg)
    if not params_mr_path.is_absolute():
        params_mr_path = ROOT_DIR / params_mr_path
    RADIOMICS_PARAMS_MR = str(params_mr_path.resolve())
else:
    default_mr = ROOT_DIR / "rtpipeline" / "radiomics_params_mr.yaml"
    RADIOMICS_PARAMS_MR = str(default_mr.resolve()) if default_mr.exists() else ""

_radiomics_skip_cfg = RADIOMICS_CONFIG.get("skip_rois") or []
if isinstance(_radiomics_skip_cfg, str):
    RADIOMICS_SKIP_ROIS = [item.strip() for item in _radiomics_skip_cfg.replace(";", ",").split(",") if item.strip()]
else:
    RADIOMICS_SKIP_ROIS = [str(item).strip() for item in _radiomics_skip_cfg if str(item).strip()]

RADIOMICS_MAX_VOXELS = _coerce_int(RADIOMICS_CONFIG.get("max_voxels"), 15_000_000)
if RADIOMICS_MAX_VOXELS is not None and RADIOMICS_MAX_VOXELS < 1:
    RADIOMICS_MAX_VOXELS = 15_000_000
RADIOMICS_MAX_RESAMPLED_BBOX_VOXELS = _coerce_int(
    RADIOMICS_CONFIG.get("max_resampled_bbox_voxels"), 15_000_000
)
if (
    RADIOMICS_MAX_RESAMPLED_BBOX_VOXELS is not None
    and RADIOMICS_MAX_RESAMPLED_BBOX_VOXELS < 1
):
    RADIOMICS_MAX_RESAMPLED_BBOX_VOXELS = 15_000_000
RADIOMICS_MIN_VOXELS = _coerce_int(RADIOMICS_CONFIG.get("min_voxels"), 120)
if RADIOMICS_MIN_VOXELS is not None and RADIOMICS_MIN_VOXELS < 1:
    RADIOMICS_MIN_VOXELS = 1

from rtpipeline.config import resolve_custom_structures_config
CUSTOM_STRUCTURES_CONFIG = str(resolve_custom_structures_config(config.get("custom_structures"), ROOT_DIR) or "")

AGGREGATION_CONFIG = config.get("aggregation", {})
_agg_threads_raw = AGGREGATION_CONFIG.get("threads")
if isinstance(_agg_threads_raw, str) and _agg_threads_raw.lower() == "auto":
    # Auto: use all CPUs for aggregation (I/O bound)
    AGGREGATION_THREADS = os.cpu_count() or 4
else:
    AGGREGATION_THREADS = _coerce_int(_agg_threads_raw, None)
if AGGREGATION_THREADS is not None and AGGREGATION_THREADS < 1:
    AGGREGATION_THREADS = 1

if AGGREGATION_THREADS is not None:
    AGG_THREADS_RESERVED = max(1, min(SNAKEMAKE_THREADS, AGGREGATION_THREADS))
else:
    AGG_THREADS_RESERVED = SNAKEMAKE_THREADS

ROBUSTNESS_CONFIG = dict(config.get("radiomics_robustness", {}))
if ROBUSTNESS_CONFIG.get("target_selection", "patterns") == "patterns":
    ROBUSTNESS_CONFIG.pop("target_selection", None)
if "segmentation_perturbation" in ROBUSTNESS_CONFIG:
    ROBUSTNESS_CONFIG["segmentation_perturbation"] = dict(ROBUSTNESS_CONFIG["segmentation_perturbation"])
    if not ROBUSTNESS_CONFIG["segmentation_perturbation"].get("exclude_structures"):
        ROBUSTNESS_CONFIG["segmentation_perturbation"].pop("exclude_structures", None)
ROBUSTNESS_REQUESTED = bool(ROBUSTNESS_CONFIG.get("enabled", False))
ROBUSTNESS_ENABLED = RADIOMICS_ENABLED and ROBUSTNESS_REQUESTED
if ROBUSTNESS_REQUESTED and not RADIOMICS_ENABLED:
    sys.stderr.write(
        "[rtpipeline] Warning: radiomics_robustness.enabled=true ignored because "
        "radiomics.enabled=false.\n"
    )

CT_CROPPING_CONFIG = config.get("ct_cropping", {})
CT_CROPPING_ENABLED = bool(CT_CROPPING_CONFIG.get("enabled", False))

# Rules consume a stage-specific, content-governed dependency rather than the
# effective-config file's parse-time mtime. This makes semantic changes visible to
# the DAG without invalidating outputs after an identical YAML rewrite.
_CONFIG_SOURCE_PATHS = _workflow_configfiles() or [(ROOT_DIR / "config.yaml").resolve()]
_CONFIG_NAMESPACE = content_sha256([str(path) for path in _CONFIG_SOURCE_PATHS])[:16]
_CONFIG_DEPENDENCY_DIR = (
    ROOT_DIR / ".snakemake" / "rtpipeline-config-dependencies" / _CONFIG_NAMESPACE
)


def _dependency_path(stage, payload, source_paths=()):
    return str(
        materialize_stage_dependency(
            _CONFIG_DEPENDENCY_DIR,
            stage,
            payload,
            source_paths=source_paths,
        ).resolve()
    )


def _scientific_settings(mapping, ignored=()):
    return {
        str(key): value
        for key, value in dict(mapping or {}).items()
        if str(key) not in set(ignored)
    }


_custom_structure_path = Path(CUSTOM_STRUCTURES_CONFIG) if CUSTOM_STRUCTURES_CONFIG else None
_custom_structure_dependency = semantic_yaml_or_absent(_custom_structure_path)
if _custom_structure_dependency.get("state") == "present" and isinstance(_custom_structure_dependency.get("content"), dict):
    _custom_structure_dependency = {**_custom_structure_dependency,
        "content": _scientific_settings(_custom_structure_dependency["content"], ignored={"max_workers", "workers"})}

ORGANIZE_CONFIG_DEPENDENCY = _dependency_path(
    "organize",
    {
        "dicom_root": str(DICOM_ROOT),
        "clinical_prescription_records": (
            str(CLINICAL_PRESCRIPTION_RECORDS)
            if CLINICAL_PRESCRIPTION_RECORDS is not None
            else None
        ),
        "custom_structures": _custom_structure_dependency,
        "prioritize_short_courses": PRIORITIZE_SHORT_COURSES,
        "environment": _ENV_MAIN,
    },
    [CLINICAL_PRESCRIPTION_RECORDS]
    if CLINICAL_PRESCRIPTION_RECORDS is not None
    else [],
)
SEGMENTATION_CONFIG_DEPENDENCY = _dependency_path(
    "segmentation",
    {
        "settings": _scientific_settings(
            SEG_CONFIG,
            ignored={
                "force",
                "max_workers",
                "workers",
                "thread_limit",
                "temp_root",
                "timeout",
                "nr_threads_resample",
                "nr_threads_save",
                "num_proc_preprocessing",
                "num_proc_export",
            },
        ),
        "container_mode": bool(config.get("container_mode", False)),
        "environment": _ENV_MAIN,
        "container_environment_prefix": str(CONTAINER_ENV_PREFIX),
    },
)

_custom_model_sources = {}
_custom_model_source_paths = []
if CUSTOM_MODELS_ROOT:
    for _model_name in CUSTOM_MODELS_SELECTED:
        _model_root = Path(CUSTOM_MODELS_ROOT) / _model_name
        _model_spec = _model_root / "custom_model.yaml"
        _model_script = _model_root / "script.py"
        _custom_model_sources[_model_name] = {
            "spec": semantic_yaml_or_absent(_model_spec),
            "script": file_content_or_absent(_model_script),
        }
        _custom_model_source_paths.extend([_model_spec, _model_script])
_custom_models_dependency = {
    "settings": _scientific_settings(
        CUSTOM_MODELS_CONFIG,
        ignored={"force", "workers", "max_workers", "retain_weights", "root"},
    ),
    "model_sources": _custom_model_sources,
    "environment": _ENV_MAIN,
}
if RTSEG_ENABLED:
    # Present only when enabled, so projects without RTsegmentator keep their hash.
    _custom_models_dependency["rtsegmentator"] = {
        "url": str(RTSEG_CONFIG.get("url") or ""),
        "models": RTSEG_MODELS,
    }
CUSTOM_MODELS_CONFIG_DEPENDENCY = _dependency_path(
    "custom-models",
    _custom_models_dependency,
    _custom_model_source_paths,
)

CROP_CT_CONFIG_DEPENDENCY = _dependency_path(
    "crop-ct",
    {"ct_cropping": CT_CROPPING_CONFIG, "environment": _ENV_MAIN},
)

DVH_CONFIG_DEPENDENCY = _dependency_path(
    "dvh",
    {
        "max_total_dose_gy": config.get("max_total_dose_gy", 100.0),
        "settings": config.get("dvh", {}),
        "use_cropped": bool(
            CT_CROPPING_CONFIG.get(
                "use_cropped_for_dvh",
                CT_CROPPING_CONFIG.get("use_for_dvh", False),
            )
        ),
        "custom_structures": _custom_structure_dependency,
        "environment": _ENV_MAIN,
    },
    [_custom_structure_path] if _custom_structure_path else [],
)

_ct_params_path = (
    Path(RADIOMICS_PARAMS)
    if RADIOMICS_PARAMS
    else ROOT_DIR / "rtpipeline" / "radiomics_params.yaml"
)
_mr_params_path = (
    Path(RADIOMICS_PARAMS_MR)
    if RADIOMICS_PARAMS_MR
    else ROOT_DIR / "rtpipeline" / "radiomics_params_mr.yaml"
)
# The map's content and hash enter the radiomics dependency below, and the stages
# read the map from that dependency. The configured path itself is not bound.
_roi_class_map_path = configured_roi_class_map_path(ROOT_DIR, RADIOMICS_CONFIG)
_pet_params_paths = {
    "fdg": ROOT_DIR / "rtpipeline" / "radiomics_params_pet_fdg.yaml",
    "psma": ROOT_DIR / "rtpipeline" / "radiomics_params_pet_psma.yaml",
}
_radiomics_parameter_provenance = radiomics_parameter_manifest(
    ct_params=_ct_params_path,
    mr_params=_mr_params_path,
    roi_class_map=_roi_class_map_path,
    pet_params=_pet_params_paths,
)
_radiomics_scientific_config = {
    "settings": _scientific_settings(
        RADIOMICS_CONFIG,
        ignored={
            "enabled",
            "sequential",
            "max_parallel_courses",
            "max_workers",
            "workers",
            "threads",
            "thread_limit",
            "env_probe_timeout",
            "params_file",
            "mr_params_file",
            "roi_class_map_file",
            "task_timeout",
        },
    ),
    "use_cropped": bool(
        CT_CROPPING_CONFIG.get(
            "use_cropped_for_radiomics",
            CT_CROPPING_CONFIG.get("use_for_radiomics", False),
        )
    ),
    "custom_structures": _custom_structure_dependency,
    "parameter_provenance": _radiomics_parameter_provenance,
    "environment": _ENV_RADIOMICS,
    "container_mode": bool(config.get("container_mode", False)),
    "container_environment_prefix": str(CONTAINER_ENV_PREFIX),
}
_radiomics_source_paths = [
    _ct_params_path,
    _mr_params_path,
    _roi_class_map_path,
    *_pet_params_paths.values(),
]
if _custom_structure_path:
    _radiomics_source_paths.append(_custom_structure_path)
QC_CONFIG_DEPENDENCY = _dependency_path(
    "qc",
    {
        "custom_structures": _custom_structure_dependency,
        "environment": _ENV_MAIN,
    },
    [_custom_structure_path] if _custom_structure_path else [],
)
RADIOMICS_CONFIG_DEPENDENCY = _dependency_path(
    "radiomics", _radiomics_scientific_config, _radiomics_source_paths
)
os.environ["RTPIPELINE_RADIOMICS_CONFIG_DEPENDENCY"] = RADIOMICS_CONFIG_DEPENDENCY
ROBUSTNESS_CONFIG_DEPENDENCY = _dependency_path(
    "radiomics-robustness",
    {
        "radiomics_configuration_sha256": content_sha256(
            _radiomics_scientific_config
        ),
        "robustness": ROBUSTNESS_CONFIG,
    },
    _radiomics_source_paths,
)

# Obsolete no-match receipts must be recomputed, including when the dependency
# cache was removed. Quarantine only obsolete receipts; preserve shared input mtimes.
from rtpipeline.config_dependencies import migrate_legacy_robustness_receipts
migrate_legacy_robustness_receipts(OUTPUT_DIR, Path(ROBUSTNESS_CONFIG_DEPENDENCY))

# Adding a real input changes Snakemake's stored input inventory. The one-time
# migration below extends only the old metadata for affected outputs, allowing
# their actual mtimes and preserved code provenance to decide whether they are current.
_CONFIG_DEPENDENCY_MIGRATION_MARKER = _CONFIG_DEPENDENCY_DIR / ".input-inventory-v2"
_CONFIG_DEPENDENCY_MIGRATION_REQUIRED = not _CONFIG_DEPENDENCY_MIGRATION_MARKER.is_file()

COURSE_META_DIR = OUTPUT_DIR / "_COURSES"
COURSE_MANIFEST = COURSE_META_DIR / "manifest.json"

AGG_OUTPUTS = {
    "dvh": RESULTS_DIR / "dvh_metrics.xlsx",
    "dvh_parquet": RESULTS_DIR / "dvh_metrics.parquet",
    "fractions": RESULTS_DIR / "fractions.xlsx",
    "metadata": RESULTS_DIR / "case_metadata.xlsx",
    "qc": RESULTS_DIR / "qc_reports.xlsx",
}

if RADIOMICS_ENABLED:
    AGG_OUTPUTS["radiomics"] = RESULTS_DIR / "radiomics_ct.xlsx"
    AGG_OUTPUTS["radiomics_mr"] = RESULTS_DIR / "radiomics_mr.xlsx"

if ROBUSTNESS_ENABLED:
    AGG_OUTPUTS["radiomics_robustness"] = RESULTS_DIR / "radiomics_robustness_summary.xlsx"

# Snakemake resource pool for segmentation jobs: serialize GPU by default, allow fan-out when safe
def _detect_gpu_count() -> int:
    """Detect number of available GPUs."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        pass

    # Fallback: check CUDA_VISIBLE_DEVICES
    cuda_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if cuda_devices:
        if cuda_devices.lower() == 'all':
             pass
        else:
            return len(cuda_devices.split(','))

    # Fallback: nvidia-smi
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--list-gpus'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return len(result.stdout.strip().split('\n'))
    except Exception:
        pass
    return 0

_seg_device_token = SEG_DEVICE.strip().lower()
if SEG_MAX_WORKERS is not None:
    SEG_WORKER_POOL = max(1, SEG_MAX_WORKERS)
elif _seg_device_token in {"gpu", "cuda", "mps"}:
    gpu_count = _detect_gpu_count()
    if gpu_count > 0:
        SEG_WORKER_POOL = gpu_count
    else:
        SEG_WORKER_POOL = 1
else:
    # CPU mode: conservative default to avoid OOM (TotalSegmentator is RAM heavy)
    # Allow using up to 25% of cores/workers concurrently
    SEG_WORKER_POOL = max(1, WORKER_BUDGET // 4)

# Custom models inherit same auto logic: user setting > 1 on GPU/MPS > WORKER_BUDGET on CPU
if CUSTOM_MODELS_WORKERS is not None:
    CUSTOM_SEG_WORKER_POOL = max(1, CUSTOM_MODELS_WORKERS)
elif _seg_device_token in {"gpu", "cuda", "mps"}:
    CUSTOM_SEG_WORKER_POOL = 1
else:
    CUSTOM_SEG_WORKER_POOL = max(1, WORKER_BUDGET)

# Radiomics worker pool: serialize radiomics jobs to prevent nested parallelization explosion
# Each radiomics job spawns ProcessPoolExecutor workers → conda subprocesses
# Running 2+ jobs concurrently causes CPU thrashing and memory pressure
_rad_workers_raw = _coerce_positive_int(RADIOMICS_CONFIG.get("max_parallel_courses"))
if _rad_workers_raw is not None:
    RADIOMICS_WORKER_POOL = max(1, _rad_workers_raw)
else:
    # Default: serialize radiomics jobs to avoid nested parallelization
    # Each job gets full thread budget internally
    RADIOMICS_WORKER_POOL = 1

# Robustness uses same constraint as radiomics
ROBUSTNESS_WORKER_POOL = RADIOMICS_WORKER_POOL

workflow.global_resources.update(
    {
        "seg_workers": max(1, SEG_WORKER_POOL),
        "custom_seg_workers": max(1, CUSTOM_SEG_WORKER_POOL),
        "radiomics_workers": max(1, RADIOMICS_WORKER_POOL),
        "robustness_workers": max(1, ROBUSTNESS_WORKER_POOL),
    }
)

# Log resource pools for debugging
sys.stderr.write(
    f"[rtpipeline] Resource pools: seg_workers={SEG_WORKER_POOL}, custom_seg={CUSTOM_SEG_WORKER_POOL}, "
    f"radiomics_workers={RADIOMICS_WORKER_POOL}, robustness_workers={ROBUSTNESS_WORKER_POOL}\n"
)

def course_dir(patient: str, course: str) -> Path:
    return OUTPUT_DIR / patient / course

def course_sentinel_path(patient: str, course: str, name: str) -> Path:
    return course_dir(patient, course) / name

def _iter_course_dirs():
    for patient_dir in sorted(OUTPUT_DIR.iterdir()):
        if not patient_dir.is_dir():
            continue
        if patient_dir.name.startswith("_") or patient_dir.name.startswith("."):
            continue
        if patient_dir.name in {"Data", "Data_Snakemake_fallback", "Logs_Snakemake_fallback", "_RESULTS"}:
            continue
        for course_dir in sorted(patient_dir.iterdir()):
            if not course_dir.is_dir():
                continue
            if course_dir.name.startswith("_"):
                continue
            yield patient_dir.name, course_dir.name, course_dir

def _manifest_path() -> Path:
    return Path(checkpoints.organize_courses.get().output.manifest)

def _load_course_records() -> list[dict[str, str]]:
    manifest = _manifest_path()
    if not manifest.exists():
        return []
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return []
    records: list[dict[str, str]] = []
    for entry in data.get("courses", []):
        patient = str(entry.get("patient") or "").strip()
        course = str(entry.get("course") or "").strip()
        if not patient or not course:
            continue
        records.append(
            {
                "patient": patient,
                "course": course,
                "path": str(entry.get("path") or "").strip(),
                "complexity": int(entry.get("complexity") or 0),
            }
        )
    return records

def _per_course_sentinels(suffix: str):
    def _inner(wildcards):
        return [
            str(course_sentinel_path(rec["patient"], rec["course"], suffix))
            for rec in _load_course_records()
        ]
    return _inner

def _manifest_input(wildcards):
    return str(_manifest_path())


def _course_manifest_input(wildcards):
    # The checkpoint determines course membership. A peer course's refresh
    # must not invalidate this course; its own bound receipts do that.
    return ancient(str(_manifest_path()))


def _organized_input(wildcards):
    # Wait for the checkpoint before resolving its per-course side effect.
    _manifest_path()
    return str(course_sentinel_path(wildcards.patient, wildcards.course, ".organized"))


SEGMENTATION_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".segmentation_done")
CUSTOM_SEG_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".custom_models_done")
CROP_CT_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".crop_ct_done")
DVH_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".dvh_done")
RADIOMICS_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".radiomics_done")
RADIOMICS_ROBUSTNESS_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".radiomics_robustness_done")
CROP_CT_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".crop_ct_done")
QC_SENTINEL_PATTERN = str(OUTPUT_DIR / "{patient}" / "{course}" / ".qc_done")

# Course flags are checkpoint side effects, not independently produced outputs.
# Invalidate the checkpoint before DAG expansion if any publication is absent
# or no longer validates, so its manifest is regenerated before course inputs.
if COURSE_MANIFEST.exists():
    try:
        from rtpipeline.organize_publication import validate as _validate_organize_publication
        _validate_organize_publication(OUTPUT_DIR)
        from rtpipeline.snakemake_delegate import invoke as _organize_invoke, runtime_environment as _organize_env
        from types import SimpleNamespace as _OrganizeParams
        _organize_check = _organize_invoke(python=PYTHON_MAIN, operation="validate-organize",
            arguments=["--output-dir", str(OUTPUT_DIR), "--mode", "check", "--require-completions"],
            result_dir=LOGS_DIR / "organize-resume", env=_organize_env(
                _OrganizeParams(root_dir=str(ROOT_DIR), configfile=str(EFFECTIVE_CONFIGFILE), python_bin=PYTHON_MAIN_BIN)))
        if _organize_check["ledger"].get("source_bytes_current") is not True:
            raise ValueError("Organize source byte inventory changed")
        if _organize_check["invalid_courses"]:
            raise ValueError("Organize course completion is invalid")
        _completed_courses = {
            (entry["patient"], entry["course"])
            for entry in _organize_check["validated_courses"]
        }
        _manifest_courses = json.loads(COURSE_MANIFEST.read_text(encoding="utf-8"))["courses"]
        if not isinstance(_manifest_courses, list):
            raise ValueError("Manifest courses must be a list")
        for _entry in _manifest_courses:
            _patient = str(_entry["patient"] or "").strip()
            _course = str(_entry["course"] or "").strip()
            if not _patient or not _course:
                raise ValueError("Manifest course lacks patient/course identity")
            # Scientific validation runs in PYTHON_MAIN through the delegate;
            # the Snakemake interpreter only checks manifest membership.
            if (_patient, _course) not in _completed_courses:
                raise ValueError("Manifest course lacks a validated organize completion")
    except (OSError, ValueError, KeyError, TypeError) as _exc:
        # This is the checkpoint's declared output. Removing it defers course
        # input expansion until organize republishes fresh receipts. Merely
        # touching its small configuration input can be ignored when Snakemake
        # finds the same input checksum; deleting .organized instead orphans a
        # side-effect input that has no independent producer rule.
        COURSE_MANIFEST.unlink()
        sys.stderr.write(
            "[rtpipeline] Re-running organize for invalid manifest course "
            f"completion: {_exc}\n"
        )

_GENERIC_STAGE_COMPLETION_DEPENDENCIES = (
    ("segmentation", ".segmentation_done", SEGMENTATION_CONFIG_DEPENDENCY),
    ("custom_models", ".custom_models_done", CUSTOM_MODELS_CONFIG_DEPENDENCY),
    ("crop_ct", ".crop_ct_done", CROP_CT_CONFIG_DEPENDENCY),
    ("qc", ".qc_done", QC_CONFIG_DEPENDENCY),
)
if any(list(OUTPUT_DIR.glob("*/*/" + name)) for _, name, _ in _GENERIC_STAGE_COMPLETION_DEPENDENCIES):
    from rtpipeline.snakemake_delegate import invoke as _phase_c_invoke, runtime_environment as _phase_c_env
    from types import SimpleNamespace as _PhaseCParams
    _phase_c_invoke(python=PYTHON_MAIN, operation="validate-phase-c-resume",
        arguments=["--output-dir", str(OUTPUT_DIR), "--configfile", str(EFFECTIVE_CONFIGFILE)],
        result_dir=LOGS_DIR / "phase-c-resume", env=_phase_c_env(
            _PhaseCParams(root_dir=str(ROOT_DIR), configfile=str(EFFECTIVE_CONFIGFILE), python_bin=PYTHON_MAIN_BIN)))
from rtpipeline.config_dependencies import invalidate_unbound_outputs
for _stage_name, _sentinel_name, _dependency in _GENERIC_STAGE_COMPLETION_DEPENDENCIES:
    _existing_stage_sentinels = list(OUTPUT_DIR.glob(f"*/*/{_sentinel_name}"))
    _unbound_stage_sentinels = invalidate_unbound_outputs(
        Path(_dependency),
        _existing_stage_sentinels,
        binding_field="configuration_dependency_sha256",
    )
    if _unbound_stage_sentinels:
        sys.stderr.write(
            f"[rtpipeline] Invalidating {_unbound_stage_sentinels} {_stage_name} "
            "completion sentinel(s) that lack configuration-bound stage evidence.\n"
        )

# Keep the effective DVH publication parameters identical in DAG preflight and
# the stage subprocess. Worker budgets are execution controls, outside binding.
_DVH_RULE_PARAMETERS = {
    "campaign_mode": CAMPAIGN_MODE, "stage": "dvh", "python": PYTHON_MAIN,
    "python_bin": PYTHON_MAIN_BIN, "root_dir": str(ROOT_DIR),
    "configfile": str(EFFECTIVE_CONFIGFILE), "dicom_root": str(DICOM_ROOT),
    "output_dir": str(OUTPUT_DIR), "logs_dir": str(LOGS_DIR),
    "custom_structures": CUSTOM_STRUCTURES_CONFIG,
}
os.environ["RTPIPELINE_DVH_RULE_PARAMETERS"] = json.dumps(
    {"stage": _DVH_RULE_PARAMETERS["stage"]}, sort_keys=True)

# DVH performs a fresh per-course code/config/input check before every DAG
# decision. Invalidate only that completion alias; preserve committed artifacts.
if COURSE_MANIFEST.exists() or list(OUTPUT_DIR.glob("*/*/.dvh_done")) or list(OUTPUT_DIR.glob("*/*/.dvh")):
    from rtpipeline.snakemake_delegate import invoke as _dvh_invoke, runtime_environment as _dvh_environment
    from types import SimpleNamespace as _DvhParams
    _dvh_arguments = ["--output-dir", str(OUTPUT_DIR), "--configfile", str(EFFECTIVE_CONFIGFILE)]
    if CUSTOM_STRUCTURES_CONFIG:
        _dvh_arguments += ["--custom-config", str(CUSTOM_STRUCTURES_CONFIG)]
    _dvh_invoke(python=PYTHON_MAIN, operation="validate-dvh-resume",
                arguments=_dvh_arguments, result_dir=LOGS_DIR / "dvh-resume",
                env=_dvh_environment(
                    _DvhParams(root_dir=str(ROOT_DIR), configfile=str(EFFECTIVE_CONFIGFILE),
                               python_bin=PYTHON_MAIN_BIN)))

_existing_radiomics_sentinels = list(OUTPUT_DIR.glob("*/*/.radiomics_done"))
if _existing_radiomics_sentinels or list(OUTPUT_DIR.glob("*/*/.radiomics_robustness_done")):
    from rtpipeline.snakemake_delegate import invoke as _rad_invoke, runtime_environment as _rad_environment
    from types import SimpleNamespace as _RadParams
    _rad_invoke(python=PYTHON_RADIOMICS, operation="validate-radiomics-resume",
        arguments=["--output-dir", str(OUTPUT_DIR), "--configuration-dependency", RADIOMICS_CONFIG_DEPENDENCY,
                   "--configfile", str(EFFECTIVE_CONFIGFILE)],
        result_dir=LOGS_DIR / "radiomics-resume",
        env=_rad_environment(_RadParams(root_dir=str(ROOT_DIR), configfile=str(EFFECTIVE_CONFIGFILE),
                                       python_bin=PYTHON_RADIOMICS_BIN)))
_unbound_radiomics_sentinels = invalidate_unbound_outputs(
    Path(RADIOMICS_CONFIG_DEPENDENCY),
    _existing_radiomics_sentinels,
    binding_field="configuration_dependency_sha256",
)
if _unbound_radiomics_sentinels:
    sys.stderr.write(
        "[rtpipeline] Invalidating "
        f"{_unbound_radiomics_sentinels} radiomics completion sentinel(s) "
        "that are not bound to the effective extraction configuration.\n"
    )


def _configuration_dependency_migration_bindings():
    dependencies = {
        ".segmentation_done": SEGMENTATION_CONFIG_DEPENDENCY,
        ".custom_models_done": CUSTOM_MODELS_CONFIG_DEPENDENCY,
        ".crop_ct_done": CROP_CT_CONFIG_DEPENDENCY,
        ".dvh_done": DVH_CONFIG_DEPENDENCY,
        ".radiomics_done": RADIOMICS_CONFIG_DEPENDENCY,
        ".radiomics_robustness_done": ROBUSTNESS_CONFIG_DEPENDENCY,
    }
    for _, _, directory in _iter_course_dirs():
        for name, dependency in dependencies.items():
            candidate = directory / name
            if candidate.exists():
                yield candidate, Path(dependency)
    robustness_summary = Path(
        AGG_OUTPUTS.get(
            "radiomics_robustness",
            RESULTS_DIR / "radiomics_robustness_summary.xlsx",
        )
    )
    if robustness_summary.exists():
        yield robustness_summary, Path(ROBUSTNESS_CONFIG_DEPENDENCY)


if _CONFIG_DEPENDENCY_MIGRATION_REQUIRED:
    _migration_bindings = dict(_configuration_dependency_migration_bindings())
    _adopted_metadata = adopt_legacy_snakemake_inputs(
        ROOT_DIR, _migration_bindings
    )
    _migration_record = {
        "schema": "rtpipeline-config-input-inventory-migration-v2",
        "affected_existing_outputs": len(_migration_bindings),
        "metadata_records_adopted": _adopted_metadata,
    }
    _migration_tmp = _CONFIG_DEPENDENCY_MIGRATION_MARKER.with_suffix(".tmp")
    _migration_tmp.write_text(
        json.dumps(_migration_record, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(_migration_tmp, _CONFIG_DEPENDENCY_MIGRATION_MARKER)
    sys.stderr.write(
        "[rtpipeline] Adopted stage configuration dependencies for "
        f"{_adopted_metadata}/{len(_migration_bindings)} existing metadata record(s).\n"
    )


AGGREGATE_RESULTS_INPUTS = {
    "manifest": _manifest_input,
    "dvh": _per_course_sentinels(".dvh_done"),
    "qc": _per_course_sentinels(".qc_done"),
    "custom": _per_course_sentinels(".custom_models_done"),
}

if list(RESULTS_DIR.glob("*.commit.json")):
    from rtpipeline.snakemake_delegate import invoke as _agg_invoke, runtime_environment as _agg_environment
    from types import SimpleNamespace as _AggParams
    _agg_invoke(python=PYTHON_MAIN, operation="validate-aggregate-resume",
        arguments=["--output-dir", str(OUTPUT_DIR)], result_dir=LOGS_DIR / "aggregate-resume",
        env=_agg_environment(_AggParams(root_dir=str(ROOT_DIR), configfile=str(EFFECTIVE_CONFIGFILE),
                                       python_bin=PYTHON_MAIN_BIN)))

AGGREGATE_RESULTS_OUTPUTS = {
    "commit": str(RESULTS_DIR / "aggregate_results.commit.json"),
    "organization_gate": str(RESULTS_DIR / "organization_gate.json"),
    "dvh": str(AGG_OUTPUTS["dvh"]),
    "dvh_parquet": str(AGG_OUTPUTS["dvh_parquet"]),
    "fractions": str(AGG_OUTPUTS["fractions"]),
    "metadata": str(AGG_OUTPUTS["metadata"]),
    "qc": str(AGG_OUTPUTS["qc"]),
}

if RADIOMICS_ENABLED:
    AGGREGATE_RESULTS_INPUTS["radiomics"] = _per_course_sentinels(".radiomics_done")
    AGGREGATE_RESULTS_OUTPUTS["radiomics"] = str(AGG_OUTPUTS["radiomics"])
    AGGREGATE_RESULTS_OUTPUTS["radiomics_mr"] = str(AGG_OUTPUTS["radiomics_mr"])
    AGGREGATE_RESULTS_OUTPUTS["radiomics_parquet"] = str(Path(AGG_OUTPUTS["radiomics"]).with_suffix(".parquet"))
    AGGREGATE_RESULTS_OUTPUTS["radiomics_denominator"] = str(RESULTS_DIR / "radiomics_denominator_ledger.json")

if CAMPAIGN_MODE:
    AGGREGATE_RESULTS_OUTPUTS["attrition"] = str(RESULTS_DIR / "campaign_attrition.csv")

ALL_EVIDENCE_OUTPUTS = list(AGGREGATE_RESULTS_OUTPUTS.values())
if ROBUSTNESS_ENABLED:
    ALL_EVIDENCE_OUTPUTS.extend([str(RESULTS_DIR / "radiomics_robustness_summary.commit.json"),
        str(RESULTS_DIR / "radiomics_robustness_summary_raw_values.parquet")])


rule all:
    input:
        *(str(path) for path in AGG_OUTPUTS.values()),
        *ALL_EVIDENCE_OUTPUTS


checkpoint organize_courses:
    input:
        configuration=ORGANIZE_CONFIG_DEPENDENCY,
        clinical_records=lambda wildcards: (
            [str(CLINICAL_PRESCRIPTION_RECORDS)]
            if CLINICAL_PRESCRIPTION_RECORDS is not None
            else []
        )
    output:
        manifest=str(COURSE_MANIFEST)
    log:
        str(LOGS_DIR / "stage_organize.log")
    threads:
        SNAKEMAKE_THREADS
    conda:
        "envs/rtpipeline.yaml"
    params:
        python=PYTHON_MAIN,
        python_bin=PYTHON_MAIN_BIN,
        root_dir=lambda w: str(ROOT_DIR),
        configfile=str(EFFECTIVE_CONFIGFILE),
        radiomics_env=_ENV_RADIOMICS,
        dicom_root=str(DICOM_ROOT),
        output_dir=lambda w, output: str(Path(output.manifest).parents[1]),
        logs_dir=str(LOGS_DIR),
        custom_structures=CUSTOM_STRUCTURES_CONFIG,
        clinical_prescription_records=(
            str(CLINICAL_PRESCRIPTION_RECORDS)
            if CLINICAL_PRESCRIPTION_RECORDS is not None
            else ""
        ),
        prioritize_short_courses=PRIORITIZE_SHORT_COURSES
    script:
        "workflow/scripts/organize_courses.py"


_seg_params_lambda = lambda w: (
    (f"--seg-temp-dir '{SEG_TEMP_DIR}' " if SEG_TEMP_DIR else "") +
    ("--totalseg-fast " if SEG_FAST else "") +
    (f"--totalseg-timeout {SEG_TIMEOUT} " if SEG_TIMEOUT else "") +
    " ".join(f"--extra-seg-models '{m}'" for m in SEG_EXTRA_MODELS) + " " +
    (f"--totalseg-roi-subset '{SEG_ROI_SUBSET}' " if SEG_ROI_SUBSET else "") +
    (f"--totalseg-device '{SEG_DEVICE}' " if SEG_DEVICE else "") +
    ("--totalseg-force-split " if SEG_FORCE_SPLIT else "--no-totalseg-force-split ") +
    ("--totalseg-allow-fallback " if SEG_ALLOW_FALLBACK else "") +
    (f"--totalseg-nr-thr-resamp {SEG_NR_THR_RESAMP} " if SEG_NR_THR_RESAMP else "") +
    (f"--totalseg-nr-thr-saving {SEG_NR_THR_SAVING} " if SEG_NR_THR_SAVING else "") +
    (f"--totalseg-num-proc-pre {SEG_NUM_PROC_PRE} " if SEG_NUM_PROC_PRE else "") +
    (f"--totalseg-num-proc-export {SEG_NUM_PROC_EXPORT} " if SEG_NUM_PROC_EXPORT else "") +
    (f"--seg-workers {max(1, SEG_MAX_WORKERS)} " if SEG_MAX_WORKERS else "") +
    ("--force-segmentation" if SEG_FORCE_SEGMENTATION else "")
)

rule segmentation_course:
    input:
        manifest=_course_manifest_input,
        organized=_organized_input,
        configuration=SEGMENTATION_CONFIG_DEPENDENCY
    output:
        sentinel=SEGMENTATION_SENTINEL_PATTERN
    log:
        str(LOGS_DIR / "segmentation" / "{patient}_{course}.log")
    threads:
        4
    resources:
        seg_workers=1
    conda:
        "envs/rtpipeline.yaml"
    params:
        stage="segmentation",
        campaign_mode=CAMPAIGN_MODE,
        enabled=bool(SEG_CONFIG.get("enabled", True)),
        extra_args=_seg_params_lambda,
        python=(
            CONTAINER_MAIN_PYTHON
            if config.get("container_mode", False)
            else PYTHON_MAIN
        ),
        python_bin=(
            CONTAINER_MAIN_BIN
            if config.get("container_mode", False)
            else PYTHON_MAIN_BIN
        ),
        root_dir=lambda w: str(ROOT_DIR),
        configfile=str(EFFECTIVE_CONFIGFILE),
        radiomics_env=_ENV_RADIOMICS,
        dicom_root=str(DICOM_ROOT),
        output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
        logs_dir=str(LOGS_DIR),
        custom_structures=CUSTOM_STRUCTURES_CONFIG
    script:
        "workflow/scripts/run_course_stage.py"


_custom_params_lambda = lambda w: (
    (f"--custom-models-root '{CUSTOM_MODELS_ROOT}' " if CUSTOM_MODELS_ROOT else "") +
    " ".join(f"--custom-model '{m}'" for m in CUSTOM_MODELS_SELECTED) + " " +
    ("--force-custom-models " if CUSTOM_MODELS_FORCE else "") +
    (f"--custom-model-workers {max(1, CUSTOM_MODELS_WORKERS)} " if CUSTOM_MODELS_WORKERS else "") +
    (f"--nnunet-predict '{CUSTOM_MODELS_PREDICT}' " if CUSTOM_MODELS_PREDICT else "") +
    (f"--custom-model-conda-activate '{CUSTOM_MODELS_CONDA}' " if CUSTOM_MODELS_CONDA else "") +
    ("--purge-custom-model-weights " if not CUSTOM_MODELS_RETAIN else "") +
    # Only present when RTsegmentator runs without local models, so params for
    # existing projects are unchanged.
    ("--disable-local-custom-models " if RTSEG_ENABLED and not CUSTOM_MODELS_ENABLED else "")
)

if config.get("container_mode", False):
    rule segmentation_custom_models:
        input:
            manifest=_course_manifest_input,
            segmentation=SEGMENTATION_SENTINEL_PATTERN,
            configuration=CUSTOM_MODELS_CONFIG_DEPENDENCY
        output:
            sentinel=CUSTOM_SEG_SENTINEL_PATTERN
        log:
            str(LOGS_DIR / "segmentation_custom" / "{patient}_{course}.log")
        threads:
            4
        resources:
            custom_seg_workers=1
        conda:
            "envs/rtpipeline.yaml"
        params:
            stage="segmentation_custom",
            campaign_mode=CAMPAIGN_MODE,
            enabled=CUSTOM_STAGE_ENABLED,
            extra_args=_custom_params_lambda,
            python=CONTAINER_MAIN_PYTHON,
            python_bin=CONTAINER_MAIN_BIN,
            root_dir=lambda w: str(ROOT_DIR),
            configfile=str(EFFECTIVE_CONFIGFILE),
            radiomics_env=_ENV_RADIOMICS,
            dicom_root=str(DICOM_ROOT),
            output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
            logs_dir=str(LOGS_DIR),
            custom_structures=""
        script:
            "workflow/scripts/run_course_stage.py"
else:
    rule segmentation_custom_models:
        input:
            manifest=_course_manifest_input,
            segmentation=SEGMENTATION_SENTINEL_PATTERN,
            configuration=CUSTOM_MODELS_CONFIG_DEPENDENCY
        output:
            sentinel=CUSTOM_SEG_SENTINEL_PATTERN
        log:
            str(LOGS_DIR / "segmentation_custom" / "{patient}_{course}.log")
        threads:
            4
        resources:
            custom_seg_workers=1
        conda:
            "envs/rtpipeline.yaml"
        params:
            stage="segmentation_custom",
            campaign_mode=CAMPAIGN_MODE,
            enabled=CUSTOM_STAGE_ENABLED,
            extra_args=_custom_params_lambda,
            python=PYTHON_MAIN,
            python_bin=PYTHON_MAIN_BIN,
            root_dir=lambda w: str(ROOT_DIR),
            configfile=str(EFFECTIVE_CONFIGFILE),
            radiomics_env=_ENV_RADIOMICS,
            dicom_root=str(DICOM_ROOT),
            output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
            logs_dir=str(LOGS_DIR),
            custom_structures=""
        script:
            "workflow/scripts/run_course_stage.py"


rule crop_ct_course:
    input:
        manifest=_course_manifest_input,
        segmentation=SEGMENTATION_SENTINEL_PATTERN,
        custom=CUSTOM_SEG_SENTINEL_PATTERN,
        configuration=CROP_CT_CONFIG_DEPENDENCY
    output:
        sentinel=CROP_CT_SENTINEL_PATTERN
    log:
        str(LOGS_DIR / "crop_ct" / "{patient}_{course}.log")
    threads:
        CROP_CT_RULE_THREADS
    conda:
        "envs/rtpipeline.yaml"
    params:
        campaign_mode=CAMPAIGN_MODE,
        stage="crop_ct",
        enabled=CT_CROPPING_ENABLED,
        python=PYTHON_MAIN,
        python_bin=PYTHON_MAIN_BIN,
        root_dir=lambda w: str(ROOT_DIR),
        configfile=str(EFFECTIVE_CONFIGFILE),
        radiomics_env=_ENV_RADIOMICS,
        dicom_root=str(DICOM_ROOT),
        output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
        logs_dir=str(LOGS_DIR),
        custom_structures=""
    script:
        "workflow/scripts/run_course_stage.py"





rule dvh_course:
    input:
        manifest=_course_manifest_input,
        segmentation=SEGMENTATION_SENTINEL_PATTERN,
        custom=CUSTOM_SEG_SENTINEL_PATTERN,
        crop=CROP_CT_SENTINEL_PATTERN,
        configuration=DVH_CONFIG_DEPENDENCY
    output:
        sentinel=DVH_SENTINEL_PATTERN
    log:
        str(LOGS_DIR / "dvh" / "{patient}_{course}.log")
    threads:
        DVH_RULE_THREADS
    conda:
        "envs/rtpipeline.yaml"
    params:
        campaign_mode=_DVH_RULE_PARAMETERS["campaign_mode"],
        stage=_DVH_RULE_PARAMETERS["stage"],
        python=_DVH_RULE_PARAMETERS["python"],
        python_bin=_DVH_RULE_PARAMETERS["python_bin"],
        root_dir=_DVH_RULE_PARAMETERS["root_dir"],
        configfile=_DVH_RULE_PARAMETERS["configfile"],
        radiomics_env=_ENV_RADIOMICS,
        dicom_root=_DVH_RULE_PARAMETERS["dicom_root"],
        output_dir=_DVH_RULE_PARAMETERS["output_dir"],
        logs_dir=_DVH_RULE_PARAMETERS["logs_dir"],
        custom_structures=_DVH_RULE_PARAMETERS["custom_structures"]
    script:
        "workflow/scripts/run_course_stage.py"


_radiomics_input_dict = {
    "manifest": _course_manifest_input,
    "segmentation": SEGMENTATION_SENTINEL_PATTERN,
    "custom": CUSTOM_SEG_SENTINEL_PATTERN,
    "crop": CROP_CT_SENTINEL_PATTERN,
    # DVH owns the locked main-runtime RS_custom build.
    "dvh": DVH_SENTINEL_PATTERN,
    "configuration": RADIOMICS_CONFIG_DEPENDENCY,
}

_radiomics_params_lambda = lambda w: (
    ("--sequential-radiomics " if RADIOMICS_SEQUENTIAL else "") +
    (f"--radiomics-task-timeout {RADIOMICS_TASK_TIMEOUT} " if RADIOMICS_TASK_TIMEOUT else "") +
    (f"--radiomics-params '{RADIOMICS_PARAMS}' " if RADIOMICS_PARAMS else "") +
    (f"--radiomics-params-mr '{RADIOMICS_PARAMS_MR}' " if RADIOMICS_PARAMS_MR else "") +
    (f"--radiomics-max-voxels {RADIOMICS_MAX_VOXELS} " if RADIOMICS_MAX_VOXELS else "") +
    (
        f"--radiomics-max-resampled-bbox-voxels {RADIOMICS_MAX_RESAMPLED_BBOX_VOXELS} "
        if RADIOMICS_MAX_RESAMPLED_BBOX_VOXELS else ""
    ) +
    (f"--radiomics-min-voxels {RADIOMICS_MIN_VOXELS} " if RADIOMICS_MIN_VOXELS else "") +
    " ".join(f"--radiomics-skip-roi '{roi}'" for roi in RADIOMICS_SKIP_ROIS) + " " +
    (f"--custom-structures '{CUSTOM_STRUCTURES_CONFIG}'" if CUSTOM_STRUCTURES_CONFIG else "")
)

if config.get("container_mode", False):
    rule radiomics_course:
        input:
            **_radiomics_input_dict
        output:
            sentinel=RADIOMICS_SENTINEL_PATTERN
        log:
            str(LOGS_DIR / "radiomics" / "{patient}_{course}.log")
        threads:
            RAD_RULE_THREADS
        resources:
            radiomics_workers=1  # Serialize radiomics jobs to avoid nested parallelization
        conda:
            "envs/rtpipeline-radiomics.yaml"
        params:
            stage="radiomics",
            campaign_mode=CAMPAIGN_MODE,
            extra_args=_radiomics_params_lambda,
            python=CONTAINER_RADIOMICS_PYTHON,
            python_bin="",
            root_dir=lambda w: str(ROOT_DIR),
            configfile=str(EFFECTIVE_CONFIGFILE),
            radiomics_env=_ENV_RADIOMICS,
            dicom_root=str(DICOM_ROOT),
            output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
            logs_dir=str(LOGS_DIR),
            custom_structures="",
        script:
            "workflow/scripts/run_course_stage.py"
else:
    rule radiomics_course:
        input:
            **_radiomics_input_dict
        output:
            sentinel=RADIOMICS_SENTINEL_PATTERN
        log:
            str(LOGS_DIR / "radiomics" / "{patient}_{course}.log")
        threads:
            RAD_RULE_THREADS
        resources:
            radiomics_workers=1  # Serialize radiomics jobs to avoid nested parallelization
        conda:
            "envs/rtpipeline-radiomics.yaml"
        params:
            stage="radiomics",
            campaign_mode=CAMPAIGN_MODE,
            extra_args=_radiomics_params_lambda,
            python=PYTHON_RADIOMICS,
            python_bin=PYTHON_RADIOMICS_BIN,
            root_dir=lambda w: str(ROOT_DIR),
            configfile=str(EFFECTIVE_CONFIGFILE),
            radiomics_env=_ENV_RADIOMICS,
            dicom_root=str(DICOM_ROOT),
            output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
            logs_dir=str(LOGS_DIR),
            custom_structures="",
        script:
            "workflow/scripts/run_course_stage.py"


rule qc_course:
    input:
        manifest=_course_manifest_input,
        segmentation=SEGMENTATION_SENTINEL_PATTERN,
        crop=CROP_CT_SENTINEL_PATTERN,
        configuration=QC_CONFIG_DEPENDENCY
    output:
        sentinel=QC_SENTINEL_PATTERN
    log:
        str(LOGS_DIR / "qc" / "{patient}_{course}.log")
    threads:
        1
    conda:
        "envs/rtpipeline.yaml"
    params:
        campaign_mode=CAMPAIGN_MODE,
        stage="qc",
        python=PYTHON_MAIN,
        python_bin=PYTHON_MAIN_BIN,
        root_dir=lambda w: str(ROOT_DIR),
        configfile=str(EFFECTIVE_CONFIGFILE),
        radiomics_env=_ENV_RADIOMICS,
        dicom_root=str(DICOM_ROOT),
        output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
        logs_dir=str(LOGS_DIR),
        custom_structures=""
    script:
        "workflow/scripts/run_course_stage.py"



_robustness_input_dict = {
    "manifest": _course_manifest_input,
    "dvh": DVH_SENTINEL_PATTERN,
    "radiomics": RADIOMICS_SENTINEL_PATTERN,
    "configuration": ROBUSTNESS_CONFIG_DEPENDENCY,
}

if config.get("container_mode", False):
    rule radiomics_robustness_course:
        input:
            **_robustness_input_dict
        output:
            sentinel=RADIOMICS_ROBUSTNESS_SENTINEL_PATTERN
        log:
            str(LOGS_DIR / "radiomics_robustness" / "{patient}_{course}.log")
        threads:
            ROBUSTNESS_RULE_THREADS
        resources:
            robustness_workers=1  # Serialize robustness jobs like radiomics
        conda:
            "envs/rtpipeline-radiomics.yaml"
        params:
            enabled=str(ROBUSTNESS_ENABLED),
            campaign_mode=CAMPAIGN_MODE,
            campaign_mode_flag=("--campaign-mode" if CAMPAIGN_MODE else ""),
            config=str(EFFECTIVE_CONFIGFILE),
            python=CONTAINER_RADIOMICS_PYTHON,
            root_dir=lambda w: str(ROOT_DIR),
            output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
            course_dir=lambda w, output: str(Path(output.sentinel).parent),
            parquet=lambda w, output: str(
                Path(output.sentinel).parent / "radiomics_robustness_ct.parquet"
            )
        shell:
            """
            mkdir -p $(dirname {output.sentinel})
            rm -f {output.sentinel}
            mkdir -p $(dirname {log})

            if [ "{params.enabled}" = "False" ]; then
                # The receipt was removed above, so a course whose robustness
                # was switched off retains no earlier success. The "disabled"
                # marker certifies no outcome, and every consumer refuses it.
                echo "disabled" > {output.sentinel}
                exit 0
            fi

            # The custom artifact is owned by DVH even when radiomics is disabled.
            if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/run_course_stage.py" --require-upstream "{input.dvh}" --label dvh --allowed-statuses ok disabled; then
                if [ "{params.campaign_mode}" = "True" ]; then
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-upstream \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}" --upstream dvh; then
                        rm -f {output.sentinel}
                        exit 1
                    fi
                    exit 0
                fi
                echo "Robustness cannot run because upstream DVH failed: {input.dvh}" >&2
                exit 1
            fi

            # A not-applicable radiomics completion (no planning CT) passes this
            # gate; the CLI revalidates it and completes as not applicable.
            if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/run_course_stage.py" --require-upstream "{input.radiomics}" --label radiomics --allowed-statuses ok not_applicable; then
                if [ "{params.campaign_mode}" = "True" ]; then
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-upstream \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}"; then
                        rm -f {output.sentinel}
                        echo "Campaign-mode robustness closure could not record upstream_radiomics_failed" >&2
                        exit 1
                    fi
                    echo "[campaign-mode] course {wildcards.patient}/{wildcards.course} closed at stage radiomics_robustness; campaign continues and the ledger records the failure." >&2
                    exit 0
                fi
                rm -f {output.sentinel}
                echo "Radiomics robustness cannot run because upstream radiomics failed or is malformed: {input.radiomics}" >&2
                exit 1
            fi

            # Export worker budget for subprocess coordination
            export RTPIPELINE_MAX_WORKERS={threads}
            export RTPIPELINE_RADIOMICS_THREAD_LIMIT=1
            # BLAS thread limits to prevent internal parallelism explosion
            export OMP_NUM_THREADS=1
            export MKL_NUM_THREADS=1
            export OPENBLAS_NUM_THREADS=1

            export LD_LIBRARY_PATH="$(dirname "$(dirname "{params.python}")")/lib:${{LD_LIBRARY_PATH:-}}"
            export PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}"
            # The CLI writes the completion receipt itself, bound to the course,
            # the run, the exact outcome, the exact output and the sidecar digest.
            # No "ok" token is echoed here: a shell exit status cannot certify
            # which course, run or outcome the step actually reached.
            if "{params.python}" -m rtpipeline.cli radiomics-robustness \
                --course-dir "{params.course_dir}" \
                --config "{params.config}" \
                --output "{params.parquet}" \
                --sentinel "{output.sentinel}" \
                --max-workers {threads} {params.campaign_mode_flag} > {log} 2>&1; then
                if [ ! -f "{output.sentinel}" ]; then
                    echo "Radiomics robustness returned success without a completion receipt: {output.sentinel}" >&2
                    exit 1
                fi
                if [ "{params.campaign_mode}" = "True" ]; then
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-complete \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}"; then
                        rm -f {output.sentinel}
                        echo "Campaign-mode robustness completion could not be validated and recorded" >&2
                        exit 1
                    fi
                fi
            else
                # D22b: the CLI publishes a failed-extraction receipt before
                # exiting 1 in campaign mode. That receipt is evidence the
                # ledger close below revalidates; it must NOT be removed
                # here. Outside campaign mode there is no receipt by design.
                if [ "{params.campaign_mode}" = "True" ]; then
                    # NB3: carry the exception class into the ledger detail
                    # so attrition tells OOM apart from structural failures.
                    # Falls back to the bare constant when the log names no
                    # class; the anchored token cannot match anything else.
                    failure_class=$(grep -o 'ROBUSTNESS_FAILURE_CLASS=[A-Za-z_][A-Za-z0-9_]*' "{log}" 2>/dev/null | tail -n 1 | cut -d= -f2 || true)
                    failure_detail="robustness_extraction_failed"
                    if [ -n "$failure_class" ]; then
                        failure_detail="robustness_extraction_failed:$failure_class"
                    fi
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-failed \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}" \
                        --detail "$failure_detail"; then
                        rm -f {output.sentinel}
                        echo "Campaign-mode robustness closure could not record robustness_extraction_failed" >&2
                        exit 1
                    fi
                    echo "[campaign-mode] course {wildcards.patient}/{wildcards.course} closed at stage radiomics_robustness; campaign continues and the ledger records the failure." >&2
                    exit 0
                fi
                rm -f {output.sentinel}
                echo "Radiomics robustness failed; see {log}" >&2
                exit 1
            fi
            """
else:
    rule radiomics_robustness_course:
        input:
            **_robustness_input_dict
        output:
            sentinel=RADIOMICS_ROBUSTNESS_SENTINEL_PATTERN
        log:
            str(LOGS_DIR / "radiomics_robustness" / "{patient}_{course}.log")
        threads:
            ROBUSTNESS_RULE_THREADS
        resources:
            robustness_workers=1  # Serialize robustness jobs like radiomics
        conda:
            "envs/rtpipeline-radiomics.yaml"
        params:
            enabled=str(ROBUSTNESS_ENABLED),
            campaign_mode=CAMPAIGN_MODE,
            campaign_mode_flag=("--campaign-mode" if CAMPAIGN_MODE else ""),
            config=str(EFFECTIVE_CONFIGFILE),
            python=PYTHON_RADIOMICS,
            python_bin=PYTHON_RADIOMICS_BIN,
            root_dir=lambda w: str(ROOT_DIR),
            output_dir=lambda w, output: str(Path(output.sentinel).parents[2]),
            course_dir=lambda w, output: str(Path(output.sentinel).parent),
            parquet=lambda w, output: str(
                Path(output.sentinel).parent / "radiomics_robustness_ct.parquet"
            )
        shell:
            """
            mkdir -p $(dirname {output.sentinel})
            rm -f {output.sentinel}
            mkdir -p $(dirname {log})

            if [ "{params.enabled}" = "False" ]; then
                # The receipt was removed above, so a course whose robustness
                # was switched off retains no earlier success. The "disabled"
                # marker certifies no outcome, and every consumer refuses it.
                echo "disabled" > {output.sentinel}
                exit 0
            fi

            # The custom artifact is owned by DVH even when radiomics is disabled.
            if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/run_course_stage.py" --require-upstream "{input.dvh}" --label dvh --allowed-statuses ok disabled; then
                if [ "{params.campaign_mode}" = "True" ]; then
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-upstream \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}" --upstream dvh; then
                        rm -f {output.sentinel}
                        exit 1
                    fi
                    exit 0
                fi
                echo "Robustness cannot run because upstream DVH failed: {input.dvh}" >&2
                exit 1
            fi

            # A not-applicable radiomics completion (no planning CT) passes this
            # gate; the CLI revalidates it and completes as not applicable.
            if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/run_course_stage.py" --require-upstream "{input.radiomics}" --label radiomics --allowed-statuses ok not_applicable; then
                if [ "{params.campaign_mode}" = "True" ]; then
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-upstream \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}"; then
                        rm -f {output.sentinel}
                        echo "Campaign-mode robustness closure could not record upstream_radiomics_failed" >&2
                        exit 1
                    fi
                    echo "[campaign-mode] course {wildcards.patient}/{wildcards.course} closed at stage radiomics_robustness; campaign continues and the ledger records the failure." >&2
                    exit 0
                fi
                rm -f {output.sentinel}
                echo "Radiomics robustness cannot run because upstream radiomics failed or is malformed: {input.radiomics}" >&2
                exit 1
            fi

            # Export worker budget for subprocess coordination
            export RTPIPELINE_MAX_WORKERS={threads}
            export RTPIPELINE_RADIOMICS_THREAD_LIMIT=1
            # BLAS thread limits to prevent internal parallelism explosion
            export OMP_NUM_THREADS=1
            export MKL_NUM_THREADS=1
            export OPENBLAS_NUM_THREADS=1

            export PATH="{params.python_bin}:$PATH"
            export LD_LIBRARY_PATH="$(dirname "{params.python_bin}")/lib:${{LD_LIBRARY_PATH:-}}"
            export PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}"
            # The CLI writes the completion receipt itself, bound to the course,
            # the run, the exact outcome, the exact output and the sidecar digest.
            # No "ok" token is echoed here: a shell exit status cannot certify
            # which course, run or outcome the step actually reached.
            if "{params.python}" -m rtpipeline.cli radiomics-robustness \
                --course-dir "{params.course_dir}" \
                --config "{params.config}" \
                --output "{params.parquet}" \
                --sentinel "{output.sentinel}" \
                --max-workers {threads} {params.campaign_mode_flag} > {log} 2>&1; then
                if [ ! -f "{output.sentinel}" ]; then
                    echo "Radiomics robustness returned success without a completion receipt: {output.sentinel}" >&2
                    exit 1
                fi
                if [ "{params.campaign_mode}" = "True" ]; then
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-complete \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}"; then
                        rm -f {output.sentinel}
                        echo "Campaign-mode robustness completion could not be validated and recorded" >&2
                        exit 1
                    fi
                fi
            else
                # D22b: the CLI publishes a failed-extraction receipt before
                # exiting 1 in campaign mode. That receipt is evidence the
                # ledger close below revalidates; it must NOT be removed
                # here. Outside campaign mode there is no receipt by design.
                if [ "{params.campaign_mode}" = "True" ]; then
                    # NB3: carry the exception class into the ledger detail
                    # so attrition tells OOM apart from structural failures.
                    # Falls back to the bare constant when the log names no
                    # class; the anchored token cannot match anything else.
                    failure_class=$(grep -o 'ROBUSTNESS_FAILURE_CLASS=[A-Za-z_][A-Za-z0-9_]*' "{log}" 2>/dev/null | tail -n 1 | cut -d= -f2 || true)
                    failure_detail="robustness_extraction_failed"
                    if [ -n "$failure_class" ]; then
                        failure_detail="robustness_extraction_failed:$failure_class"
                    fi
                    if ! PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" "{params.root_dir}/workflow/scripts/campaign_ledger.py" close-robustness-failed \
                        --output-dir "{params.output_dir}" \
                        --patient "{wildcards.patient}" \
                        --course "{wildcards.course}" \
                        --sentinel "{output.sentinel}" \
                        --log-path "{log}" \
                        --detail "$failure_detail"; then
                        rm -f {output.sentinel}
                        echo "Campaign-mode robustness closure could not record robustness_extraction_failed" >&2
                        exit 1
                    fi
                    echo "[campaign-mode] course {wildcards.patient}/{wildcards.course} closed at stage radiomics_robustness; campaign continues and the ledger records the failure." >&2
                    exit 0
                fi
                rm -f {output.sentinel}
                echo "Radiomics robustness failed; see {log}" >&2
                exit 1
            fi
            """



rule aggregate_radiomics_robustness:
    input:
        manifest=_manifest_input,
        robustness=_per_course_sentinels(".radiomics_robustness_done"),
        configuration=ROBUSTNESS_CONFIG_DEPENDENCY
    output:
        summary=str(AGG_OUTPUTS.get("radiomics_robustness", RESULTS_DIR / "radiomics_robustness_summary.xlsx")),
        raw=str(RESULTS_DIR / "radiomics_robustness_summary_raw_values.parquet"),
        commit=str(RESULTS_DIR / "radiomics_robustness_summary.commit.json")
    log:
        str(LOGS_DIR / "aggregate_radiomics_robustness.log")
    threads:
        AGG_THREADS_RESERVED
    params:
        output_dir=lambda w, output: str(Path(output.summary).parent.parent),
        root_dir=lambda w, input: str(ROOT_DIR),
        configfile=str(EFFECTIVE_CONFIGFILE),
        robustness_enabled=ROBUSTNESS_ENABLED,
        campaign_mode=CAMPAIGN_MODE,
        campaign_require_all_courses=CAMPAIGN_REQUIRE_ALL_COURSES,
        campaign_min_completion_fraction=CAMPAIGN_MIN_COMPLETION_FRACTION,
        # The nominal cohort result is a pair. Its raw-value name is bound to
        # rtpipeline.radiomics_robustness.robustness_cohort_output_paths, which
        # is not imported here: this rule must stay parseable in the main
        # environment, so a test keeps the two names in step instead.
        raw_values=lambda w, output: str(
            Path(output.summary).parent
            / (Path(output.summary).stem + "_raw_values.parquet")
        ),
        python=PYTHON_MAIN,
        python_bin=PYTHON_MAIN_BIN
    conda:
        "envs/rtpipeline.yaml"
    shell:
        """
        set -euo pipefail
        mkdir -p $(dirname {log})
        mkdir -p $(dirname {output.summary})

        export PATH="{params.python_bin}:$PATH"
        if [ "{params.robustness_enabled}" != "True" ]; then
            # A disabled robustness configuration produces no cohort result.
            # Writing a blank workbook here published an empty *successful*
            # summary for an analysis that never ran, and left the previous
            # attempt's raw Parquet standing beside it. Asking for this target
            # explicitly while robustness is off is a request the workflow
            # cannot honour, so it fails and withdraws the nominal pair.
            #
            # A normal full-workflow run with robustness disabled never reaches
            # this branch: rule all takes its inputs from AGG_OUTPUTS, which
            # carries "radiomics_robustness" only when ROBUSTNESS_ENABLED.
            rm -f "{output.summary}" "{params.raw_values}"
            echo "Radiomics robustness is disabled; refusing to publish a cohort summary for an analysis that did not run" > {log}
            cat {log} >&2
            exit 1
        fi

        # The manifest is the authority for which courses exist. Nothing here
        # discovers a course by scanning the output tree: a directory no
        # manifest entry names was never validated, and a manifest course whose
        # receipt is missing is a missing course, not an absent one. The CLI
        # revalidates every receipt, sidecar and table digest itself.
        PYTHONPATH="{params.root_dir}:${{PYTHONPATH:-}}" "{params.python}" -m rtpipeline.cli radiomics-robustness-aggregate \
            --manifest {input.manifest} \
            --output-root {params.output_dir} \
            --workers {threads} \
            --output {output.summary} \
            --config {params.configfile} \
            > {log} 2>&1
        """



rule aggregate_results:
    input:
        **AGGREGATE_RESULTS_INPUTS
    output:
        **AGGREGATE_RESULTS_OUTPUTS
    log:
        str(LOGS_DIR / "aggregate_results.log")
    threads:
        AGG_THREADS_RESERVED
    conda:
        "envs/rtpipeline.yaml"
    params:
        python=PYTHON_MAIN,
        python_bin=PYTHON_MAIN_BIN,
        root_dir=lambda w: str(ROOT_DIR),
        configfile=str(EFFECTIVE_CONFIGFILE),
        radiomics_env=_ENV_RADIOMICS,
        output_dir=lambda w, input: str(Path(input.manifest).parents[1]),
        results_dir=lambda w, output: str(Path(output.dvh).parent),
        radiomics_enabled=RADIOMICS_ENABLED,
        campaign_mode=CAMPAIGN_MODE,
        campaign_min_completion_fraction=CAMPAIGN_MIN_COMPLETION_FRACTION,
        campaign_require_all_courses=CAMPAIGN_REQUIRE_ALL_COURSES,
    script:
        "workflow/scripts/aggregate_results.py"


rule generate_report:
    input:
        *(str(path) for path in AGG_OUTPUTS.values())
    output:
        "pipeline_report.html"
    log:
        str(LOGS_DIR / "report.log")
    run:
        shell(f"snakemake --report {{output}} --configfile {EFFECTIVE_CONFIGFILE}")
