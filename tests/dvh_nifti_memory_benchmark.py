"""Reproduce the WS624-P2 synthetic, per-course DVH memory measurements.

With the repository on PYTHONPATH, prepare one catalog at each CT scale.
Run the benchmark using the selected checkout on PYTHONPATH and "sample"
under a shell with "ulimit -v 8388608". Keep preparations outside the timed
process. Each case must have a fresh DVH output directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time


TREATMENT_ROIS = {
    "iliac_artery_left": ((290, 248, 188), (58, 6, 7)),
    "iliac_artery_right": ((290, 248, 324), (58, 6, 7)),
    "iliac_vena_left": ((295, 256, 182), (58, 10, 9)),
    "iliac_vena_right": ((295, 256, 330), (58, 10, 9)),
    "sacrum": ((290, 316, 256), (60, 29, 49)),
    "hip_left": ((274, 267, 162), (82, 67, 47)),
    "hip_right": ((274, 267, 350), (82, 67, 47)),
    "vertebrae_S1": ((325, 301, 256), (17, 26, 31)),
    "colon": ((358, 224, 203), (79, 27, 32)),
    "small_bowel": ((384, 224, 256), (68, 61, 75)),
    "duodenum": ((434, 241, 275), (37, 23, 27)),
}


def prepare(root, scale, cases):
    import numpy as np
    from test_dvh_nifti_memory import make_course, write_mask

    shape = (300 // scale, 512 // scale, 512 // scale)
    spacing = (scale, scale, 2 * scale)
    course, ct, _, _ = make_course(root / "template", shape, spacing=spacing,
                                    dose_shape=(201, 172, 172), dose_spacing=(3, 3, 3),
                                    dose_factor=40)
    catalog = root / "catalog"
    catalog.mkdir()
    mask = np.zeros(shape, dtype=np.uint8)
    rng = np.random.default_rng(624)
    specifications = dict(TREATMENT_ROIS)
    for i in range(120 - len(specifications)):
        center = rng.uniform((85, 145, 130), (510, 365, 382))
        radii = rng.uniform((10, 9, 8), (60, 48, 55))
        specifications[f"roi_{i:03d}"] = (center, radii)

    mask_paths = []
    zyx_spacing = spacing[::-1]
    for name, (center, radii) in specifications.items():
        box = tuple(slice(max(0, int((c-r)//step)), min(n, int((c+r)//step)+1))
                    for c, r, step, n in zip(center, radii, zyx_spacing, shape))
        grid = np.ogrid[box]
        ellipsoid = sum(((indices * step - c) / r)**2
                        for indices, step, c, r in zip(grid, zyx_spacing, center, radii)) <= 1
        mask.fill(0)
        mask[box] = ellipsoid
        path = catalog / f"{name}.nii.gz"
        write_mask(path, mask, ct)
        mask_paths.append(path)

    for key in cases:
        count = int(key.rsplit("-", 1)[-1])
        assert len(TREATMENT_ROIS) <= count <= len(mask_paths)
        target = root / key / course.parent.name / course.name
        shutil.copytree(course, target, copy_function=os.link)
        seg = target / "Segmentation_TotalSegmentator"
        seg.mkdir()
        for path in mask_paths[:count]:
            (seg / path.name).hardlink_to(path)


def run(root, config, threads):
    import pandas as pd
    from rtpipeline import dvh

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.info("DVH producer is %s", dvh.__file__)
    assert not (root / ".dvh").exists(), "benchmark requires a fresh course"
    assert dvh.dvh_for_course(root, config, parallel_workers=threads)
    table = pd.read_parquet(root / "dvh_metrics.parquet")
    automatic = len(list((root / "Segmentation_TotalSegmentator").glob("*.nii.gz")))
    direct = table["Segmentation_Source"].eq("NIfTI_Direct")
    derived = table["structure_provenance_type"].eq("DERIVED_NIFTI_MASK")
    assert int((direct & ~derived).sum()) == automatic
    assert int((direct & derived).sum()) == 5
    print(json.dumps({"automatic_masks": automatic, "derived_masks": 5,
                      "total_rows": len(table), "dvh_threads": threads}))


def _sample_rss(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def sample(output, command):
    start = time.monotonic()
    with subprocess.Popen(["/usr/bin/time", "-v", "-o", str(output) + ".time", *command]) as running:
        peak, count = 0, 0
        children = Path(f"/proc/{running.pid}/task/{running.pid}/children")
        pid = None
        while running.poll() is None:
            try:
                if pid is None:
                    candidates = children.read_text().split()
                    if candidates:
                        pid = int(candidates[0])
                if pid is not None:
                    rss = _sample_rss(pid)
                    if rss:
                        count += 1
                        peak = max(peak, rss)
            except (FileNotFoundError, ProcessLookupError):
                pass
            time.sleep(.2)
        report = {"peak_kib_0_2s": peak, "samples": count,
                  "monitor_elapsed_seconds": time.monotonic() - start, "returncode": running.returncode}
        Path(str(output) + ".json").write_text(json.dumps(report) + "\n")
        if not peak:
            raise RuntimeError("VmRSS was not sampled")
        return running.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    prep = tasks.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("scale", type=int, choices=(1, 2))
    prep.add_argument("cases", nargs="+")
    measure = tasks.add_parser("run")
    measure.add_argument("course", type=Path)
    measure.add_argument("config", type=Path)
    measure.add_argument("--threads", type=int, default=1)
    monitor = tasks.add_parser("sample")
    monitor.add_argument("output", type=Path)
    monitor.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.root, args.scale, args.cases)
    elif args.task == "run":
        run(args.course, args.config, args.threads)
    else:
        return sample(args.output, args.command)


if __name__ == "__main__":
    raise SystemExit(main())
