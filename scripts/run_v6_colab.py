"""End-to-End Unattended v6 Colab GPU Runner for Paper #1 (Tests + NB02..NB06 + nbconvert 01..06)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fpcsw import (
    CheckpointManager,
    RunLogger,
    configure_deterministic_precision,
    configure_single_thread_blas,
    detect_hardware_profile,
    setup_colab_workspace,
    sync_to_drive,
)
from papers.paper1_gait.stage_runners_v6 import (
    run_nb02_v6_preprocessing,
    run_nb03_v6_baselines,
    run_nb04_v6_novel_algorithms,
    run_nb05_v6_cross_hospital_and_cgsw,
    run_nb06_v6_tables_figures_and_report,
)


def main() -> None:
    t_all = time.time()
    configure_single_thread_blas()
    configure_deterministic_precision(42)

    hw = detect_hardware_profile()
    paths = setup_colab_workspace(drive_project_relpath="MyDrive/neuro_phd_suite")
    ckpt = CheckpointManager(paths["checkpoints"], paths["drive_checkpoints"])
    logger = RunLogger(
        paths["results"] / "logs" / "execution_log_v6.jsonl",
        paths["drive_results"] / "logs" / "execution_log_v6.jsonl",
    )

    print("=== HARDWARE PROFILE ===", flush=True)
    print(json.dumps(hw.to_dict(), indent=2), flush=True)

    # 0. Verify all 9 unit tests INCLUDING PyTorch SO3-SW-HNet on GPU!
    print("\n=== [0/6] RUNNING FULL V6 UNIT TESTS (INCLUDING PYTORCH GPU) ===", flush=True)
    ut = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(REPO_ROOT / "tests"), "-v"],
        check=False,
    )
    if ut.returncode != 0:
        raise RuntimeError(f"v6 unit tests failed with exit code {ut.returncode}")

    timings: dict[str, float] = {}

    # 1. NB02 v6: Canonical SO(3) + Rotated Jerk + Fixed PADS + Track B + Mobilise-D RemoteZip
    print("\n=== [1/6] NB02_V6: PREPROCESSING & MOBILISE-D STREAMING ===", flush=True)
    t0 = time.time()
    s2 = run_nb02_v6_preprocessing(paths, hw, ckpt, logger, force_recompute=False, include_mobilise_d=True)
    timings["nb02_v6_s"] = round(time.time() - t0, 1)
    print("NB02_V6 DONE:", json.dumps(s2, indent=2), flush=True)

    # 2. NB03 v6: Faithful 10-Seed SOTA Baselines + Multi-Scale PADS BOSS
    print("\n=== [2/6] NB03_V6: FAITHFUL 10-SEED SOTA BASELINES ===", flush=True)
    t0 = time.time()
    s3 = run_nb03_v6_baselines(paths, hw, ckpt, logger, seeds=tuple(range(42, 52)), epochs=30)
    timings["nb03_v6_s"] = round(time.time() - t0, 1)
    print("NB03_V6 Track A AUROCs:", {k: round(v["pd_vs_all_auroc"], 4) for k, v in s3["track_a_baselines"].items()}, flush=True)

    # 3. NB04 v6: 10-Seed GeoHarmonic-v6 + Ablations + Track B + 4-Arm PADS
    print("\n=== [3/6] NB04_V6: 10-SEED GEOHARMONIC-V6, ABLATIONS, TRACK B & 4-ARM PADS ===", flush=True)
    t0 = time.time()
    s4 = run_nb04_v6_novel_algorithms(paths, hw, ckpt, logger, seeds=tuple(range(42, 52)), epochs=40)
    timings["nb04_v6_s"] = round(time.time() - t0, 1)
    print("NB04_V6 Track A AUROCs:", {k: round(v["pd_vs_all_auroc"], 4) for k, v in s4["track_a_novel"].items()}, flush=True)

    # 4. NB05 v6: Brand-A->B, 3-Protocol Frozen Mobilise-D, FoG-STAR, True CV+, 10-Bin Chaibub Neto
    print("\n=== [4/6] NB05_V6: CROSS-HOSPITAL, 3-PROTOCOL MOBILISE-D, TRUE CV+ & XAI ===", flush=True)
    t0 = time.time()
    s5 = run_nb05_v6_cross_hospital_and_cgsw(paths, hw, ckpt, logger)
    timings["nb05_v6_s"] = round(time.time() - t0, 1)
    print("NB05_V6 Brand-A->B:", json.dumps(s5.get("brand_a_to_b", {}), indent=2), flush=True)
    print("NB05_V6 Mobilise-D Lab:", {k: round(v.get("auroc", float("nan")), 4) for k, v in s5["mobilise_d"]["lab"]["models"].items()}, flush=True)

    # 5. NB06 v6: 2,000-Bootstrap CIs, Holm-Bonferroni DeLong, Tables 1-4, Draw.io Fig 1 & Nature Figs 2-5
    print("\n=== [5/6] NB06_V6: TABLES 1-4, DRAW.IO FIG 1 & NATURE FIGURES 2-5 ===", flush=True)
    t0 = time.time()
    s6 = run_nb06_v6_tables_figures_and_report(paths, hw, ckpt, logger)
    timings["nb06_v6_s"] = round(time.time() - t0, 1)
    print("NB06_V6 DONE:", s6.get("report_path"), flush=True)

    # 6. Execute finalized notebooks 01..06 via nbconvert (checkpoint resume!) & sync to Drive
    print("\n=== [6/6] EXECUTING FINALIZED V6 NOTEBOOKS 01..06 VIA NBCONVERT ===", flush=True)
    t0 = time.time()
    nb_local_dir = REPO_ROOT / "notebooks" / "paper1_gait"
    in_colab = Path("/content/drive/MyDrive").exists()
    nb_drive_dir = Path("/content/drive/MyDrive/neuro_phd_suite/notebooks/paper1_gait") if in_colab else None
    if nb_drive_dir is not None:
        nb_drive_dir.mkdir(parents=True, exist_ok=True)
    nb_status: dict[str, int] = {}
    for nb_file in sorted(nb_local_dir.glob("*.ipynb")):
        print(f"  Executing {nb_file.name}...", flush=True)
        proc = subprocess.run(
            [
                sys.executable, "-m", "jupyter", "nbconvert",
                "--to", "notebook", "--execute", "--inplace",
                "--ExecutePreprocessor.timeout=1800",
                str(nb_file),
            ],
            check=False,
        )
        nb_status[nb_file.name] = proc.returncode
        print(f"  {nb_file.name}: rc={proc.returncode}", flush=True)
        if proc.returncode == 0 and nb_drive_dir is not None:
            shutil.copy2(nb_file, nb_drive_dir / nb_file.name)
    timings["nbconvert_s"] = round(time.time() - t0, 1)
    timings["total_s"] = round(time.time() - t_all, 1)

    done_payload = {
        "status": "COMPLETE",
        "hardware": hw.to_dict(),
        "timings_sec": timings,
        "nbconvert_rc": nb_status,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    done_local = paths["results"] / "logs" / "v6_done.json"
    done_local.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
    sync_to_drive(done_local, paths["drive_results"] / "logs" / "v6_done.json")

    if hasattr(os, "sync"):
        os.sync()
    time.sleep(5)
    print("\n" + json.dumps(done_payload, indent=2), flush=True)
    print("V6_PIPELINE_ALL_COMPLETE=TRUE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
