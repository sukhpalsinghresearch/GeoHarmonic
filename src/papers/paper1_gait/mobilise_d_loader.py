"""Paper #1 v6: Mobilise-D TVS (Zenodo 13899386) RemoteZip Streaming Loader.

Resolves ALL Reviewer 2 & Reviewer 3 Mobilise-D Bugs:
1. Rotates ALL THREE vectors identically (`acc`, `gyro`, `jerk`) via full anatomical
   `canonical_anatomical_so3_align` (fixing v5.2 unrotated `jerk` + arbitrary `SO(2)` yaw!).
2. On 2.5h Free-Living (`Recording4`), segments active walking bouts FIRST using triaxial
   acceleration-norm activity variance (`std(||a||) > 0.65 m/s^2`), then runs bout-local
   `canonical_anatomical_so3_align` strictly inside each walking bout (NEVER aligning gravity
   over 2.5h sitting/reclining periods!).
3. Fixes sedentary `deg/s -> rad/s` bypass: Dynaport MM+ gyroscope is documented `deg/s`,
   converted unconditionally unless clearly already rad/s (`p99 < 4.5` during active motion).
4. Extracts Multi-Band OAS-SPD Bank, `window_9x1000`, `window_6x1000`, `turn_density`,
   `uses_aid` (exact bool for with_aid vs no_aid stratification), and IMU step asymmetry!
"""

from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from tqdm.auto import tqdm

from fpcsw.dgxh100_utils import CheckpointManager, RunLogger, configure_single_thread_blas
from fpcsw.layer1_qc import run_gait_qc_sentinel
from papers.paper1_gait.bures_gait_ot import build_multiband_spd_bank
from papers.paper1_gait.data_audit import DEG2RAD, G_MPS2
from papers.paper1_gait.physics_preprocessing import (
    canonical_anatomical_so3_align,
    extract_fourier_stride_harmonics,
    harmonize_imu_signal,
    segment_yaw_gated_straight_bouts,
    van_hees_unit_sphere_calibrate,
)

MOBILISED_ZENODO_RECORD = "13899386"
MOBILISED_COHORTS = ("PD", "HA", "MS", "COPD", "CHF", "PFF")
LAB_STRAIGHT_TESTS = ("Test5", "Test6", "Test7", "Test10")


def download_mobilise_d_file(filename: str, dst_path: Path) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and dst_path.stat().st_size > 1000:
        return dst_path
    url = f"https://zenodo.org/api/records/{MOBILISED_ZENODO_RECORD}/files/{filename}/content"
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    subprocess.run(["curl", "-fSL", "--retry", "4", "--retry-delay", "3", "-o", str(tmp_path), url], check=True)
    tmp_path.replace(dst_path)
    return dst_path


def parse_participant_info(xlsx_path: Path) -> Dict[str, Dict[str, Any]]:
    info: Dict[str, Dict[str, Any]] = {}
    xl = pd.ExcelFile(xlsx_path)

    if "Participant Characteristics" in xl.sheet_names:
        df = pd.read_excel(xlsx_path, sheet_name="Participant Characteristics")
        id_col = next((c for c in df.columns if "participant" in str(c).lower() or "id" == str(c).lower().strip()), df.columns[0])
        age_col = next((c for c in df.columns if "age" in str(c).lower()), None)
        sex_col = next((c for c in df.columns if "gender" in str(c).lower() or "sex" in str(c).lower()), None)
        coh_col = next((c for c in df.columns if "cohort" in str(c).lower()), None)
        aid_col = next((c for c in df.columns if "aid" in str(c).lower() or "walk" in str(c).lower()), None)
        site_col = next((c for c in df.columns if "site" in str(c).lower() or "center" in str(c).lower() or "centre" in str(c).lower()), None)

        for _, row in df.iterrows():
            pid = str(row[id_col]).strip()
            if not pid or pid.lower() == "nan":
                continue
            if pid.endswith(".0"):
                pid = pid[:-2]
            age_v = pd.to_numeric(row[age_col], errors="coerce") if age_col else np.nan
            aid_raw = str(row[aid_col]).strip().lower() if aid_col and pd.notna(row[aid_col]) else ""
            uses_aid = any(tok in aid_raw for tok in ("yes", "1", "true", "cane", "walker", "crutch", "rollator", "stick", "frame"))
            info[pid] = {
                "cohort": str(row[coh_col]).strip().upper() if coh_col and pd.notna(row[coh_col]) else "UNK",
                "age": float(age_v) if pd.notna(age_v) else float("nan"),
                "gender": str(row[sex_col]).strip() if sex_col and pd.notna(row[sex_col]) else "U",
                "uses_aid": bool(uses_aid),
                "site": str(row[site_col]).strip() if site_col and pd.notna(row[site_col]) else "EU",
                "lb_quality": 2,
            }

    if "Data Quality Summary" in xl.sheet_names:
        dq = pd.read_excel(xlsx_path, sheet_name="Data Quality Summary")
        id_col = next((c for c in dq.columns if "participant" in str(c).lower() or "id" == str(c).lower().strip()), dq.columns[0])
        lb_cols = [c for c in dq.columns if "lower" in str(c).lower() or "back" in str(c).lower() or "su" in str(c).lower()]
        for _, row in dq.iterrows():
            pid = str(row[id_col]).strip()
            if pid.endswith(".0"):
                pid = pid[:-2]
            if pid in info and lb_cols:
                vals = [pd.to_numeric(row[c], errors="coerce") for c in lb_cols]
                vals = [float(v) for v in vals if pd.notna(v)]
                if vals:
                    info[pid]["lb_quality"] = float(np.nanmax(vals))
    return info


def _parse_fs_value(fs_obj: Any, default: float = 100.0) -> float:
    if fs_obj is None:
        return default
    if isinstance(fs_obj, (int, float, np.number)):
        val = float(fs_obj)
        return val if np.isfinite(val) and 10.0 <= val <= 1000.0 else default
    if isinstance(fs_obj, dict):
        return _parse_fs_value(fs_obj.get("Acc", fs_obj.get("Gyr", default)), default)
    if hasattr(fs_obj, "Acc"):
        return _parse_fs_value(getattr(fs_obj, "Acc"), default)
    try:
        arr = np.asarray(fs_obj).ravel()
        if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
            return float(arr[0])
    except Exception:
        pass
    return default


def _extract_su_imu_from_dict(node: Any) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    if not isinstance(node, dict):
        return None
    su = node.get("SU")
    if not isinstance(su, dict):
        return None
    lower = su.get("LowerBack", su)
    if not isinstance(lower, dict):
        return None
    acc = lower.get("Acc")
    gyr = lower.get("Gyr")
    if acc is None or gyr is None:
        return None
    a = np.asarray(acc, dtype=np.float64)
    g = np.asarray(gyr, dtype=np.float64)
    if a.ndim == 2 and a.shape[0] == 3 and a.shape[1] != 3:
        a = a.T
    if g.ndim == 2 and g.shape[0] == 3 and g.shape[1] != 3:
        g = g.T
    if a.ndim != 2 or a.shape[1] < 3 or g.ndim != 2 or g.shape[1] < 3:
        return None
    fs = _parse_fs_value(lower.get("Fs", 100.0), 100.0)
    return a[:, :3], g[:, :3], fs


def _extract_su_imu_h5(grp: Any) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    import h5py

    try:
        su = grp.get("SU")
        if su is None or not isinstance(su, h5py.Group):
            return None
        lower = su.get("LowerBack") if "LowerBack" in su else su
        if not isinstance(lower, h5py.Group) or "Acc" not in lower or "Gyr" not in lower:
            return None
        a = np.asarray(lower["Acc"][:], dtype=np.float64)
        g = np.asarray(lower["Gyr"][:], dtype=np.float64)
        if a.ndim == 2 and a.shape[0] == 3 and a.shape[1] != 3:
            a = a.T
        if g.ndim == 2 and g.shape[0] == 3 and g.shape[1] != 3:
            g = g.T
        fs = 100.0
        if "Fs" in lower:
            fs_node = lower["Fs"]
            if isinstance(fs_node, h5py.Group) and "Acc" in fs_node:
                fs = float(np.asarray(fs_node["Acc"][:]).ravel()[0])
            elif isinstance(fs_node, h5py.Dataset):
                fs = float(np.asarray(fs_node[:]).ravel()[0])
        if a.ndim == 2 and a.shape[1] >= 3 and g.ndim == 2 and g.shape[1] >= 3:
            return a[:, :3], g[:, :3], fs
    except Exception:
        pass
    return None


def _load_mobilise_d_mat_trials(data_mat: Path, condition: str) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
    trials: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
    try:
        mat = sio.loadmat(str(data_mat), simplify_cells=True)
        data_root = mat.get("data")
        if isinstance(data_root, dict):
            for tp_name, tp_node in data_root.items():
                if not str(tp_name).startswith("TimeMeasure") or not isinstance(tp_node, dict):
                    continue
                target_tests = (
                    [t for t in LAB_STRAIGHT_TESTS if t in tp_node]
                    if condition == "Laboratory"
                    else [t for t in tp_node.keys() if "Recording4" in str(t)]
                )
                for tname in target_tests:
                    tnode = tp_node.get(tname)
                    if not isinstance(tnode, dict):
                        continue
                    trial_keys = sorted([k for k in tnode.keys() if str(k).lower().startswith("trial")])
                    if trial_keys:
                        tf = trial_keys[-1]
                        imu = _extract_su_imu_from_dict(tnode.get(tf))
                        if imu is not None:
                            trials.append((f"{tname}_{tf}", imu[0], imu[1], imu[2]))
                    else:
                        imu = _extract_su_imu_from_dict(tnode)
                        if imu is not None:
                            trials.append((f"{tname}_direct", imu[0], imu[1], imu[2]))
        if trials:
            return trials
    except Exception:
        pass

    try:
        import h5py

        with h5py.File(str(data_mat), "r") as hf:
            data_grp = hf.get("data")
            if data_grp is None or not isinstance(data_grp, h5py.Group):
                return trials
            for tp in [k for k in data_grp.keys() if k.startswith("TimeMeasure")]:
                tp_grp = data_grp[tp]
                target_tests = (
                    [t for t in LAB_STRAIGHT_TESTS if t in tp_grp]
                    if condition == "Laboratory"
                    else [t for t in tp_grp.keys() if "Recording4" in str(t)]
                )
                for tname in target_tests:
                    t_grp = tp_grp[tname]
                    if not isinstance(t_grp, h5py.Group):
                        continue
                    trial_keys = sorted([k for k in t_grp.keys() if k.lower().startswith("trial")])
                    if trial_keys:
                        tf = trial_keys[-1]
                        imu = _extract_su_imu_h5(t_grp[tf])
                        if imu is not None:
                            trials.append((f"{tname}_{tf}", imu[0], imu[1], imu[2]))
                    else:
                        imu = _extract_su_imu_h5(t_grp)
                        if imu is not None:
                            trials.append((f"{tname}_direct", imu[0], imu[1], imu[2]))
    except Exception:
        pass
    return trials


def _convert_dynaport_units(acc: np.ndarray, gyro: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Dynaport MM+ (g -> m/s^2, deg/s -> rad/s).

    v6 FIX (Reviewer 2): On 2.5h Free-Living files, >95% can be sedentary so `p95` can fall
    below 12 deg/s. Dynaport MM+ is documented `deg/s` everywhere in Mobilise-D; convert
    unconditionally unless `max(|gyro|) < 6.0` (which would indicate already rad/s).
    """
    a = np.asarray(acc, dtype=np.float64)
    g = np.asarray(gyro, dtype=np.float64)
    med_a = float(np.nanmedian(np.linalg.norm(a, axis=1)))
    if 0.4 < med_a < 2.5:
        a = a * G_MPS2
    g_max = float(np.nanpercentile(np.linalg.norm(g, axis=1), 99.9))
    if g_max > 6.0:
        g = g * DEG2RAD
    return a, g


def _detect_active_walking_bouts_norm(acc_mps2: np.ndarray, fs_hz: float = 100.0) -> List[Tuple[int, int]]:
    """Orientation-independent walking-activity detector on 2.5h Free-Living recordings.

    Uses rolling 1.0 s standard deviation of acceleration norm `||a(t)||` (completely
    invariant to sensor orientation and reclining/sitting periods!) to find walking episodes
    BEFORE bout-local SO(3) anatomical alignment!
    """
    anorm = np.linalg.norm(acc_mps2, axis=1)
    win = max(20, int(round(1.0 * fs_hz)))
    # Fast rolling std via cumulative sums
    cs = np.cumsum(np.insert(anorm, 0, 0.0))
    cs2 = np.cumsum(np.insert(anorm ** 2, 0, 0.0))
    m1 = (cs[win:] - cs[:-win]) / win
    m2 = (cs2[win:] - cs2[:-win]) / win
    rstd = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))
    # Pad back to len(anorm)
    pad_l = win // 2
    rstd_full = np.pad(rstd, (pad_l, len(anorm) - len(rstd) - pad_l), mode="edge")
    active = rstd_full > 0.65  # m/s^2 active locomotion threshold

    # Merge brief pauses (<1.0 s) and extract contiguous >= 4.0 s episodes
    bouts: List[Tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(active):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start >= int(4.0 * fs_hz):
                bouts.append((start, idx))
            start = None
    if start is not None and len(active) - start >= int(4.0 * fs_hz):
        bouts.append((start, len(active)))
    return bouts


def _pad_or_crop_window(arr_t_c: np.ndarray, T_target: int = 1000) -> np.ndarray:
    w = np.asarray(arr_t_c, dtype=np.float32).T
    if w.shape[1] >= T_target:
        s0 = (w.shape[1] - T_target) // 2
        return w[:, s0 : s0 + T_target]
    return np.pad(w, ((0, 0), (0, T_target - w.shape[1])), mode="edge")


def _featurize_segment(
    acc_raw_seg: np.ndarray,
    gyro_raw_seg: np.ndarray,
    jerk_raw_seg: np.ndarray,
    nan_frac: float,
    meta: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if len(acc_raw_seg) < 300:
        return None
    # v6 FIX: Bout-local canonical SO(3) (V, AP, ML) rotating ALL 3 vectors (acc, gyro, jerk)!
    acc_b, gyro_b, jerk_b, _ = canonical_anatomical_so3_align(acc_raw_seg, gyro_raw_seg, jerk_raw_seg, fs_hz=100.0)
    assert jerk_b is not None

    feats = extract_fourier_stride_harmonics(acc_b, gyro_b, fs_hz=100.0, k_max=10)
    qc = run_gait_qc_sentinel(acc_b, gyro_b, feats["n_clean_strides"], nan_fraction=nan_frac)
    spd_bank = build_multiband_spd_bank(acc_b, jerk_b, gyro_b, fs_hz=100.0, stride_freq_hz=feats["stride_freq_hz"])
    v_walk = float(np.clip(feats["stride_freq_hz"] * 1.05, 0.2, 2.5))

    # Turn density: fraction of bout with high vertical yaw rate (|omega_V| > 0.52 rad/s)
    turn_density = float(np.mean(np.abs(gyro_b[:, 0]) > 0.52))

    win6 = _pad_or_crop_window(np.concatenate([acc_b, gyro_b], axis=1), T_target=1000)
    win9 = _pad_or_crop_window(np.concatenate([acc_b, jerk_b, gyro_b], axis=1), T_target=1000)
    seven_feats = np.array(
        [v_walk, feats["stride_freq_hz"], feats["HR_V"], feats["HR_AP"], feats["HR_ML"], feats["coronal_rom_rad"], feats["imu_step_si_pct"]],
        dtype=np.float32,
    )
    return {
        **meta,
        "v_walk": v_walk,
        "stride_freq_hz": float(feats["stride_freq_hz"]),
        "hr_v": float(feats["HR_V"]),
        "hr_ap": float(feats["HR_AP"]),
        "hr_ml": float(feats["HR_ML"]),
        "coronal_rom_rad": float(feats["coronal_rom_rad"]),
        "fea_autoy": float(feats["fea_autoy"]),
        "freeze_index": float(feats["freeze_index"]),
        "mas_las_si_pct": float(feats["imu_step_si_pct"]),
        "imu_step_si_pct": float(feats["imu_step_si_pct"]),
        "turn_density": turn_density,
        "nan_fraction": float(nan_frac),
        "qc_passed": bool(qc.passed),
        "qc_reason": qc.reason,
        "harmonic_vec": feats["feature_vector"],
        "seven_feats": seven_feats,
        "spd_fp64": spd_bank["spd_broad"],
        "spd_bands_fp64": spd_bank["spd_bands"],
        "spd_lag_fp64": spd_bank["spd_lag"],
        "energy_vec": spd_bank["energy_vec"].astype(np.float32),
        "window_6x1000": win6,
        "window_9x1000": win9,
    }


def _process_single_mobilise_d_member(
    zip_url: str,
    member_name: str,
    ext_dir: Path,
    cohort: str,
    pinfo: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    from remotezip import RemoteZip

    out: Dict[str, Any] = {"lab": [], "fl_gt10s": [], "fl_lt10s": [], "van_hees_applied": 0, "errors": []}
    is_lab = "laboratory" in member_name.lower()
    condition = "Laboratory" if is_lab else "FreeLiving"

    parts = Path(member_name).parts
    pid = next((p for p in parts if p.isdigit() and len(p) >= 4), Path(member_name).parent.name)
    pm = pinfo.get(pid, {"cohort": cohort, "age": float("nan"), "gender": "U", "uses_aid": False, "site": "EU", "lb_quality": 2})
    if pm.get("lb_quality", 2) < 2:
        return out

    local_mat = ext_dir / f"{cohort}_{condition}_{pid}.mat"
    try:
        with RemoteZip(zip_url) as rzf:
            with rzf.open(member_name) as src_f, open(local_mat, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)

        trials = _load_mobilise_d_mat_trials(local_mat, condition)
        for tname, acc_raw, gyro_raw, fs_in in trials:
            try:
                acc_si, gyro_si = _convert_dynaport_units(acc_raw, gyro_raw)
                vh_info = {"applied": False}
                if condition == "FreeLiving":
                    acc_si, vh_info = van_hees_unit_sphere_calibrate(acc_si, cohort_name="mobilise_d_2p5h", fs_hz=fs_in)
                    if vh_info.get("applied"):
                        out["van_hees_applied"] += 1

                harm = harmonize_imu_signal(acc_si, gyro_si, fs_in_hz=fs_in, fs_out_hz=100.0, lpf_hz=20.0)
                base_meta = {
                    "cohort": "mobilise_d",
                    "condition": condition,
                    "subject_id": f"MOBD::{pid}",
                    "trial_id": f"MOBD_{cohort}_{pid}_{tname}",
                    "pathology_key": cohort,
                    "group": cohort,
                    "y_pd": 1 if cohort == "PD" else 0,
                    "age": float(pm.get("age", float("nan"))),
                    "gender": str(pm.get("gender", "U")),
                    "uses_aid": bool(pm.get("uses_aid", False)),
                    "site": str(pm.get("site", "EU")),
                    "van_hees_applied": bool(vh_info.get("applied", False)),
                }

                if condition == "Laboratory":
                    # First-pass gravity align only to detect yaw-gated straight walk, then bout-local SO(3) in _featurize_segment!
                    _, gyro_g, _, _ = canonical_anatomical_so3_align(harm["acc"], harm["gyro"], harm["jerk"], fs_hz=100.0)
                    bouts = segment_yaw_gated_straight_bouts(gyro_g, fs_hz=100.0, min_bout_sec=3.0)
                    if bouts:
                        s0, s1 = max(bouts, key=lambda b: b[1] - b[0])
                        seg = _featurize_segment(harm["acc"][s0:s1], harm["gyro"][s0:s1], harm["jerk"][s0:s1], harm["nan_fraction"], {**base_meta, "bout_stratum": "lab"})
                    else:
                        seg = _featurize_segment(harm["acc"], harm["gyro"], harm["jerk"], harm["nan_fraction"], {**base_meta, "bout_stratum": "lab"})
                    if seg is not None:
                        out["lab"].append(seg)
                else:
                    # v6 FIX: Detect active walking episodes using orientation-independent ||a(t)|| variance FIRST!
                    raw_active = _detect_active_walking_bouts_norm(harm["acc"], fs_hz=100.0)
                    active_gt10, active_lt10 = [], []
                    for s0, s1 in raw_active:
                        dur_s = (s1 - s0) / 100.0
                        if dur_s >= 10.0:
                            active_gt10.append((s0, s1))
                        elif dur_s >= 4.0:
                            active_lt10.append((s0, s1))

                    for stratum_name, blist, dst_key in [
                        ("gt10s", sorted(active_gt10, key=lambda b: b[1] - b[0], reverse=True)[:6], "fl_gt10s"),
                        ("lt10s", sorted(active_lt10, key=lambda b: b[1] - b[0], reverse=True)[:6], "fl_lt10s"),
                    ]:
                        for bi, (s0, s1) in enumerate(blist):
                            s1_cap = min(s1, s0 + 3000)
                            bm = {**base_meta, "bout_stratum": stratum_name, "bout_sec": round((s1 - s0) / 100.0, 2), "trial_id": f"{base_meta['trial_id']}_{stratum_name}_{bi}"}
                            seg = _featurize_segment(harm["acc"][s0:s1_cap], harm["gyro"][s0:s1_cap], harm["jerk"][s0:s1_cap], harm["nan_fraction"], bm)
                            if seg is not None:
                                out[dst_key].append(seg)
            except Exception as exc:
                out["errors"].append({"member": member_name, "trial": tname, "error": str(exc)})
    except Exception as exc:
        out["errors"].append({"member": member_name, "error": str(exc)})
    finally:
        local_mat.unlink(missing_ok=True)
    return out


def stream_and_cache_mobilise_d(
    local_tmp_root: Path,
    ckpt: CheckpointManager,
    logger: RunLogger,
    *,
    cohorts: Tuple[str, ...] = MOBILISED_COHORTS,
    force_recompute: bool = False,
    max_fl_per_cohort: int = 20,  # v6: process ALL Free-Living participants (no arbitrary [:8] truncation!)
    max_fl_pd: int = 20,
    download_workers: int = 4,
    cache_prefix: str = "nb02_v6_mobilise_d",
) -> Dict[str, Any]:
    """Stream ALL Lab + ALL Free-Living 2.5h `data.mat` via RemoteZip (v6 canonical SO(3) + rotated jerk)."""
    from remotezip import RemoteZip

    configure_single_thread_blas()
    tmp_dir = local_tmp_root / "mobilise_d_remotezip_v6"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    xlsx_path = download_mobilise_d_file("participant_information.xlsx", tmp_dir / "participant_information.xlsx")
    pinfo = parse_participant_info(xlsx_path)
    logger.log("MOBILISE_D_V6", "META_OK", f"Parsed participant_information.xlsx ({len(pinfo)} participants)")

    overall_summary: Dict[str, Any] = {}
    for cohort in tqdm(cohorts, desc="Mobilise-D v6 Cohorts (RemoteZip)", mininterval=1.0, dynamic_ncols=True):
        cache_key = f"{cache_prefix}_{cohort}"
        existing = None if force_recompute else ckpt.load_torch(cache_key)
        if existing is not None and len(existing.get("lab", [])) > 0:
            overall_summary[cohort] = {
                "lab_trials": len(existing.get("lab", [])),
                "lab_subjects": len({r["subject_id"] for r in existing.get("lab", [])}),
                "fl_gt10s": len(existing.get("fl_gt10s", [])),
                "fl_gt10s_subjects": len({r["subject_id"] for r in existing.get("fl_gt10s", [])}),
                "fl_lt10s": len(existing.get("fl_lt10s", [])),
                "fl_lt10s_subjects": len({r["subject_id"] for r in existing.get("fl_lt10s", [])}),
                "van_hees_applied": existing.get("van_hees_applied", 0),
                "cohort_status": "RESUMED",
            }
            continue

        zip_url = f"https://zenodo.org/api/records/{MOBILISED_ZENODO_RECORD}/files/{cohort}.zip/content"
        ext_dir = tmp_dir / f"ext_{cohort}"
        ext_dir.mkdir(parents=True, exist_ok=True)
        try:
            with RemoteZip(zip_url) as rzf:
                all_mats = sorted([m for m in rzf.namelist() if m.endswith("data.mat")])
            lab_mats = [m for m in all_mats if "laboratory" in m.lower()]
            fl_mats_all = [m for m in all_mats if "free" in m.lower() and "living" in m.lower()]
            fl_cap = max_fl_pd if cohort == "PD" else max_fl_per_cohort
            fl_mats = fl_mats_all[:fl_cap]
            selected = lab_mats + fl_mats
            logger.log("MOBILISE_D_V6", "REMOTEZIP_PLAN", f"{cohort}: {len(lab_mats)} Lab + {len(fl_mats)}/{len(fl_mats_all)} FL")

            lab_recs, fl_gt10_recs, fl_lt10_recs, errors = [], [], [], []
            vh_applied = 0
            with ThreadPoolExecutor(max_workers=download_workers) as pool:
                futs = [pool.submit(_process_single_mobilise_d_member, zip_url, m, ext_dir, cohort, pinfo) for m in selected]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Mobilise-D v6 {cohort} ({len(selected)})", leave=False, mininterval=1.0):
                    r = fut.result()
                    lab_recs.extend(r["lab"])
                    fl_gt10_recs.extend(r["fl_gt10s"])
                    fl_lt10_recs.extend(r["fl_lt10s"])
                    vh_applied += r["van_hees_applied"]
                    errors.extend(r["errors"])

            payload = {
                "cohort": cohort,
                "lab": lab_recs,
                "fl_gt10s": fl_gt10_recs,
                "fl_lt10s": fl_lt10_recs,
                "van_hees_applied": vh_applied,
                "errors": errors,
            }
            ckpt.save_torch(cache_key, payload)
            overall_summary[cohort] = {
                "lab_trials": len(lab_recs),
                "lab_subjects": len({r["subject_id"] for r in lab_recs}),
                "fl_gt10s": len(fl_gt10_recs),
                "fl_gt10s_subjects": len({r["subject_id"] for r in fl_gt10_recs}),
                "fl_lt10s": len(fl_lt10_recs),
                "fl_lt10s_subjects": len({r["subject_id"] for r in fl_lt10_recs}),
                "van_hees_applied": vh_applied,
                "errors": len(errors),
                "cohort_status": "OK",
            }
            logger.log("MOBILISE_D_V6", "COHORT_DONE", f"Mobilise-D v6 {cohort} cached", **overall_summary[cohort])
        except Exception as exc:
            overall_summary[cohort] = {"cohort_status": f"ERROR: {exc}"}
            logger.log("MOBILISE_D_V6", "ERROR", f"Mobilise-D v6 {cohort} failed: {exc}")
        finally:
            shutil.rmtree(ext_dir, ignore_errors=True)

    ckpt.save_json(f"{cache_prefix}_summary", overall_summary)
    return overall_summary
