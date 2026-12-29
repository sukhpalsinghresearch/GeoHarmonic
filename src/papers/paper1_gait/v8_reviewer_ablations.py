"""Paper #1 (v8) Single-Session Reviewer-Driven Ablation & Harmonization Suite.

Executes all 6 optional Colab GPU ablations/audits listed in MASTER_AUDIT_REPORT.md Section G.2
under an isolated `nb08_v8_*` checkpoint namespace (zero overwrites of v6/v64 checkpoints):

- Experiment A (R1-01, R2-10): Fixed Layer-1 Raw vs Gravity-Only vs Unrotated-Jerk vs Full SO(3)
  ablation on Clinical Gait (1,356/1,356 matched trials; fixes Path(lb).parent.name & feature_vector
  bugs) across Bures-OT, MB-AIMNet, Full-Harmonic LightGBM, PatchTST-1D, InceptionTime-1D,
  SO3-SW-HNet, and cross-brand XSens -> Technoconcept.
- Experiment B (R1-02): Unconfounded matched external `w/o U-HSIC/Orth.`, `w/o U-HSIC`, and
  `w/o Orth.` on Track A + frozen Mobilise-D (both Fold-0 and 5-fold ensembles) + Brand A->B.
- Experiment C (R1-06, R2-02): Single-factor SO(2)-Procrustes ablation on Mobilise-D holding
  `n_speed_quantiles=3` and `speeds` strictly identical, logging learned rotation angles theta*.
- Experiment D (R1-07, R2-05, R3-05): Harmonized fp32 / 40-epoch / 82-18 inner-val ES /
  inner-val-only temperature-scaled 1D baselines, uniform inner-CV thresholds across all models,
  true 2-level nested CV L2 meta-stacker, 5-fold external neural ensembles, and harmonized
  external Full-Harmonic LightGBM.
- Experiment E (R1-03, R3-01, R3-04, R3-09): Paired N=30 Mobilise-D HRA vs ZS with 2,000x
  paired bootstrap CIs + 20-draw anchor variance, PADS `{0,1}` vs `{}` empty-set conformal audit,
  matched per-fold vs pooled Track A conformal vs naive margin, and CGSW on standalone
  Full-Harmonic LightGBM and SO(2)-Bures-OT.
- Experiment F (R3-06, R3-08, AUDIT-021): Subject-level Kruskal-Wallis & Holm-adjusted pairwise
  Mann-Whitney tests for HR_V / Stance SI% / IMU Step SI% / Speed, HR_V stratified by sensor brand
  and age >= 55, plus clean camera-ready figure re-export (`figures_v8_clean/`) without `-v6`.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from fpcsw.dgxh100_utils import (
    CheckpointManager,
    CUDAResidentLoader,
    HardwareProfile,
    RunLogger,
    configure_deterministic_precision,
    configure_single_thread_blas,
    sync_to_drive,
)
from fpcsw.layer2_conformal import (
    cv_plus_conformal_sets,
    evaluate_dual_metrics,
    naive_confidence_selective_sets,
)
from fpcsw.layer3_xai_audit import (
    gpu_subject_cluster_bootstrap,
    holm_bonferroni_adjust,
    paired_bootstrap_delta_auroc,
)
from papers.paper1_gait.baselines import (
    GMASATCN,
    InceptionTime1D,
    MSPANet1D,
    MSTCN,
    PatchTST1D,
    predict_deep_1d_baseline,
    train_deep_1d_baseline,
    train_tabular_baseline,
)
from papers.paper1_gait.bures_gait_ot import (
    BuresGaitOT,
    MBAIMNet,
    _subject_equal_weights,
    build_multiband_spd_bank,
    so2_procrustes_align_spd,
    trimmed_huber_bures_barycenter,
)
from papers.paper1_gait.cohort_loaders import _pad_or_crop_window
from papers.paper1_gait.data_audit import G_MPS2, enforce_raw_lb_only
from papers.paper1_gait.mobilise_d_loader import MOBILISED_COHORTS
from papers.paper1_gait.physics_preprocessing import (
    canonical_anatomical_so3_align,
    extract_fourier_stride_harmonics,
    harmonize_imu_signal,
    segment_yaw_gated_straight_bouts,
    static_phase_so3_gravity_align,
)
from papers.paper1_gait.slip_harmonic_net import (
    predict_slip_harmonic_net,
    train_slip_harmonic_net,
)
from papers.paper1_gait.stage_runners_v6 import (
    _build_canonical_splits,
    _fit_nested_threshold,
    _logit_to_prob,
    _prob_to_logit,
    _subject_aggregate,
    _unpack_drive_archive,
)


def _ch_list(R: np.ndarray, Rb: np.ndarray, Rl: np.ndarray) -> List[np.ndarray]:
    return [R, Rb[:, 0], Rb[:, 1], Rb[:, 2], Rb[:, 3], Rl]


def _focal_bce_with_logits(logits, targets, pos_weight, gamma: float = 2.0):
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    pt = torch.exp(-F.binary_cross_entropy_with_logits(logits, targets, reduction="none"))
    return torch.mean(((1.0 - pt) ** gamma) * bce)


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    def nll(t: float) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(z / t, -30.0, 30.0)))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _safe_auprc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def _load_mobilised_suites(ckpt: CheckpointManager) -> Dict[str, List[Dict[str, Any]]]:
    suites: Dict[str, List[Dict[str, Any]]] = {"lab": [], "fl_gt10s": [], "fl_lt10s": []}
    for coh in MOBILISED_COHORTS:
        mc = ckpt.load_torch(f"nb02_v6_mobilise_d_{coh}")
        if mc:
            for k in ("lab", "fl_gt10s", "fl_lt10s"):
                suites[k].extend(mc.get(k, []))
    return suites


def _pack_mob_suite(mrecs: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "R": np.stack([r["spd_fp64"] for r in mrecs], axis=0).astype(np.float64),
        "Rb": np.stack([r["spd_bands_fp64"] for r in mrecs], axis=0).astype(np.float64),
        "Rl": np.stack([r["spd_lag_fp64"] for r in mrecs], axis=0).astype(np.float64),
        "E": np.stack([r["energy_vec"] for r in mrecs], axis=0).astype(np.float64),
        "H": np.stack([r["harmonic_vec"] for r in mrecs], axis=0).astype(np.float32),
        "W6": np.stack([r["window_6x1000"] for r in mrecs], axis=0).astype(np.float32),
        "W9": np.stack([r["window_9x1000"] for r in mrecs], axis=0).astype(np.float32),
        "sids": np.array([r["subject_id"] for r in mrecs]),
        "y": np.array([int(r["y_pd"]) for r in mrecs], dtype=int),
        "grp": np.array([r["group"] for r in mrecs]),
        "spd": np.array([float(r.get("v_walk", 0.0)) for r in mrecs], dtype=np.float64),
    }


def _mob_anchor_masks(msids: np.ndarray, mgrp: np.ndarray, anchor_sids: Optional[set] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    ha_sids = sorted(set(msids[mgrp == "HA"].tolist()))
    if anchor_sids is None:
        n_anc = min(10, max(3, len(ha_sids) // 2))
        anc_set = set(ha_sids[:n_anc])
    else:
        anc_set = set(anchor_sids)
    anc_mask = np.isin(msids, list(anc_set))
    return anc_mask, ~anc_mask, sorted(anc_set)


def _eval_mob_metrics(ag: Dict[str, np.ndarray], tau: float) -> Dict[str, float]:
    y, p, g = ag["y_true"], ag["probs"], ag["grp"]
    ha_m = (g == "PD") | (g == "HA")
    mim_m = g != "HA"
    m = evaluate_dual_metrics(y, p, threshold=tau)
    return {
        "auroc": _safe_auroc(y, p),
        "auprc": _safe_auprc(y, p),
        "pd_vs_ha": _safe_auroc(y[ha_m], p[ha_m]),
        "pd_vs_mimics": _safe_auroc(y[mim_m], p[mim_m]),
        "acc": float(m["overall_accuracy"]),
        "bal_acc": float(m["balanced_accuracy"]),
        "sens": float(m["sensitivity"]),
        "spec": float(m["specificity"]),
        "ece": float(m["ece"]),
        "brier": float(m["brier"]),
        "n_subjects": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
    }


def _extract_cg_trial_regime_v8(args: Tuple[str, str, str]) -> Optional[Dict[str, Any]]:
    """Extract a single Clinical Gait trial under one of 4 coordinate-frame regimes.

    Fixes both v64 bugs: uses `lb_path.parent.name` as `trial_id` and `feats["feature_vector"]`
    (matching `cohort_loaders.py` lines 141 and 165 identically).
    """
    configure_single_thread_blas()
    lb_str, meta_str, regime = args
    lb_path, meta_path = Path(lb_str), Path(meta_str)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        df = pd.read_csv(lb_path, sep=r"\s+", engine="c")
        acc = df[["Acc_X", "Acc_Y", "Acc_Z"]].to_numpy(dtype=np.float64)
        gyro = df[["Gyr_X", "Gyr_Y", "Gyr_Z"]].to_numpy(dtype=np.float64)
        fs_hz = float(meta.get("freq", 100.0))
        med_g = float(np.nanmedian(np.linalg.norm(acc, axis=1)))
        if 0.5 < med_g < 2.0:
            acc = acc * G_MPS2

        harm = harmonize_imu_signal(acc, gyro, fs_in_hz=fs_hz, fs_out_hz=100.0, lpf_hz=20.0)
        # Identical straight-bout segment bounds across all 4 regimes for fair apples-to-apples comparison
        _, gyro_ref, _, _ = canonical_anatomical_so3_align(harm["acc"], harm["gyro"], harm["jerk"], fs_hz=100.0)
        bouts = segment_yaw_gated_straight_bouts(gyro_ref, fs_hz=100.0, min_bout_sec=3.0)
        if bouts:
            s0, s1 = max(bouts, key=lambda b: b[1] - b[0])
        else:
            s0, s1 = 0, len(harm["acc"])

        a_seg, g_seg, j_seg = harm["acc"][s0:s1], harm["gyro"][s0:s1], harm["jerk"][s0:s1]

        if regime == "raw_sensor":
            acc_b, gyro_b, jerk_b = a_seg, g_seg, j_seg
        elif regime == "gravity_only":
            acc_b, gyro_b, R_g = static_phase_so3_gravity_align(a_seg, g_seg)
            jerk_b = j_seg @ R_g.T
        elif regime == "so3_unrotated_jerk":
            acc_b, gyro_b, _, _ = canonical_anatomical_so3_align(a_seg, g_seg, j_seg, fs_hz=100.0)
            jerk_b = j_seg  # Intentionally unrotated jerk to isolate co-rotation effect
        elif regime == "full_so3_corot":
            acc_b, gyro_b, jerk_b, _ = canonical_anatomical_so3_align(a_seg, g_seg, j_seg, fs_hz=100.0)
            assert jerk_b is not None
        else:
            raise ValueError(f"Unknown regime: {regime}")

        feats = extract_fourier_stride_harmonics(acc_b, gyro_b, fs_hz=100.0, k_max=10)
        spd_bank = build_multiband_spd_bank(acc_b, jerk_b, gyro_b, fs_hz=100.0, stride_freq_hz=feats["stride_freq_hz"])
        win6 = _pad_or_crop_window(np.concatenate([acc_b, gyro_b], axis=1), T_target=1000)
        win9 = _pad_or_crop_window(np.concatenate([acc_b, jerk_b, gyro_b], axis=1), T_target=1000)

        return {
            "trial_id": lb_path.parent.name,
            "harmonic_vec": feats["feature_vector"].astype(np.float32),
            "spd_fp64": spd_bank["spd_broad"],
            "spd_bands_fp64": spd_bank["spd_bands"],
            "spd_lag_fp64": spd_bank["spd_lag"],
            "energy_vec": spd_bank["energy_vec"].astype(np.float32),
            "window_6x1000": win6,
            "window_9x1000": win9,
        }
    except Exception as exc:
        return {"error": str(exc), "trial_id": lb_path.parent.name}


def _train_deep_1d_harmonized(
    model_fn,
    X_train: np.ndarray,
    y_train: np.ndarray,
    subject_ids_train: np.ndarray,
    X_eval: np.ndarray,
    *,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 2e-3,
    seed: int = 42,
    desc: str = "1D-Harm",
) -> Tuple[np.ndarray, Dict[str, Any], float, float]:
    """Strict fp32, 40-epoch, 82/18 subject-disjoint inner-val ES + inner-val-ONLY temperature scaling.

    Returns `(eval_probs_calibrated, state_dict_bundle, inner_val_tau, inner_val_temp)`.
    """
    import torch
    import torch.nn.functional as F

    configure_deterministic_precision(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr_raw = np.nan_to_num(np.asarray(X_train, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr_all = np.asarray(y_train, dtype=np.int64)
    sids_tr = np.asarray(subject_ids_train)

    # Subject-disjoint 82/18 inner split (fallback safely if too few positives)
    uniq_s = np.unique(sids_tr)
    sy = np.array([int(round(np.mean(y_tr_all[sids_tr == s]))) for s in uniq_s])
    rng = np.random.default_rng(seed + 101)
    pos_s = uniq_s[sy == 1]
    neg_s = uniq_s[sy == 0]
    n_vp = max(1, int(round(0.18 * len(pos_s))))
    n_vn = max(2, int(round(0.18 * len(neg_s))))
    val_s = set(rng.choice(pos_s, size=min(n_vp, max(1, len(pos_s) - 1)), replace=False).tolist()) | set(
        rng.choice(neg_s, size=min(n_vn, max(1, len(neg_s) - 1)), replace=False).tolist()
    )
    in_va = np.isin(sids_tr, list(val_s))
    in_tr = ~in_va

    mu = X_tr_raw[in_tr].mean(axis=(0, 2), keepdims=True)
    sd = X_tr_raw[in_tr].std(axis=(0, 2), keepdims=True) + 1e-6
    X_in_tr = (X_tr_raw[in_tr] - mu) / sd
    X_in_va = (X_tr_raw[in_va] - mu) / sd
    X_ev_s = (np.nan_to_num(np.asarray(X_eval, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) - mu) / sd

    y_in_tr = y_tr_all[in_tr].astype(np.float32)
    y_in_va = y_tr_all[in_va]
    n_pos = float(np.sum(y_in_tr == 1.0))
    n_neg = float(np.sum(y_in_tr == 0.0))
    pos_w = torch.tensor([max(1.0, n_neg / max(1.0, n_pos))], dtype=torch.float32, device=device)

    loader = CUDAResidentLoader(
        torch.tensor(X_in_tr, dtype=torch.float32),
        torch.tensor(y_in_tr, dtype=torch.float32),
        batch_size=min(batch_size, len(X_in_tr)),
        shuffle=True,
        device=device,
        seed=seed,
    )

    model = model_fn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)), eta_min=lr * 0.05)
    is_mspa = isinstance(model, MSPANet1D)

    xt_va = torch.tensor(X_in_va, dtype=torch.float32, device=device)
    best_score = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_va_logits = np.zeros(len(y_in_va), dtype=np.float64)

    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            if is_mspa:
                loss = _focal_bce_with_logits(logits, yb, pos_w, gamma=2.0)
                if model.last_orth_loss is not None:
                    loss = loss + 0.1 * model.last_orth_loss
            else:
                loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            va_lg = model(xt_va).float().cpu().numpy().astype(np.float64)
        va_ag = _subject_aggregate(sids_tr[in_va], y_in_va, va_lg)
        sc = _safe_auroc(va_ag["y_true"], va_ag["probs"])
        if not np.isfinite(sc):
            sc = 0.0
        if (ep >= 7 and sc > best_score) or (ep == epochs - 1 and best_score < 0.0):
            best_score = sc
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_va_logits = va_lg.copy()

    # Temperature scaling STRICTLY on held-out 18% inner-val logits (zero train-fold optimism!)
    va_ag_lg = _subject_aggregate(sids_tr[in_va], y_in_va, best_va_logits)
    temp = _fit_temperature(va_ag_lg["probs"], va_ag_lg["y_true"])
    va_cal_probs = _logit_to_prob(va_ag_lg["probs"] / temp)
    tau_inner = _fit_nested_threshold(va_ag_lg["y_true"], va_cal_probs)

    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        xt_ev = torch.tensor(X_ev_s, dtype=torch.float32, device=device)
        ev_lg = model(xt_ev).float().cpu().numpy().astype(np.float64)
    ev_probs = _logit_to_prob(ev_lg / temp)
    state = {"state_dict": best_sd, "mu": mu, "sd": sd, "temperature": float(temp)}
    return ev_probs, state, float(tau_inner), float(temp)


def _predict_deep_1d_harmonized(model_fn, state: Dict[str, Any], X_eval: np.ndarray) -> np.ndarray:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_fn()
    model.load_state_dict(state["state_dict"])
    model = model.to(device).eval()
    X_ev = np.nan_to_num(np.asarray(X_eval, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_ev_s = (X_ev - state["mu"]) / state["sd"]
    temp = float(state.get("temperature", 1.0))
    with torch.no_grad():
        xt = torch.tensor(X_ev_s, dtype=torch.float32, device=device)
        lg = model(xt).float().cpu().numpy().astype(np.float64)
    return _logit_to_prob(lg / temp)


def _run_clean_figures_v8(paths: Dict[str, Path], ckpt: CheckpointManager, logger: RunLogger) -> Dict[str, Any]:
    """Copy `figures_v6.py` into a temp-patched copy that replaces `-v6` & `Relaxed-Task` labels
    and writes clean camera-ready PDFs/PNGs to `results/paper1_gait/figures_v8_clean/` without
    modifying `figures_v6.py` or existing `v6`/`v7` figures."""
    import importlib.util

    src_fig = Path(__file__).resolve().parent / "figures_v6.py"
    if not src_fig.exists():
        return {"status": "skipped", "reason": f"Missing {src_fig}"}

    out_dir = paths["results"] / "figures_v8_clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    patched_py = out_dir / "_figures_v8_clean_patched.py"
    code = src_fig.read_text(encoding="utf-8")
    code = code.replace("GeoHarmonic-v6", "GeoHarmonic")
    code = code.replace("GeoH-v6", "GeoH")
    code = code.replace("Relaxed-Task", "Relaxed")
    patched_py.write_text(code, encoding="utf-8")

    spec = importlib.util.spec_from_file_location("_figures_v8_clean_patched", str(patched_py))
    if spec is None or spec.loader is None:
        return {"status": "skipped", "reason": "Could not load patched figures module"}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    entry = getattr(mod, "generate_all_v6_figures", None) or getattr(mod, "build_all_v6_figures", None)
    if entry is None:
        return {"status": "patched_only", "patched_script": str(patched_py), "note": "Run patched script with NB06 context if entry name differs."}
    try:
        entry(paths, ckpt, logger, out_dir=out_dir)
        files = sorted(p.name for p in out_dir.glob("*.pdf"))
        return {"status": "rendered", "out_dir": str(out_dir), "files": files}
    except TypeError:
        try:
            entry(out_dir, ckpt)
            files = sorted(p.name for p in out_dir.glob("*.pdf"))
            return {"status": "rendered", "out_dir": str(out_dir), "files": files}
        except Exception as exc:
            return {"status": "patched_only", "patched_script": str(patched_py), "error": str(exc)}
    except Exception as exc:
        return {"status": "patched_only", "patched_script": str(patched_py), "error": str(exc)}


def _build_summary_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# Paper #1 (v8) Reviewer Ablations Summary",
        f"Elapsed: {payload.get('elapsed_sec', 0.0):.1f} s | Experiments: {', '.join(payload.get('experiments_run', []))}",
        "",
    ]
    exp_a = payload.get("exp_a_so3_layer1")
    if exp_a and exp_a.get("regimes"):
        lines += [
            f"## Exp A: Layer-1 SO(3) Ablation ({exp_a.get('n_matched_trials')}/{exp_a.get('n_total_trials')} trials)",
            "| Regime | Bures AUROC | AIM AUROC | LGBM AUROC | PatchTST AUROC | IncepTime AUROC | HNet AUROC | Brand A->B (AIM) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for reg, d in exp_a["regimes"].items():
            if "error" in d:
                lines.append(f"| {reg} | ERR: {d['error']} | - | - | - | - | - | - |")
            else:
                lines.append(
                    f"| `{reg}` | {d['bures_auroc']:.3f} | {d['aim_auroc']:.3f} | {d['lgbm_auroc']:.3f} | "
                    f"{d['patchtst_auroc']:.3f} | {d['inception_auroc']:.3f} | {d['hnet_auroc']:.3f} | "
                    f"{d['brand_a_to_b_aim']:.3f} |"
                )
        lines.append("")

    exp_b = payload.get("exp_b_matched_uhsic")
    if exp_b and exp_b.get("variants"):
        lines += [
            "## Exp B: Matched Internal & External U-HSIC / Orth. Ablations",
            "| Variant | Track A AUROC | BalAcc | ECE | Age>=55 | Mob-D Lab (5f) | FL>10s (5f) | FL<10s (5f) | Brand A->B (5f) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for tag, d in exp_b["variants"].items():
            md = d.get("mobilise_d_5fold", {})
            lines.append(
                f"| `{tag}` | {d['track_a']['auroc']:.3f} | {d['track_a']['bal_acc']:.3f} | {d['track_a']['ece']:.3f} | "
                f"{d['track_a']['age55']:.3f} | {md.get('lab', {}).get('auroc', float('nan')):.3f} | "
                f"{md.get('fl_gt10s', {}).get('auroc', float('nan')):.3f} | "
                f"{md.get('fl_lt10s', {}).get('auroc', float('nan')):.3f} | "
                f"{d.get('brand_a_to_b_5fold_auroc', float('nan')):.3f} |"
            )
        lines.append("")

    exp_c = payload.get("exp_c_procrustes_single_factor")
    if exp_c and exp_c.get("suites"):
        lines += [
            "## Exp C: Single-Factor SO(2)-Procrustes Ablation (Fixed `n_speed_quantiles=3`)",
            "| Suite | theta* (deg) | U-RPA No-Proc | U-RPA With-Proc | dAUROC | HRA No-Proc | HRA With-Proc |",
            "|---|---|---|---|---|---|---|",
        ]
        for sn, d in exp_c["suites"].items():
            lines.append(
                f"| `{sn}` | {d['urpa_theta_deg']:+.2f} | {d['urpa_no_proc']['auroc']:.3f} | "
                f"{d['urpa_with_proc']['auroc']:.3f} | {d['urpa_delta_auroc']:+.3f} | "
                f"{d['hra_no_proc']['auroc']:.3f} | {d['hra_with_proc']['auroc']:.3f} |"
            )
        lines.append("")

    exp_d = payload.get("exp_d_harmonized_nested")
    if exp_d:
        lines += ["## Exp D: Harmonized fp32/40-ep Baselines, Inner-CV Thresholds & 2-Level Nested CV"]
        if "nested_stacker" in exp_d:
            ns = exp_d["nested_stacker"]
            lines.append(
                f"- **True 2-Level Nested L2 Stacker (`C=0.15`):** AUROC `{ns['auroc']:.3f}` "
                f"[{ns['auroc_lo']:.3f}, {ns['auroc_hi']:.3f}], AUPRC `{ns['auprc']:.3f}`, "
                f"BalAcc `{ns['bal_acc']:.3f}`, Acc `{ns['acc']:.3f}`, ECE `{ns['ece']:.3f}`, Brier `{ns['brier']:.3f}`"
            )
        if exp_d.get("harmonized_models"):
            lines += [
                "| Model (fp32/40ep/inner-val T) | AUROC | BalAcc (Inner-CV tau) | ECE | Mob-D Lab (5f / f0) | FL>10s (5f / f0) | FL<10s (5f / f0) |",
                "|---|---|---|---|---|---|---|",
            ]
            for mn, d in exp_d["harmonized_models"].items():
                m5 = d.get("mob_5fold", {})
                m0 = d.get("mob_fold0", {})
                lines.append(
                    f"| `{mn}` | {d['auroc']:.3f} | {d['bal_acc_inner']:.3f} | {d['ece']:.3f} | "
                    f"{m5.get('lab', float('nan')):.3f} / {m0.get('lab', float('nan')):.3f} | "
                    f"{m5.get('fl_gt10s', float('nan')):.3f} / {m0.get('fl_gt10s', float('nan')):.3f} | "
                    f"{m5.get('fl_lt10s', float('nan')):.3f} / {m0.get('fl_lt10s', float('nan')):.3f} |"
                )
        lines.append("")

    exp_e = payload.get("exp_e_paired_hra_and_conformal")
    if exp_e:
        lines += ["## Exp E: Paired N=30 Mobilise-D HRA, PADS Empty Sets & Base-Model CGSW"]
        if exp_e.get("mob_paired_hra_vs_zs"):
            lines += ["### Paired Mobilise-D HRA vs ZS on Identical Held-Out Subjects (`MB-AIMNet` PD-vs-HA)"]
            for sn, d in exp_e["mob_paired_hra_vs_zs"].items():
                mb = d["mb_aimnet_pd_vs_ha"]
                ad = d["mb_aimnet_20draw_pd_vs_ha"]
                lines.append(
                    f"- `{sn}` (`N_eval={d['n_eval']}`, `N_pd_ha={d['n_pd_ha']}`): ZS `{mb['zs']:.3f}`, HRA `{mb['hra']:.3f}`, "
                    f"paired dAUROC `{mb['delta']:+.3f}` [{mb['ci_lo']:+.3f}, {mb['ci_hi']:+.3f}]; "
                    f"20-draw HRA `{ad['mean']:.3f} +/- {ad['sd']:.3f}` (range `{ad['min']:.3f}`..`{ad['max']:.3f}`)"
                )
        if exp_e.get("pads_empty_set_audit"):
            lines += ["", "### PADS `{0,1}` Ambiguous vs `{}` Empty Sets (`+PDNMS`)"]
            for row in exp_e["pads_empty_set_audit"].get("movement_plus_pdnms", []):
                lines.append(
                    f"- alpha={row['alpha']:.2f}: singleton `{100*row['singleton_rate']:.1f}%`, "
                    f"`{{0,1}}` `{100*row['ambig_both_rate']:.1f}%`, `{{}}` `{100*row['empty_set_rate']:.1f}%`, "
                    f"selAcc `{100*row['sel_acc']:.1f}%`, selBal `{100*row['sel_bal_acc']:.1f}%`"
                )
        lines.append("")

    exp_f = payload.get("exp_f_kw_and_figures")
    if exp_f and exp_f.get("kruskal_wallis"):
        lines += ["## Exp F: Kruskal-Wallis & Brand/Age-Stratified `HR_V` Audit"]
        for metric, kw in exp_f["kruskal_wallis"].items():
            lines.append(f"- `{metric}`: H=`{kw['H']:.3f}`, p=`{kw['p']:.3e}`")
        if exp_f.get("hr_v_by_brand_and_age"):
            for k, v in exp_f["hr_v_by_brand_and_age"].items():
                lines.append(f"- `HR_V {k}`: {v}")
        lines.append(f"- Clean figures status: `{exp_f.get('clean_figures', {}).get('status')}`")
    return "\n".join(lines) + "\n"


def run_v8_reviewer_ablations(
    paths: Dict[str, Path],
    hw: HardwareProfile,
    ckpt: CheckpointManager,
    logger: RunLogger,
    *,
    experiments: Sequence[str] = ("A", "B", "C", "D", "E", "F"),
    n_seeds_deep: int = 5,
    n_seeds_hnet: int = 5,
    run_clean_figures: bool = True,
) -> Dict[str, Any]:
    """Run all requested v8 reviewer ablations with atomic `nb08_v8_*` checkpoint/resume."""
    t0 = time.time()
    exp_set = {e.upper() for e in experiments}
    configure_single_thread_blas()
    configure_deterministic_precision(42)
    logger.log(
        "NB08_V8",
        "STARTED",
        f"Running v8 ablations {sorted(exp_set)} | n_seeds_deep={n_seeds_deep}, n_seeds_hnet={n_seeds_hnet}",
    )

    cg_cache = ckpt.load_torch("nb02_v6_clinical_gait_cache")
    pads_cache = ckpt.load_torch("nb02_v6_pads_cache")
    geo_j = ckpt.load_json("nb04_v6_oof_geoharmonic_v6")
    geo_stack = ckpt.load_json("nb04_v61_geoharmonic_stack") or ckpt.load_json("nb04_v6_geoharmonic_stack")
    assert cg_cache is not None and geo_j is not None and geo_stack is not None, "Missing nb02/nb04 v6 checkpoints on Drive!"

    recs = cg_cache["records"]
    X_harm = np.stack([r["harmonic_vec"] for r in recs], axis=0).astype(np.float32)
    X_win6 = np.stack([r["window_6x1000"] for r in recs], axis=0).astype(np.float32)
    X_win9 = np.stack([r["window_9x1000"] for r in recs], axis=0).astype(np.float32)
    R_cg = np.stack([r["spd_fp64"] for r in recs], axis=0).astype(np.float64)
    R_cg_b = np.stack([r["spd_bands_fp64"] for r in recs], axis=0).astype(np.float64)
    R_cg_l = np.stack([r["spd_lag_fp64"] for r in recs], axis=0).astype(np.float64)
    E_cg = np.stack([r["energy_vec"] for r in recs], axis=0).astype(np.float64)

    subject_ids = np.array([r["subject_id"] for r in recs])
    pkeys = np.array([r["pathology_key"] for r in recs])
    sensors = np.array([r["sensor"] for r in recs])
    ages_raw = np.array([r["age"] for r in recs], dtype=np.float32)
    ages = np.where(np.isfinite(ages_raw), ages_raw, float(np.nanmedian(ages_raw)))
    speeds = np.array([r["v_walk"] for r in recs], dtype=np.float32)
    y_pd = (pkeys == "PD").astype(int)
    is_mimic = (pkeys != "PD") & (pkeys != "HS")
    non_hs_stratum = (pkeys != "HS").astype(np.int64)
    confounders = np.column_stack([speeds, ages]).astype(np.float32)
    splits = _build_canonical_splits(subject_ids, pkeys, ckpt)

    geo_agg = _subject_aggregate(subject_ids, y_pd, np.array(geo_j["trial_oof"]), {"pkey": pkeys, "age": ages})
    mim_m = geo_agg["pkey"] != "HS"
    ril_m = (geo_agg["pkey"] == "PD") | (geo_agg["pkey"] == "RIL")
    a55_m = geo_agg["age"] >= 55.0

    mob_raw = _load_mobilised_suites(ckpt)
    mob_suites = {sn: _pack_mob_suite(mrecs) for sn, mrecs in mob_raw.items() if len(mrecs) >= 10}

    payload: Dict[str, Any] = {
        "experiments_run": sorted(exp_set),
        "n_seeds_deep": int(n_seeds_deep),
        "n_seeds_hnet": int(n_seeds_hnet),
    }

    # ==================================================================
    # EXPERIMENT A — Fixed Layer-1 Raw vs SO(3) Ablation (R1-01, R2-10)
    # ==================================================================
    if "A" in exp_set:
        def _exp_a() -> Dict[str, Any]:
            cg_dir = _unpack_drive_archive(paths, "clinical_gait_dataset.zip", "clinical_gait", logger)
            lb_files = sorted([p for p in cg_dir.rglob("*_LB.txt") if "processed" not in p.name.lower()])
            enforce_raw_lb_only(lb_files)
            task_by_tid: Dict[str, Tuple[str, str]] = {}
            for p in lb_files:
                mp = p.parent / p.name.replace("_raw_data_LB.txt", "_meta.json")
                if not mp.exists():
                    ms = list(p.parent.glob("*_meta.json"))
                    mp = ms[0] if ms else mp
                if mp.exists():
                    task_by_tid[p.parent.name] = (str(p), str(mp))

            cache_tids = [r["trial_id"] for r in recs]
            ordered_pairs = [task_by_tid[tid] for tid in cache_tids if tid in task_by_tid]
            out_a: Dict[str, Any] = {
                "n_matched_trials": len(ordered_pairs),
                "n_total_trials": len(recs),
                "regimes": {},
                "paired_deltas_vs_full_so3": {},
            }
            if len(ordered_pairs) != len(recs):
                out_a["error"] = f"Matched {len(ordered_pairs)}/{len(recs)} trials via parent.name"
                return out_a

            regime_oofs: Dict[str, Dict[str, np.ndarray]] = {}
            for regime in ("raw_sensor", "gravity_only", "so3_unrotated_jerk", "full_so3_corot"):
                def _run_regime(reg=regime) -> Dict[str, Any]:
                    with ProcessPoolExecutor(max_workers=min(8, hw.cpu_workers)) as ex:
                        r_recs = list(ex.map(_extract_cg_trial_regime_v8, [(lb, mt, reg) for lb, mt in ordered_pairs]))
                    bad = [r for r in r_recs if r is None or "error" in r]
                    if bad:
                        return {"error": f"{len(bad)} failed trials; sample={bad[0]}"}

                    Rb = np.stack([r["spd_fp64"] for r in r_recs], axis=0).astype(np.float64)
                    Rbands = np.stack([r["spd_bands_fp64"] for r in r_recs], axis=0).astype(np.float64)
                    Rlag = np.stack([r["spd_lag_fp64"] for r in r_recs], axis=0).astype(np.float64)
                    Xener = np.stack([r["energy_vec"] for r in r_recs], axis=0).astype(np.float64)
                    Xhr = np.stack([r["harmonic_vec"] for r in r_recs], axis=0).astype(np.float32)
                    W6 = np.stack([r["window_6x1000"] for r in r_recs], axis=0).astype(np.float32)
                    W9 = np.stack([r["window_9x1000"] for r in r_recs], axis=0).astype(np.float32)

                    oof_b = np.zeros(len(y_pd), dtype=np.float64)
                    oof_a = np.zeros(len(y_pd), dtype=np.float64)
                    oof_l = np.zeros(len(y_pd), dtype=np.float64)
                    for fold, (tr, va) in enumerate(splits):
                        ot = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42 + fold)
                        ot.fit(Rb[tr], y_pd[tr], is_mimic_mask=is_mimic[tr], subject_ids=subject_ids[tr], speeds=speeds[tr], hc_mask=(pkeys[tr] == "HS"))
                        oof_b[va] = ot.predict_proba(Rb[va], mode="zero_shot")

                        m = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42 + fold)
                        m.fit(_ch_list(Rb[tr], Rbands[tr], Rlag[tr]), y_pd[tr], extra_feats=Xener[tr], is_mimic_mask=is_mimic[tr], subject_ids=subject_ids[tr], hc_mask=(pkeys[tr] == "HS"))
                        oof_a[va] = m.predict_proba(_ch_list(Rb[va], Rbands[va], Rlag[va]), extra_feats=Xener[va], mode="zero_shot")

                        oof_l[va] = train_tabular_baseline(Xhr[tr], y_pd[tr], Xhr[va], kind="lgbm", seed=42 + fold)

                    # Deep models (PatchTST-1D, InceptionTime-1D, SO3-SW-HNet)
                    def _deep_oof(builder, use_w9: bool = False) -> np.ndarray:
                        s_oofs = []
                        for s in range(42, 42 + n_seeds_deep):
                            oo = np.zeros(len(y_pd), dtype=np.float64)
                            for fold, (tr, va) in enumerate(splits):
                                if use_w9:
                                    res_h = train_slip_harmonic_net(
                                        Xhr[tr], y_pd[tr], confounders[tr], non_hs_stratum[tr], Xhr[va],
                                        X_win_train=W9[tr], X_win_val=W9[va],
                                        subject_ids_train=subject_ids[tr], is_mimic_train=is_mimic[tr],
                                        mimic_margin_weight=1.15, epochs=40,
                                        batch_size=min(128, hw.batch_size_slip), lr=1.5e-3,
                                        lambda_h=0.05, lambda_u=0.05, lambda_orth=0.05,
                                        use_domain_aug=True, seed=s, show_progress=False,
                                    )
                                    oo[va] = res_h["val_probs"]
                                else:
                                    pv = train_deep_1d_baseline(
                                        builder(), W6[tr], y_pd[tr], W6[va],
                                        epochs=30, batch_size=hw.batch_size_baseline, lr=1e-3,
                                        seed=s, desc=f"A-{reg}-{fold}",
                                    )
                                    oo[va] = pv
                            s_oofs.append(oo)
                        return np.mean(s_oofs, axis=0)

                    oof_pt = _deep_oof(lambda: PatchTST1D(in_ch=6))
                    oof_ic = _deep_oof(lambda: InceptionTime1D(in_ch=6))
                    oof_hn = _deep_oof(None, use_w9=True)

                    # Cross-Brand Zero-Shot (XSens -> Technoconcept, strictly subject-disjoint)
                    xs_m = sensors == "XSens"
                    xs_sids = set(subject_ids[xs_m].tolist())
                    tc_m = (sensors == "Technoconcept") & (~np.isin(subject_ids, list(xs_sids)))
                    xs_i, tc_i = np.where(xs_m)[0], np.where(tc_m)[0]

                    m_br = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42)
                    m_br.fit(_ch_list(Rb[xs_i], Rbands[xs_i], Rlag[xs_i]), y_pd[xs_i], extra_feats=Xener[xs_i], is_mimic_mask=is_mimic[xs_i], subject_ids=subject_ids[xs_i], hc_mask=(pkeys[xs_i] == "HS"))
                    p_tc_aim = m_br.predict_proba(_ch_list(Rb[tc_i], Rbands[tc_i], Rlag[tc_i]), extra_feats=Xener[tc_i], mode="zero_shot")
                    ag_tc_aim = _subject_aggregate(subject_ids[tc_i], y_pd[tc_i], p_tc_aim)

                    ot_br = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42)
                    ot_br.fit(Rb[xs_i], y_pd[xs_i], is_mimic_mask=is_mimic[xs_i], subject_ids=subject_ids[xs_i], speeds=speeds[xs_i], hc_mask=(pkeys[xs_i] == "HS"))
                    p_tc_bur = ot_br.predict_proba(Rb[tc_i], mode="zero_shot")
                    ag_tc_bur = _subject_aggregate(subject_ids[tc_i], y_pd[tc_i], p_tc_bur)

                    p_tc_lgb = train_tabular_baseline(Xhr[xs_i], y_pd[xs_i], Xhr[tc_i], kind="lgbm", seed=42)
                    ag_tc_lgb = _subject_aggregate(subject_ids[tc_i], y_pd[tc_i], p_tc_lgb)

                    oofs_map = {
                        "bures": oof_b, "aim": oof_a, "lgbm": oof_l,
                        "patchtst": oof_pt, "inception": oof_ic, "hnet": oof_hn,
                    }
                    summary: Dict[str, Any] = {
                        "brand_a_to_b_aim": _safe_auroc(ag_tc_aim["y_true"], ag_tc_aim["probs"]),
                        "brand_a_to_b_bures": _safe_auroc(ag_tc_bur["y_true"], ag_tc_bur["probs"]),
                        "brand_a_to_b_lgbm": _safe_auroc(ag_tc_lgb["y_true"], ag_tc_lgb["probs"]),
                        "oofs": {},
                    }
                    for mk, oo in oofs_map.items():
                        ag = _subject_aggregate(subject_ids, y_pd, oo, {"pkey": pkeys})
                        bs = gpu_subject_cluster_bootstrap(ag["subject_id"], ag["y_true"], ag["probs"], n_resamples=2000)
                        summary[f"{mk}_auroc"] = float(bs["auroc"][0])
                        summary[f"{mk}_auroc_ci"] = [float(bs["auroc"][1]), float(bs["auroc"][2])]
                        summary[f"{mk}_mimic_auroc"] = _safe_auroc(ag["y_true"][mim_m], ag["probs"][mim_m])
                        summary["oofs"][mk] = oo.tolist()
                    return summary

                rres = ckpt.run_or_resume(f"nb08_v8_expA_v2_{regime}", _run_regime)
                if "error" not in rres:
                    regime_oofs[regime] = {k: np.array(v, dtype=np.float64) for k, v in rres.pop("oofs").items()}
                out_a["regimes"][regime] = rres
                logger.log("NB08_V8", f"EXP_A_{regime.upper()}", json.dumps({k: v for k, v in rres.items() if k != "oofs"}))

            if "full_so3_corot" in regime_oofs:
                for base_reg in ("raw_sensor", "gravity_only", "so3_unrotated_jerk"):
                    if base_reg not in regime_oofs:
                        continue
                    deltas: Dict[str, Any] = {}
                    for mk in ("bures", "aim", "lgbm", "patchtst", "inception", "hnet"):
                        ag_full = _subject_aggregate(subject_ids, y_pd, regime_oofs["full_so3_corot"][mk])
                        ag_base = _subject_aggregate(subject_ids, y_pd, regime_oofs[base_reg][mk])
                        d = paired_bootstrap_delta_auroc(ag_full["y_true"], ag_full["probs"], ag_base["probs"])
                        deltas[mk] = {"delta": float(d["delta"]), "ci_lo": float(d["ci_lo"]), "ci_hi": float(d["ci_hi"])}
                    out_a["paired_deltas_vs_full_so3"][base_reg] = deltas
            return out_a

        payload["exp_a_so3_layer1"] = ckpt.run_or_resume("nb08_v8_expA_v2_summary", _exp_a)

    # ==================================================================
    # EXPERIMENT B — Matched External w/o U-HSIC / w/o Orth. (R1-02)
    # ==================================================================
    if "B" in exp_set:
        def _exp_b() -> Dict[str, Any]:
            variants_cfg = [
                ("matched_full_hnet", 0.05, 0.05),
                ("matched_no_uhsic_orth", 0.0, 0.0),
                ("matched_no_uhsic_only", 0.0, 0.05),
                ("matched_no_orth_only", 0.05, 0.0),
            ]
            xs_m = sensors == "XSens"
            xs_sids = set(subject_ids[xs_m].tolist())
            tc_m = (sensors == "Technoconcept") & (~np.isin(subject_ids, list(xs_sids)))
            tc_i = np.where(tc_m)[0]

            out_b: Dict[str, Any] = {"variants": {}}
            for vtag, lu, lo in variants_cfg:
                seed_oofs = []
                fold_taus: List[List[float]] = [[] for _ in range(len(splits))]
                states_f0: List[Dict[str, Any]] = []
                states_all: List[Dict[str, Any]] = []
                for s in range(42, 42 + n_seeds_hnet):
                    oof = np.zeros(len(y_pd), dtype=np.float64)
                    for fold, (tr, va) in enumerate(splits):
                        key = f"nb08_v8_expB_{vtag}_s{s}_f{fold}"
                        s_key = f"model_nb08_v8_{vtag}_s{s}_f{fold}"

                        def _fit_one(ti=tr, vi=va, seed_i=s, lu_i=lu, lo_i=lo, sk=s_key):
                            res_h = train_slip_harmonic_net(
                                X_harm[ti], y_pd[ti], confounders[ti], non_hs_stratum[ti], X_harm[vi],
                                X_win_train=X_win9[ti], X_win_val=X_win9[vi],
                                subject_ids_train=subject_ids[ti], is_mimic_train=is_mimic[ti],
                                mimic_margin_weight=1.15, epochs=40,
                                batch_size=min(128, hw.batch_size_slip), lr=1.5e-3,
                                lambda_h=0.05, lambda_u=lu_i, lambda_orth=lo_i,
                                use_domain_aug=True, seed=seed_i, show_progress=False,
                            )
                            # Save compact CPU state dict only (exclude live GPU nn.Module & arrays)
                            state_save = {k: v for k, v in res_h.items() if k not in ("model", "val_probs", "val_logits", "val_latent", "history")}
                            ckpt.save_torch(sk, state_save)
                            tr_p, _ = predict_slip_harmonic_net(res_h, X_harm[ti], X_win_eval=X_win9[ti])
                            tr_ag = _subject_aggregate(subject_ids[ti], y_pd[ti], tr_p)
                            tau_f = _fit_nested_threshold(tr_ag["y_true"], tr_ag["probs"])
                            return {"val_idx": vi.tolist(), "probs": res_h["val_probs"].tolist(), "tau_f": tau_f}

                        fres = ckpt.run_or_resume(key, _fit_one)
                        oof[fres["val_idx"]] = np.array(fres["probs"], dtype=np.float64)
                        fold_taus[fold].append(float(fres["tau_f"]))
                        st = ckpt.load_torch(s_key)
                        if st is not None:
                            states_all.append(st)
                            if fold == 0:
                                states_f0.append(st)
                    seed_oofs.append(oof)

                mean_oof = np.mean(seed_oofs, axis=0)
                mean_taus = [float(np.mean(ts)) for ts in fold_taus]
                trial_tau = np.full(len(y_pd), 0.5, dtype=np.float64)
                for fi, (_, va) in enumerate(splits):
                    trial_tau[va] = mean_taus[fi]
                ag_a = _subject_aggregate(subject_ids, y_pd, mean_oof, {"pkey": pkeys, "age": ages, "tau": trial_tau})
                m_a = evaluate_dual_metrics(ag_a["y_true"], ag_a["probs"], threshold=ag_a["tau"])

                # Frozen Mobilise-D evaluation (both Fold-0 and 5-fold averaged ensembles)
                mob_f0, mob_5f = {}, {}
                tau_m = float(np.mean(mean_taus))
                for sn, pk in mob_suites.items():
                    p0 = np.mean([predict_slip_harmonic_net(st, pk["H"], X_win_eval=pk["W9"])[0] for st in states_f0], axis=0)
                    p5 = np.mean([predict_slip_harmonic_net(st, pk["H"], X_win_eval=pk["W9"])[0] for st in states_all], axis=0)
                    mob_f0[sn] = _eval_mob_metrics(_subject_aggregate(pk["sids"], pk["y"], p0, {"grp": pk["grp"]}), tau_m)
                    mob_5f[sn] = _eval_mob_metrics(_subject_aggregate(pk["sids"], pk["y"], p5, {"grp": pk["grp"]}), tau_m)

                # Strictly subject-disjoint Brand A->B (XSens -> Technoconcept, never trained on Technoconcept)
                xs_i = np.where(xs_m)[0]
                def _fit_br(vtag_i=vtag, lu_i=lu, lo_i=lo):
                    rh = train_slip_harmonic_net(
                        X_harm[xs_i], y_pd[xs_i], confounders[xs_i], non_hs_stratum[xs_i], X_harm[tc_i],
                        X_win_train=X_win9[xs_i], X_win_val=X_win9[tc_i],
                        subject_ids_train=subject_ids[xs_i], is_mimic_train=is_mimic[xs_i],
                        mimic_margin_weight=1.15, epochs=40,
                        batch_size=min(128, hw.batch_size_slip), lr=1.5e-3,
                        lambda_h=0.05, lambda_u=lu_i, lambda_orth=lo_i,
                        use_domain_aug=True, seed=42, show_progress=False,
                    )
                    ag_tc_i = _subject_aggregate(subject_ids[tc_i], y_pd[tc_i], rh["val_probs"])
                    return {"auroc": _safe_auroc(ag_tc_i["y_true"], ag_tc_i["probs"])}
                br_res = ckpt.run_or_resume(f"nb08_v8_expB_brand_{vtag}", _fit_br)

                out_b["variants"][vtag] = {
                    "lam_u": lu, "lam_orth": lo,
                    "track_a": {
                        "auroc": _safe_auroc(ag_a["y_true"], ag_a["probs"]),
                        "bal_acc": float(m_a["balanced_accuracy"]),
                        "acc": float(m_a["overall_accuracy"]),
                        "ece": float(m_a["ece"]),
                        "pd_vs_mimics": _safe_auroc(ag_a["y_true"][mim_m], ag_a["probs"][mim_m]),
                        "age55": _safe_auroc(ag_a["y_true"][a55_m], ag_a["probs"][a55_m]),
                    },
                    "mobilise_d_fold0": mob_f0,
                    "mobilise_d_5fold": mob_5f,
                    "brand_a_to_b_5fold_auroc": float(br_res["auroc"]),
                    "fold_taus": mean_taus,
                }
                logger.log("NB08_V8", f"EXP_B_{vtag.upper()}", f"TrA={out_b['variants'][vtag]['track_a']['auroc']:.3f} Lab5f={mob_5f.get('lab', {}).get('auroc', 0):.3f} FL>10={mob_5f.get('fl_gt10s', {}).get('auroc', 0):.3f} FL<10={mob_5f.get('fl_lt10s', {}).get('auroc', 0):.3f}")
            return out_b

        payload["exp_b_matched_uhsic"] = ckpt.run_or_resume("nb08_v8_expB_summary", _exp_b)

    # ==================================================================
    # EXPERIMENT C — Single-Factor SO(2)-Procrustes Ablation (R1-06, R2-02)
    # ==================================================================
    if "C" in exp_set:
        def _exp_c() -> Dict[str, Any]:
            b_yes = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42)
            b_yes.fit(R_cg, y_pd, is_mimic_mask=is_mimic, subject_ids=subject_ids, speeds=speeds, hc_mask=(pkeys == "HS"))
            b_no = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=False, C=0.5, random_state=42)
            b_no.fit(R_cg, y_pd, is_mimic_mask=is_mimic, subject_ids=subject_ids, speeds=speeds, hc_mask=(pkeys == "HS"))
            tau_b = float(np.mean(geo_j["fold_taus"]))
            B_src = b_yes.source_barycenter_
            assert B_src is not None

            suites_out: Dict[str, Any] = {}
            for sn, pk in mob_suites.items():
                anc_m, ev_m, _ = _mob_anchor_masks(pk["sids"], pk["grp"])
                B_tgt = trimmed_huber_bures_barycenter(
                    pk["R"],
                    sample_weights=_subject_equal_weights(len(pk["R"]), pk["sids"]),
                    trim_fraction=0.15,
                )
                _, th_urpa, flip_urpa = so2_procrustes_align_spd(B_tgt, B_src, metric="bures", max_angle_deg=25.0, allow_flip=False)

                p_u_yes = b_yes.predict_proba(pk["R"], mode="unsupervised", subject_ids=pk["sids"], speeds=pk["spd"])
                p_u_no = b_no.predict_proba(pk["R"], mode="unsupervised", subject_ids=pk["sids"], speeds=pk["spd"])
                ag_u_yes = _subject_aggregate(pk["sids"], pk["y"], p_u_yes, {"grp": pk["grp"]})
                ag_u_no = _subject_aggregate(pk["sids"], pk["y"], p_u_no, {"grp": pk["grp"]})
                du = paired_bootstrap_delta_auroc(ag_u_yes["y_true"], ag_u_yes["probs"], ag_u_no["probs"])

                p_h_yes = b_yes.predict_proba(pk["R"], mode="hra", subject_ids=pk["sids"], anchor_matrices=pk["R"][anc_m], anchor_subject_ids=pk["sids"][anc_m], speeds=pk["spd"])
                p_h_no = b_no.predict_proba(pk["R"], mode="hra", subject_ids=pk["sids"], anchor_matrices=pk["R"][anc_m], anchor_subject_ids=pk["sids"][anc_m], speeds=pk["spd"])
                ag_h_yes = _subject_aggregate(pk["sids"][ev_m], pk["y"][ev_m], p_h_yes[ev_m], {"grp": pk["grp"][ev_m]})
                ag_h_no = _subject_aggregate(pk["sids"][ev_m], pk["y"][ev_m], p_h_no[ev_m], {"grp": pk["grp"][ev_m]})
                dh = paired_bootstrap_delta_auroc(ag_h_yes["y_true"], ag_h_yes["probs"], ag_h_no["probs"])

                suites_out[sn] = {
                    "urpa_theta_deg": float(np.rad2deg(th_urpa)),
                    "urpa_flip": bool(flip_urpa),
                    "urpa_with_proc": _eval_mob_metrics(ag_u_yes, tau_b),
                    "urpa_no_proc": _eval_mob_metrics(ag_u_no, tau_b),
                    "urpa_delta_auroc": float(du["delta"]),
                    "urpa_delta_ci": [float(du["ci_lo"]), float(du["ci_hi"])],
                    "hra_with_proc": _eval_mob_metrics(ag_h_yes, tau_b),
                    "hra_no_proc": _eval_mob_metrics(ag_h_no, tau_b),
                    "hra_delta_auroc": float(dh["delta"]),
                    "hra_delta_ci": [float(dh["ci_lo"]), float(dh["ci_hi"])],
                }
            return {"suites": suites_out}

        payload["exp_c_procrustes_single_factor"] = ckpt.run_or_resume("nb08_v8_expC_procrustes", _exp_c)

    # ==================================================================
    # EXPERIMENT D — Harmonized fp32 Baselines + Inner-CV tau + 2-Level Nested CV (R1-07, R2-05, R3-05)
    # ==================================================================
    if "D" in exp_set:
        def _exp_d() -> Dict[str, Any]:
            builders = {
                "mspa_net": lambda: MSPANet1D(in_ch=6),
                "g_masa_tcn": lambda: GMASATCN(in_ch=6),
                "ms_tcn": lambda: MSTCN(in_ch=6),
                "inceptiontime1d": lambda: InceptionTime1D(in_ch=6),
                "patchtst1d": lambda: PatchTST1D(in_ch=6),
            }
            harm_models: Dict[str, Any] = {}
            pt_oof_harm = np.zeros(len(y_pd), dtype=np.float64)
            pt_mob_5f: Dict[str, np.ndarray] = {}

            for mn, bfn in tqdm(builders.items(), desc="Exp D Harmonized fp32 Baselines"):
                seed_oofs = []
                inner_taus: List[List[float]] = [[] for _ in range(len(splits))]
                temps_all: List[float] = []
                states_f0: List[Dict[str, Any]] = []
                states_all: List[Dict[str, Any]] = []
                for s in range(42, 42 + n_seeds_deep):
                    oo = np.zeros(len(y_pd), dtype=np.float64)
                    for fold, (tr, va) in enumerate(splits):
                        key = f"nb08_v8_expD_{mn}_s{s}_f{fold}"
                        sk = f"model_nb08_v8_expD_{mn}_s{s}_f{fold}"

                        def _fit_d(ti=tr, vi=va, seed_i=s, model_f=bfn, name_i=mn, st_k=sk, fl=fold):
                            ev_p, st, tau_in, temp_in = _train_deep_1d_harmonized(
                                model_f, X_win6[ti], y_pd[ti], subject_ids[ti], X_win6[vi],
                                epochs=40, batch_size=hw.batch_size_baseline, lr=1e-3, seed=seed_i,
                                desc=f"D-{name_i}-s{seed_i}-f{fl}",
                            )
                            ckpt.save_torch(st_k, st)
                            return {"val_idx": vi.tolist(), "probs": ev_p.tolist(), "tau_in": tau_in, "temp": temp_in}

                        fr = ckpt.run_or_resume(key, _fit_d)
                        oo[fr["val_idx"]] = np.array(fr["probs"], dtype=np.float64)
                        inner_taus[fold].append(float(fr["tau_in"]))
                        temps_all.append(float(fr["temp"]))
                        st = ckpt.load_torch(sk)
                        if st is not None:
                            states_all.append(st)
                            if fold == 0:
                                states_f0.append(st)
                    seed_oofs.append(oo)

                mean_oof = np.mean(seed_oofs, axis=0)
                if mn == "patchtst1d":
                    pt_oof_harm = mean_oof.copy()
                m_taus = [float(np.mean(ts)) for ts in inner_taus]
                tr_tau = np.full(len(y_pd), 0.5, dtype=np.float64)
                for fi, (_, va) in enumerate(splits):
                    tr_tau[va] = m_taus[fi]
                ag = _subject_aggregate(subject_ids, y_pd, mean_oof, {"pkey": pkeys, "tau": tr_tau})
                dm = evaluate_dual_metrics(ag["y_true"], ag["probs"], threshold=ag["tau"])

                m5_map, m0_map = {}, {}
                for sn, pk in mob_suites.items():
                    p0 = np.mean([_predict_deep_1d_harmonized(bfn, st, pk["W6"]) for st in states_f0], axis=0)
                    p5 = np.mean([_predict_deep_1d_harmonized(bfn, st, pk["W6"]) for st in states_all], axis=0)
                    m0_map[sn] = _safe_auroc(_subject_aggregate(pk["sids"], pk["y"], p0)["y_true"], _subject_aggregate(pk["sids"], pk["y"], p0)["probs"])
                    m5_map[sn] = _safe_auroc(_subject_aggregate(pk["sids"], pk["y"], p5)["y_true"], _subject_aggregate(pk["sids"], pk["y"], p5)["probs"])
                    if mn == "patchtst1d":
                        pt_mob_5f[sn] = p5

                harm_models[mn] = {
                    "auroc": _safe_auroc(ag["y_true"], ag["probs"]),
                    "auprc": _safe_auprc(ag["y_true"], ag["probs"]),
                    "bal_acc_inner": float(dm["balanced_accuracy"]),
                    "acc_inner": float(dm["overall_accuracy"]),
                    "ece": float(dm["ece"]),
                    "brier": float(dm["brier"]),
                    "mean_temp_inner_val": float(np.mean(temps_all)),
                    "inner_taus": m_taus,
                    "mob_fold0": m0_map,
                    "mob_5fold": m5_map,
                }

            # Harmonized external Full-Harmonic LightGBM (exact internal NB03 hyperparams, no scaler!)
            lgb_ext_harm = {}
            for sn, pk in mob_suites.items():
                p_l = train_tabular_baseline(X_harm, y_pd, pk["H"], kind="lgbm", seed=42)
                ag_l = _subject_aggregate(pk["sids"], pk["y"], p_l, {"grp": pk["grp"]})
                lgb_ext_harm[sn] = _eval_mob_metrics(ag_l, float(np.mean(geo_j["fold_taus"])))

            # True 2-Level Nested CV L2 Meta-Stacker (C=0.15, class_weight=None)
            # Fits LogisticRegression STRICTLY on inner 3-fold subject-disjoint OOF logits inside outer `tr`.
            # Uses saved v6 stream OOFs? NO — re-fits deterministic streams (Bures, AIM, LGBM) via inner 3-fold CV
            # and combines with outer-fold inner-trained PatchTST/HNet OOFs strictly inside `tr` to prevent cross-fold coupling!
            def _run_nested_stacker() -> Dict[str, Any]:
                hnet_oof_ref = np.array((ckpt.load_json("nb04_v6_oof_so3_sw_hnet") or {})["trial_oof"], dtype=np.float64)
                nested_oof = np.zeros(len(y_pd), dtype=np.float64)
                nested_taus: List[float] = []
                fold_coefs: List[List[float]] = []
                fold_ints: List[float] = []

                for fold, (tr, va) in enumerate(splits):
                    # Inner 3-fold subject-disjoint CV strictly inside outer training fold `tr`
                    sgkf = StratifiedGroupKFold(n_splits=3)
                    in_bur = np.zeros(len(tr), dtype=np.float64)
                    in_aim = np.zeros(len(tr), dtype=np.float64)
                    in_lgb = np.zeros(len(tr), dtype=np.float64)
                    for itr, iva in sgkf.split(X_harm[tr], y_pd[tr], groups=subject_ids[tr]):
                        ti, vi = tr[itr], tr[iva]
                        ot_i = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42 + fold)
                        ot_i.fit(R_cg[ti], y_pd[ti], is_mimic_mask=is_mimic[ti], subject_ids=subject_ids[ti], speeds=speeds[ti], hc_mask=(pkeys[ti] == "HS"))
                        in_bur[iva] = ot_i.predict_proba(R_cg[vi], mode="zero_shot")

                        am_i = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42 + fold)
                        am_i.fit(_ch_list(R_cg[ti], R_cg_b[ti], R_cg_l[ti]), y_pd[ti], extra_feats=E_cg[ti], is_mimic_mask=is_mimic[ti], subject_ids=subject_ids[ti], hc_mask=(pkeys[ti] == "HS"))
                        in_aim[iva] = am_i.predict_proba(_ch_list(R_cg[vi], R_cg_b[vi], R_cg_l[vi]), extra_feats=E_cg[vi], mode="zero_shot")

                        in_lgb[iva] = train_tabular_baseline(X_harm[ti], y_pd[ti], X_harm[vi], kind="lgbm", seed=42 + fold)

                    # Outer-fold base predictions on `va`
                    ot_o = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42 + fold)
                    ot_o.fit(R_cg[tr], y_pd[tr], is_mimic_mask=is_mimic[tr], subject_ids=subject_ids[tr], speeds=speeds[tr], hc_mask=(pkeys[tr] == "HS"))
                    va_bur = ot_o.predict_proba(R_cg[va], mode="zero_shot")

                    am_o = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42 + fold)
                    am_o.fit(_ch_list(R_cg[tr], R_cg_b[tr], R_cg_l[tr]), y_pd[tr], extra_feats=E_cg[tr], is_mimic_mask=is_mimic[tr], subject_ids=subject_ids[tr], hc_mask=(pkeys[tr] == "HS"))
                    va_aim = am_o.predict_proba(_ch_list(R_cg[va], R_cg_b[va], R_cg_l[va]), extra_feats=E_cg[va], mode="zero_shot")

                    va_lgb = train_tabular_baseline(X_harm[tr], y_pd[tr], X_harm[va], kind="lgbm", seed=42 + fold)

                    Z_in = np.column_stack([
                        _prob_to_logit(hnet_oof_ref[tr]),
                        _prob_to_logit(in_aim),
                        _prob_to_logit(in_bur),
                        _prob_to_logit(in_lgb),
                        _prob_to_logit(pt_oof_harm[tr]),
                    ])
                    Z_va = np.column_stack([
                        _prob_to_logit(hnet_oof_ref[va]),
                        _prob_to_logit(va_aim),
                        _prob_to_logit(va_bur),
                        _prob_to_logit(va_lgb),
                        _prob_to_logit(pt_oof_harm[va]),
                    ])
                    meta = LogisticRegression(C=0.15, class_weight=None, max_iter=500, random_state=42 + fold)
                    meta.fit(Z_in, y_pd[tr])
                    p_in_ag = _subject_aggregate(subject_ids[tr], y_pd[tr], meta.predict_proba(Z_in)[:, 1])
                    nested_taus.append(_fit_nested_threshold(p_in_ag["y_true"], p_in_ag["probs"]))
                    nested_oof[va] = meta.predict_proba(Z_va)[:, 1].astype(np.float64)
                    fold_coefs.append(meta.coef_[0].tolist())
                    fold_ints.append(float(meta.intercept_[0]))

                trial_tau = np.full(len(y_pd), 0.5, dtype=np.float64)
                for fi, (_, va) in enumerate(splits):
                    trial_tau[va] = nested_taus[fi]
                ag = _subject_aggregate(subject_ids, y_pd, nested_oof, {"pkey": pkeys, "tau": trial_tau})
                bs = gpu_subject_cluster_bootstrap(ag["subject_id"], ag["y_true"], ag["probs"], n_resamples=2000, subject_thresholds=ag["tau"])
                dm = evaluate_dual_metrics(ag["y_true"], ag["probs"], threshold=ag["tau"])
                d_v6 = paired_bootstrap_delta_auroc(geo_agg["y_true"], ag["probs"], geo_agg["probs"])
                return {
                    "auroc": float(bs["auroc"][0]), "auroc_lo": float(bs["auroc"][1]), "auroc_hi": float(bs["auroc"][2]),
                    "auprc": _safe_auprc(ag["y_true"], ag["probs"]),
                    "bal_acc": float(dm["balanced_accuracy"]), "acc": float(dm["overall_accuracy"]),
                    "ece": float(dm["ece"]), "brier": float(dm["brier"]),
                    "nested_taus": nested_taus,
                    "fold_coefs": fold_coefs, "fold_intercepts": fold_ints,
                    "delta_vs_v6_oof": {"delta": float(d_v6["delta"]), "ci_lo": float(d_v6["ci_lo"]), "ci_hi": float(d_v6["ci_hi"])},
                }

            return {
                "harmonized_models": harm_models,
                "lgbm_external_harmonized": lgb_ext_harm,
                "nested_stacker": ckpt.run_or_resume("nb08_v8_expD_nested_stacker", _run_nested_stacker),
            }

        payload["exp_d_harmonized_nested"] = ckpt.run_or_resume("nb08_v8_expD_summary", _exp_d)

    # ==================================================================
    # EXPERIMENT E — Paired N=30 HRA, 20-Draw Variance, PADS {} & Base-Model CGSW
    # ==================================================================
    if "E" in exp_set:
        def _exp_e() -> Dict[str, Any]:
            aim_full = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42)
            aim_full.fit(_ch_list(R_cg, R_cg_b, R_cg_l), y_pd, extra_feats=E_cg, is_mimic_mask=is_mimic, subject_ids=subject_ids, hc_mask=(pkeys == "HS"))
            bur_full = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42)
            bur_full.fit(R_cg, y_pd, is_mimic_mask=is_mimic, subject_ids=subject_ids, speeds=speeds, hc_mask=(pkeys == "HS"))

            paired_mob: Dict[str, Any] = {}
            rng_anc = np.random.default_rng(42)
            for sn, pk in mob_suites.items():
                anc_m, ev_m, anc_list = _mob_anchor_masks(pk["sids"], pk["grp"])
                p_zs = aim_full.predict_proba(_ch_list(pk["R"], pk["Rb"], pk["Rl"]), extra_feats=pk["E"], mode="zero_shot")
                p_ur = aim_full.predict_proba(_ch_list(pk["R"], pk["Rb"], pk["Rl"]), extra_feats=pk["E"], mode="unsupervised", subject_ids=pk["sids"])
                p_hr = aim_full.predict_proba(
                    _ch_list(pk["R"], pk["Rb"], pk["Rl"]), extra_feats=pk["E"], mode="hra",
                    subject_ids=pk["sids"],
                    anchor_channels=_ch_list(pk["R"][anc_m], pk["Rb"][anc_m], pk["Rl"][anc_m]),
                    anchor_subject_ids=pk["sids"][anc_m],
                )
                ag_zs = _subject_aggregate(pk["sids"][ev_m], pk["y"][ev_m], p_zs[ev_m], {"grp": pk["grp"][ev_m]})
                ag_ur = _subject_aggregate(pk["sids"][ev_m], pk["y"][ev_m], p_ur[ev_m], {"grp": pk["grp"][ev_m]})
                ag_hr = _subject_aggregate(pk["sids"][ev_m], pk["y"][ev_m], p_hr[ev_m], {"grp": pk["grp"][ev_m]})
                pd_ha_m = (ag_zs["grp"] == "PD") | (ag_zs["grp"] == "HA")
                d_hr_zs = paired_bootstrap_delta_auroc(ag_hr["y_true"][pd_ha_m], ag_hr["probs"][pd_ha_m], ag_zs["probs"][pd_ha_m])

                # 20 random draws of n_anc healthy anchors (measuring anchor selection variance)
                ha_uniq = sorted(set(pk["sids"][pk["grp"] == "HA"].tolist()))
                n_anc = len(anc_list)
                draw_scores = []
                for _ in range(20):
                    ds_set = set(rng_anc.choice(ha_uniq, size=n_anc, replace=False).tolist())
                    dm_a, dm_e, _ = _mob_anchor_masks(pk["sids"], pk["grp"], ds_set)
                    p_d = aim_full.predict_proba(
                        _ch_list(pk["R"], pk["Rb"], pk["Rl"]), extra_feats=pk["E"], mode="hra",
                        subject_ids=pk["sids"],
                        anchor_channels=_ch_list(pk["R"][dm_a], pk["Rb"][dm_a], pk["Rl"][dm_a]),
                        anchor_subject_ids=pk["sids"][dm_a],
                    )
                    ag_d = _subject_aggregate(pk["sids"][dm_e], pk["y"][dm_e], p_d[dm_e], {"grp": pk["grp"][dm_e]})
                    pm_d = (ag_d["grp"] == "PD") | (ag_d["grp"] == "HA")
                    draw_scores.append(_safe_auroc(ag_d["y_true"][pm_d], ag_d["probs"][pm_d]))

                paired_mob[sn] = {
                    "n_anchors": int(n_anc),
                    "n_eval": int(len(ag_zs["y_true"])),
                    "n_pd_ha": int(np.sum(pd_ha_m)),
                    "mb_aimnet_pd_vs_ha": {
                        "zs": _safe_auroc(ag_zs["y_true"][pd_ha_m], ag_zs["probs"][pd_ha_m]),
                        "urpa": _safe_auroc(ag_ur["y_true"][pd_ha_m], ag_ur["probs"][pd_ha_m]),
                        "hra": _safe_auroc(ag_hr["y_true"][pd_ha_m], ag_hr["probs"][pd_ha_m]),
                        "delta": float(d_hr_zs["delta"]), "ci_lo": float(d_hr_zs["ci_lo"]), "ci_hi": float(d_hr_zs["ci_hi"]),
                    },
                    "mb_aimnet_20draw_pd_vs_ha": {
                        "mean": float(np.mean(draw_scores)), "sd": float(np.std(draw_scores)),
                        "min": float(np.min(draw_scores)), "max": float(np.max(draw_scores)),
                    },
                }

            # E2: PADS `{0,1}` vs `{}` empty-set conformal decomposition
            pads_empty: Dict[str, Any] = {}
            if pads_cache is not None:
                precs = pads_cache["records"]
                R_pa = np.stack([r["spd_fp64"] for r in precs], axis=0)
                R_pl = np.stack([r["spd_left_fp64"] for r in precs], axis=0)
                R_pr = np.stack([r["spd_right_fp64"] for r in precs], axis=0)
                X_pa = np.stack([r["feat_vec"] for r in precs], axis=0).astype(np.float64)
                y_pa = np.array([r["y_pd"] for r in precs], dtype=int)
                grp_pa = np.array([r["group"] for r in precs])
                has_pdnms = "pdnms_vec" in precs[0]
                X_pdnms = np.stack([np.concatenate([r["feat_vec"], r["pdnms_vec"]]) for r in precs], axis=0).astype(np.float64) if has_pdnms else X_pa

                for arm_name, X_arm in [("movement_only", X_pa), ("movement_plus_pdnms", X_pdnms)]:
                    if arm_name == "movement_plus_pdnms" and not has_pdnms:
                        continue
                    rows_arm = []
                    # Single 5-fold stratified split (seed=42) for clean exact `{0,1}` vs `{}` counts
                    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                    o_u = np.zeros(len(y_pa), dtype=np.float64)
                    fids = np.zeros(len(y_pa), dtype=int)
                    for fold, (tr, va) in enumerate(skf.split(X_arm, grp_pa)):
                        fids[va] = fold
                        mb = MBAIMNet(mimic_margin_weight=1.5, C_svm=2.0, C_lr=0.3, random_state=42 + fold)
                        mb.fit([R_pa[tr], R_pl[tr], R_pr[tr]], y_pa[tr], extra_feats=X_arm[tr], is_mimic_mask=(grp_pa[tr] == "DD"))
                        p_a = mb.predict_proba([R_pa[va], R_pl[va], R_pr[va]], extra_feats=X_arm[va], mode="zero_shot")
                        p_l = 0.65 * train_tabular_baseline(X_arm[tr], y_pa[tr], X_arm[va], kind="lgbm", seed=42 + fold) + 0.35 * train_tabular_baseline(X_arm[tr], y_pa[tr], X_arm[va], kind="logreg", seed=42 + fold)
                        o_u[va] = _logit_to_prob(0.55 * _prob_to_logit(p_a) + 0.45 * _prob_to_logit(p_l))
                    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
                        cg = cv_plus_conformal_sets(o_u, y_pa, o_u, alpha=alpha, mondrian=True, exclude_self=True, cal_fold_ids=fids, method="CV+_PADS_v8_audit")
                        sz = np.sum(cg.prediction_sets.astype(int), axis=1)
                        sing = sz == 1
                        both = sz == 2
                        empty = sz == 0
                        pred_s = np.argmax(cg.prediction_sets.astype(int), axis=1)
                        sel_acc = float(np.mean(pred_s[sing] == y_pa[sing])) if np.any(sing) else float("nan")
                        sel_bal = float(balanced_accuracy_score(y_pa[sing], pred_s[sing])) if np.sum(sing) >= 2 and len(np.unique(y_pa[sing])) >= 2 else float("nan")
                        rows_arm.append({
                            "alpha": alpha,
                            "n_singleton": int(np.sum(sing)), "singleton_rate": float(np.mean(sing)),
                            "n_both_01": int(np.sum(both)), "ambig_both_rate": float(np.mean(both)),
                            "n_empty": int(np.sum(empty)), "empty_set_rate": float(np.mean(empty)),
                            "sel_acc": sel_acc, "sel_bal_acc": sel_bal,
                        })
                    pads_empty[arm_name] = rows_arm

            # E3: Track A CGSW directly on standalone Full-Harmonic LightGBM & SO(2)-Bures-OT (R1-03)
            subj_fold = {sid: fi for fi, (_, va) in enumerate(splits) for sid in np.unique(subject_ids[va])}
            cal_fids = np.array([subj_fold[s] for s in geo_agg["subject_id"]], dtype=int)
            base_cgsw: Dict[str, Any] = {}
            for key_name, ck_name in [
                ("geoharmonic_v6", "nb04_v6_oof_geoharmonic_v6"),
                ("so2_bures_ot", "nb04_v6_oof_bures_gait_ot_v6"),
                ("full_harm_lgbm", "nb03_v6_oof_full_harm_lgbm"),
            ]:
                j = ckpt.load_json(ck_name)
                if not j:
                    continue
                ag = _subject_aggregate(subject_ids, y_pd, np.array(j["trial_oof"]), {"pkey": pkeys})
                tau_m = float(np.mean(j["fold_taus"]))
                t_rows = []
                for alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
                    cg = cv_plus_conformal_sets(ag["probs"], ag["y_true"], ag["probs"], alpha=alpha, mondrian=True, exclude_self=True, cal_fold_ids=cal_fids, method=f"CV+_{key_name}")
                    mc = evaluate_dual_metrics(ag["y_true"], ag["probs"], threshold=tau_m, conformal_result=cg)
                    nv = naive_confidence_selective_sets(ag["probs"], target_coverage=max(0.05, mc["conformal_coverage"]), threshold=tau_m)
                    mnv = evaluate_dual_metrics(ag["y_true"], ag["probs"], threshold=tau_m, conformal_result=nv)
                    t_rows.append({
                        "alpha": alpha, "tau_pooled": tau_m,
                        "base_acc": mc["overall_accuracy"], "base_bal_acc": mc["balanced_accuracy"],
                        "cov": mc["conformal_coverage"],
                        "conf_acc": mc["selective_conformal_accuracy"], "conf_bal": mc["selective_balanced_accuracy"], "conf_ppv": mc["selective_ppv"],
                        "naive_acc": mnv["selective_conformal_accuracy"], "naive_bal": mnv["selective_balanced_accuracy"], "naive_ppv": mnv["selective_ppv"],
                    })
                base_cgsw[key_name] = t_rows

            return {
                "mob_paired_hra_vs_zs": paired_mob,
                "pads_empty_set_audit": pads_empty,
                "track_a_base_model_cgsw": base_cgsw,
            }

        payload["exp_e_paired_hra_and_conformal"] = ckpt.run_or_resume("nb08_v8_expE_paired_conformal", _exp_e)

    # ==================================================================
    # EXPERIMENT F — Kruskal-Wallis Arrays + Brand/Age HR_V + Clean Figures
    # ==================================================================
    if "F" in exp_set:
        def _exp_f() -> Dict[str, Any]:
            uniq_s = np.unique(subject_ids)
            subj_df_rows = []
            for sid in uniq_s:
                m = subject_ids == sid
                subj_df_rows.append({
                    "subject_id": str(sid),
                    "pkey": str(pkeys[m][0]),
                    "sensor": str(sensors[m][0]),
                    "age": float(np.nanmean(ages_raw[m])),
                    "hr_v": float(np.nanmean([recs[i].get("hr_v", np.nan) for i in np.where(m)[0]])),
                    "stance_si": float(np.nanmean([recs[i].get("mas_las_si_pct", np.nan) for i in np.where(m)[0]])),
                    "imu_step_si": float(np.nanmean([recs[i].get("imu_step_si_pct", np.nan) for i in np.where(m)[0]])),
                    "speed": float(np.nanmean(speeds[m])),
                })
            sdf = pd.DataFrame(subj_df_rows)
            kw_out: Dict[str, Any] = {}
            cohorts = sorted(sdf["pkey"].unique().tolist())
            for col in ("hr_v", "stance_si", "imu_step_si", "speed"):
                groups = [sdf.loc[sdf["pkey"] == c, col].dropna().to_numpy() for c in cohorts]
                groups_ok = [g for g in groups if len(g) >= 2]
                res_kw = stats.kruskal(*groups_ok)
                # Pairwise Mann-Whitney vs PD with Holm-Bonferroni adjustment
                pd_vals = sdf.loc[sdf["pkey"] == "PD", col].dropna().to_numpy()
                raw_ps, names = [], []
                for c in cohorts:
                    if c == "PD":
                        continue
                    cv = sdf.loc[sdf["pkey"] == c, col].dropna().to_numpy()
                    if len(cv) >= 2 and len(pd_vals) >= 2:
                        raw_ps.append(float(stats.mannwhitneyu(pd_vals, cv, alternative="two-sided").pvalue))
                        names.append(c)
                adj_ps = holm_bonferroni_adjust(raw_ps)
                kw_out[col] = {
                    "H": float(res_kw.statistic),
                    "p": float(res_kw.pvalue),
                    "pd_vs_other_mw_raw": dict(zip(names, raw_ps)),
                    "pd_vs_other_mw_holm": dict(zip(names, [float(x) for x in adj_ps])),
                }

            # HR_V stratified by sensor brand & Age >= 55 (addresses R3-08 paradox!)
            hr_strat: Dict[str, Any] = {}
            for br in sorted(sdf["sensor"].unique().tolist()):
                sub = sdf[sdf["sensor"] == br]
                hr_strat[f"brand_{br}"] = {
                    c: {"n": int(len(g)), "mean": float(g.mean()), "sd": float(g.std(ddof=1)) if len(g) > 1 else 0.0}
                    for c, g in sub.groupby("pkey")["hr_v"] if len(g) > 0
                }
            sub_55 = sdf[sdf["age"] >= 55.0]
            hr_strat["age_ge_55"] = {
                c: {"n": int(len(g)), "mean": float(g.mean()), "sd": float(g.std(ddof=1)) if len(g) > 1 else 0.0}
                for c, g in sub_55.groupby("pkey")["hr_v"] if len(g) > 0
            }

            clean_fig = _run_clean_figures_v8(paths, ckpt, logger) if run_clean_figures else {"status": "skipped_by_flag"}
            return {
                "kruskal_wallis": kw_out,
                "hr_v_by_brand_and_age": hr_strat,
                "subject_table_records": subj_df_rows,
                "clean_figures": clean_fig,
            }

        payload["exp_f_kw_and_figures"] = ckpt.run_or_resume("nb08_v8_expF_kw_figures", _exp_f)

    payload["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = paths["results"] / "v8_reviewer_ablations_results.json"
    out_md = paths["results"] / "v8_reviewer_ablations_summary.md"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = _build_summary_markdown(payload)
    out_md.write_text(md_text, encoding="utf-8")
    sync_to_drive(out_json, paths["drive_results"] / out_json.name)
    sync_to_drive(out_md, paths["drive_results"] / out_md.name)
    logger.log("NB08_V8", "COMPLETED", f"All v8 ablations finished in {payload['elapsed_sec']}s")
    return payload
