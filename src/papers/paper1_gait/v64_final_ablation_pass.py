"""Paper #1 (v6.4) Final Verification Pass:
1. Unconfounded Table IV SO3-SW-HNet single-factor ablations (exact v6.1 hyperparams + inner ES, 10 seeds)
2. Layer-1 Canonical SO(3) Co-Rotation Empirical Ablation (Raw vs Gravity-Only vs Unrotated-Jerk vs Full SO(3))
   on Track A Clinical Gait (N=260, 5-fold CV) + Cross-Brand XSens->Technoconcept (N=144)
3. Strictly Fold-Disjoint Per-Seed Track C (PADS) Conformal Risk-Coverage (zero cross-seed fold mixing)
4. Zero-Patient-Label 10-Healthy-Anchor Logit Offset Calibration (HRA-Cal) on Frozen Mobilise-D
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from fpcsw.dgxh100_utils import (
    CheckpointManager,
    HardwareProfile,
    RunLogger,
    configure_deterministic_precision,
    configure_single_thread_blas,
    sync_to_drive,
)
from fpcsw.layer2_conformal import (
    compute_kmm_weights,
    compute_mlls_prior_shift,
    cv_plus_conformal_sets,
    evaluate_dual_metrics,
)
from fpcsw.layer3_xai_audit import gpu_subject_cluster_bootstrap, paired_bootstrap_delta_auroc
from papers.paper1_gait.baselines import train_tabular_baseline
from papers.paper1_gait.bures_gait_ot import BuresGaitOT, MBAIMNet, build_multiband_spd_bank
from papers.paper1_gait.data_audit import G_MPS2, enforce_raw_lb_only
from papers.paper1_gait.physics_preprocessing import (
    canonical_anatomical_so3_align,
    extract_fourier_stride_harmonics,
    harmonize_imu_signal,
    segment_yaw_gated_straight_bouts,
    static_phase_so3_gravity_align,
)
from papers.paper1_gait.slip_harmonic_net import predict_slip_harmonic_net, train_slip_harmonic_net
from papers.paper1_gait.stage_runners_v6 import (
    _build_canonical_splits,
    _fit_nested_threshold,
    _logit_to_prob,
    _prob_to_logit,
    _subject_aggregate,
    _unpack_drive_archive,
)


def _extract_cg_trial_regime(args: Tuple[str, str, str]) -> Optional[Dict[str, Any]]:
    """Extract a single Clinical Gait trial under one of 4 Layer-1 coordinate-frame regimes."""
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
        # Use identical straight-bout segment indices across all 4 regimes for fair apples-to-apples comparison
        acc_ref, gyro_ref, _, _ = canonical_anatomical_so3_align(harm["acc"], harm["gyro"], harm["jerk"], fs_hz=100.0)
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
            jerk_b = j_seg  # Intentionally unrotated jerk to isolate co-rotation effect!
        elif regime == "full_so3_corot":
            acc_b, gyro_b, jerk_b, _ = canonical_anatomical_so3_align(a_seg, g_seg, j_seg, fs_hz=100.0)
            assert jerk_b is not None
        else:
            raise ValueError(f"Unknown regime: {regime}")

        feats = extract_fourier_stride_harmonics(acc_b, gyro_b, fs_hz=100.0, k_max=10)
        spd_bank = build_multiband_spd_bank(acc_b, jerk_b, gyro_b, fs_hz=100.0, stride_freq_hz=feats["stride_freq_hz"])

        # Match exact subject/pathology/sensor tags from cohort_loaders.py
        sid = str(meta.get("subject", lb_path.stem))
        raw_path = str(meta.get("pathologyGroup", meta.get("pathology", "HS"))).upper()
        if "PD" in raw_path or "PARKIN" in raw_path:
            pkey = "PD"
        elif "HS" in raw_path or "HEALTHY" in raw_path:
            pkey = "HS"
        elif "CVA" in raw_path or "STROKE" in raw_path:
            pkey = "CVA"
        elif "CIPN" in raw_path:
            pkey = "CIPN"
        elif "RIL" in raw_path:
            pkey = "RIL"
        elif "HOA" in raw_path:
            pkey = "HOA"
        elif "KOA" in raw_path:
            pkey = "KOA"
        elif "ACL" in raw_path:
            pkey = "ACL"
        else:
            pkey = raw_path[:6]
        raw_sensor = str(meta.get("sensor", meta.get("imu", "XSens"))).strip()
        sensor_brand = "Technoconcept" if "techno" in raw_sensor.lower() else ("XSens" if "xsens" in raw_sensor.lower() else raw_sensor)

        return {
            "trial_id": lb_path.stem,
            "subject_id": sid,
            "pathology_key": pkey,
            "sensor": sensor_brand,
            "harmonic_vec": feats["harmonic_vec"].astype(np.float32),
            "spd_fp64": spd_bank["spd_broad"],
            "spd_bands_fp64": spd_bank["spd_bands"],
            "spd_lag_fp64": spd_bank["spd_lag"],
            "energy_vec": spd_bank["energy_vec"],
        }
    except Exception:
        return None


def run_v64_final_ablation_pass(
    paths: Dict[str, Path],
    hw: HardwareProfile,
    ckpt: CheckpointManager,
    logger: RunLogger,
    *,
    n_seeds: int = 10,
) -> Dict[str, Any]:
    t0 = time.time()
    configure_single_thread_blas()
    configure_deterministic_precision(42)
    logger.log("V64_PASS", "STARTED", "Running v6.4 unconfounded ablations, Layer-1 SO(3) proof, fold-disjoint PADS conformal & HRA-Cal")

    cg_cache = ckpt.load_torch("nb02_v6_clinical_gait_cache")
    pads_cache = ckpt.load_torch("nb02_v6_pads_cache")
    geo_j = ckpt.load_json("nb04_v6_oof_geoharmonic_v6")
    hnet_j = ckpt.load_json("nb04_v6_oof_so3_sw_hnet")
    assert cg_cache is not None and geo_j is not None and hnet_j is not None

    recs = cg_cache["records"]
    X_harm = np.stack([r["harmonic_vec"] for r in recs], axis=0).astype(np.float32)
    X_win9 = np.stack([r["window_9x1000"] for r in recs], axis=0).astype(np.float32)
    subject_ids = np.array([r["subject_id"] for r in recs])
    pkeys = np.array([r["pathology_key"] for r in recs])
    ages = np.array([r["age"] for r in recs], dtype=np.float32)
    ages = np.where(np.isfinite(ages), ages, float(np.nanmedian(ages)))
    speeds = np.array([r["v_walk"] for r in recs], dtype=np.float32)
    y_pd = (pkeys == "PD").astype(int)
    is_mimic = (pkeys != "PD") & (pkeys != "HS")
    slow_stratum = (pkeys != "HS").astype(np.int64)
    confounders = np.column_stack([speeds, ages]).astype(np.float32)
    splits = _build_canonical_splits(subject_ids, pkeys, ckpt)

    # ------------------------------------------------------------------
    # EXPERIMENT 1: Unconfounded Single-Factor Table IV Neural Ablations
    # Exact v6.1 parent hyperparams: lam_h=0.05, lam_u=0.05, lam_orth=0.05, mimic_w=1.15, use_inner_es=True
    # ------------------------------------------------------------------
    def _run_matched_ablation(tag: str, *, use_wave: bool, lam_h: float, lam_u: float, lam_orth: float) -> Tuple[np.ndarray, List[float]]:
        seed_oofs = []
        fold_taus: List[List[float]] = [[] for _ in range(len(splits))]
        for seed in range(42, 42 + n_seeds):
            oof = np.zeros(len(y_pd), dtype=np.float64)
            for fold, (tr, va) in enumerate(splits):
                key = f"nb04_v64_{tag}_s{seed}_f{fold}"

                def _fit_one(ti=tr, vi=va, s=seed):
                    out = train_slip_harmonic_net(
                        X_harm[ti], y_pd[ti], confounders[ti], slow_stratum[ti], X_harm[vi],
                        X_win_train=X_win9[ti] if use_wave else None,
                        X_win_val=X_win9[vi] if use_wave else None,
                        subject_ids_train=subject_ids[ti],
                        is_mimic_train=is_mimic[ti],
                        mimic_margin_weight=1.15,
                        epochs=40,
                        batch_size=min(128, hw.batch_size_slip),
                        lr=1.5e-3,
                        lambda_h=lam_h,
                        lambda_u=lam_u,
                        lambda_orth=lam_orth,
                        use_domain_aug=use_wave,
                        seed=s,
                        show_progress=False,
                    )
                    tr_p, _ = predict_slip_harmonic_net(out, X_harm[ti], X_win_eval=X_win9[ti] if use_wave else None)
                    tr_agg = _subject_aggregate(subject_ids[ti], y_pd[ti], tr_p)
                    tau_f = _fit_nested_threshold(tr_agg["y_true"], tr_agg["probs"])
                    return {"val_idx": vi.tolist(), "probs": out["val_probs"].tolist(), "tau_f": tau_f}

                fres = ckpt.run_or_resume(key, _fit_one)
                oof[fres["val_idx"]] = np.array(fres["probs"], dtype=np.float64)
                fold_taus[fold].append(float(fres["tau_f"]))
            seed_oofs.append(oof)
        return np.mean(seed_oofs, axis=0), [float(np.mean(ts)) for ts in fold_taus]

    geo_agg = _subject_aggregate(subject_ids, y_pd, np.array(geo_j["trial_oof"]), {"pkey": pkeys, "age": ages})
    hnet_agg = _subject_aggregate(subject_ids, y_pd, np.array(hnet_j["trial_oof"]), {"pkey": pkeys, "age": ages})
    mim_m = geo_agg["pkey"] != "HS"
    ril_m = (geo_agg["pkey"] == "PD") | (geo_agg["pkey"] == "RIL")
    a55_m = geo_agg["age"] >= 55.0

    unconfounded_ablations: Dict[str, Any] = {}
    for ab_tag, uw, lh, lu, lo in [
        ("v64_no_uhsic_orth", True, 0.05, 0.0, 0.0),
        ("v64_no_phys_harm", True, 0.0, 0.05, 0.05),
        ("v64_no_waveform", False, 0.05, 0.05, 0.05),
    ]:
        oof_ab, taus_ab = _run_matched_ablation(ab_tag, use_wave=uw, lam_h=lh, lam_u=lu, lam_orth=lo)
        trial_tau = np.full(len(y_pd), 0.5, dtype=np.float64)
        for fi, (_, va) in enumerate(splits):
            trial_tau[va] = taus_ab[fi]
        ag = _subject_aggregate(subject_ids, y_pd, oof_ab, {"pkey": pkeys, "age": ages, "tau": trial_tau})
        b_all = gpu_subject_cluster_bootstrap(ag["subject_id"], ag["y_true"], ag["probs"], n_resamples=2000, subject_thresholds=ag["tau"])
        d_par = paired_bootstrap_delta_auroc(hnet_agg["y_true"], hnet_agg["probs"], ag["probs"])
        d_full = paired_bootstrap_delta_auroc(geo_agg["y_true"], geo_agg["probs"], ag["probs"])
        m_all = evaluate_dual_metrics(ag["y_true"], ag["probs"], threshold=ag["tau"])
        unconfounded_ablations[ab_tag] = {
            "auroc": b_all["auroc"][0], "auroc_lo": b_all["auroc"][1], "auroc_hi": b_all["auroc"][2],
            "bal_acc": b_all["balanced_accuracy"][0], "bal_lo": b_all["balanced_accuracy"][1], "bal_hi": b_all["balanced_accuracy"][2],
            "acc": m_all["overall_accuracy"], "ece": m_all["ece"],
            "pd_vs_mimics": float(roc_auc_score(ag["y_true"][mim_m], ag["probs"][mim_m])),
            "pd_vs_ril": float(roc_auc_score(ag["y_true"][ril_m], ag["probs"][ril_m])),
            "age55_auroc": float(roc_auc_score(ag["y_true"][a55_m], ag["probs"][a55_m])),
            "delta_vs_hnet": -float(d_par["delta"]), "delta_vs_hnet_lo": -float(d_par["ci_hi"]), "delta_vs_hnet_hi": -float(d_par["ci_lo"]),
            "delta_vs_geo": -float(d_full["delta"]), "delta_vs_geo_lo": -float(d_full["ci_hi"]), "delta_vs_geo_hi": -float(d_full["ci_lo"]),
            "trial_oof": oof_ab.tolist(),
        }
        logger.log("V64_PASS", f"ABL_{ab_tag.upper()}", f"AUROC={b_all['auroc'][0]:.3f} (dParent={-d_par['delta']:+.3f}, Age>=55={unconfounded_ablations[ab_tag]['age55_auroc']:.3f})")

    # ------------------------------------------------------------------
    # EXPERIMENT 2: Layer-1 Canonical SO(3) Co-Rotation Ablation
    # ------------------------------------------------------------------
    def _run_so3_ablation() -> Dict[str, Any]:
        cg_dir = _unpack_drive_archive(paths, "clinical_gait_dataset.zip", "clinical_gait", logger)
        lb_files = enforce_raw_lb_only(sorted(cg_dir.rglob("*_LB.txt")))
        tasks_base = [(str(p), str(p.with_name(p.name.replace("_LB.txt", "_meta.json")))) for p in lb_files if p.with_name(p.name.replace("_LB.txt", "_meta.json")).exists()]
        # Align exact trial ordering to cg_cache so the canonical 5-fold split is 100% identical!
        cache_tids = [r["trial_id"] for r in recs]
        task_by_tid = {Path(lb).stem: (lb, mt) for lb, mt in tasks_base}
        ordered_pairs = [task_by_tid[tid] for tid in cache_tids if tid in task_by_tid]

        out_so3: Dict[str, Any] = {"n_matched_trials": len(ordered_pairs), "regimes": {}}
        if len(ordered_pairs) != len(recs):
            out_so3["note"] = f"Matched {len(ordered_pairs)}/{len(recs)} trials"
            return out_so3

        for regime in ("raw_sensor", "gravity_only", "so3_unrotated_jerk", "full_so3_corot"):
            with ProcessPoolExecutor(max_workers=min(8, hw.cpu_workers)) as ex:
                r_recs = list(ex.map(_extract_cg_trial_regime, [(lb, mt, regime) for lb, mt in ordered_pairs]))
            valid = [i for i, r in enumerate(r_recs) if r is not None]
            if len(valid) != len(recs):
                out_so3["regimes"][regime] = {"error": f"Only {len(valid)}/{len(recs)} valid"}
                continue

            Rb = np.stack([r["spd_fp64"] for r in r_recs], axis=0)
            Rbands = np.stack([r["spd_bands_fp64"] for r in r_recs], axis=0)
            Rlag = np.stack([r["spd_lag_fp64"] for r in r_recs], axis=0)
            Xener = np.stack([r["energy_vec"] for r in r_recs], axis=0).astype(np.float64)
            Xharm = np.stack([r["harmonic_vec"] for r in r_recs], axis=0).astype(np.float64)
            sensors_r = np.array([r["sensor"] for r in recs])

            # 1) SO(2)-Bures-OT (5-fold CV)
            oof_b = np.zeros(len(y_pd), dtype=np.float64)
            for fold, (tr, va) in enumerate(splits):
                ot = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42 + fold)
                ot.fit(Rb[tr], y_pd[tr], is_mimic_mask=is_mimic[tr], subject_ids=subject_ids[tr], speeds=speeds[tr], hc_mask=(pkeys[tr] == "HS"))
                oof_b[va] = ot.predict_proba(Rb[va], mode="zero_shot")
            ag_b = _subject_aggregate(subject_ids, y_pd, oof_b, {"pkey": pkeys})

            # 2) MB-AIMNet (5-fold CV)
            def _chs(idx):
                return [Rb[idx], Rbands[idx, 0], Rbands[idx, 1], Rbands[idx, 2], Rbands[idx, 3], Rlag[idx]]
            oof_a = np.zeros(len(y_pd), dtype=np.float64)
            for fold, (tr, va) in enumerate(splits):
                m = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42 + fold)
                m.fit(_chs(tr), y_pd[tr], extra_feats=Xener[tr], is_mimic_mask=is_mimic[tr], subject_ids=subject_ids[tr], hc_mask=(pkeys[tr] == "HS"))
                oof_a[va] = m.predict_proba(_chs(va), extra_feats=Xener[va], mode="zero_shot")
            ag_a = _subject_aggregate(subject_ids, y_pd, oof_a, {"pkey": pkeys})

            # 3) Full-Harmonic LightGBM (5-fold CV)
            oof_l = np.zeros(len(y_pd), dtype=np.float64)
            for fold, (tr, va) in enumerate(splits):
                sc = StandardScaler().fit(Xharm[tr])
                oof_l[va] = train_tabular_baseline(sc.transform(Xharm[tr]), y_pd[tr], sc.transform(Xharm[va]), kind="lgbm", seed=42 + fold)
            ag_l = _subject_aggregate(subject_ids, y_pd, oof_l, {"pkey": pkeys})

            # 4) Cross-Brand Zero-Shot (XSens -> Technoconcept, strictly subject-disjoint)
            xs_m = sensors_r == "XSens"
            xs_sids = set(subject_ids[xs_m].tolist())
            tc_m = (sensors_r == "Technoconcept") & (~np.isin(subject_ids, list(xs_sids)))
            m_br = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42)
            m_br.fit(_chs(np.where(xs_m)[0]), y_pd[xs_m], extra_feats=Xener[xs_m], is_mimic_mask=is_mimic[xs_m], subject_ids=subject_ids[xs_m], hc_mask=(pkeys[xs_m] == "HS"))
            p_tc = m_br.predict_proba(_chs(np.where(tc_m)[0]), extra_feats=Xener[tc_m], mode="zero_shot")
            ag_tc = _subject_aggregate(subject_ids[tc_m], y_pd[tc_m], p_tc)

            out_so3["regimes"][regime] = {
                "bures_auroc": float(roc_auc_score(ag_b["y_true"], ag_b["probs"])),
                "bures_mimic_auroc": float(roc_auc_score(ag_b["y_true"][mim_m], ag_b["probs"][mim_m])),
                "aim_auroc": float(roc_auc_score(ag_a["y_true"], ag_a["probs"])),
                "aim_mimic_auroc": float(roc_auc_score(ag_a["y_true"][mim_m], ag_a["probs"][mim_m])),
                "lgbm_auroc": float(roc_auc_score(ag_l["y_true"], ag_l["probs"])),
                "lgbm_mimic_auroc": float(roc_auc_score(ag_l["y_true"][mim_m], ag_l["probs"][mim_m])),
                "brand_xsens_to_techno_aim_auroc": float(roc_auc_score(ag_tc["y_true"], ag_tc["probs"])),
            }
            logger.log("V64_PASS", f"SO3_{regime.upper()}", json.dumps(out_so3["regimes"][regime]))
        return out_so3

    so3_ablation = ckpt.run_or_resume("nb07_v64_so3_ablation", _run_so3_ablation)

    # ------------------------------------------------------------------
    # EXPERIMENT 3: Strictly Fold-Disjoint Per-Seed Track C (PADS) Conformal
    # ------------------------------------------------------------------
    def _run_pads_strict_conformal() -> Dict[str, Any]:
        assert pads_cache is not None
        precs = pads_cache["records"]
        R_pa = np.stack([r["spd_fp64"] for r in precs], axis=0)
        R_pl = np.stack([r["spd_left_fp64"] for r in precs], axis=0)
        R_pr = np.stack([r["spd_right_fp64"] for r in precs], axis=0)
        X_pa = np.stack([r["feat_vec"] for r in precs], axis=0).astype(np.float64)
        y_pa = np.array([r["y_pd"] for r in precs], dtype=int)
        grp_pa = np.array([r["group"] for r in precs])

        per_alpha: Dict[float, List[Dict[str, float]]] = {a: [] for a in (0.05, 0.10, 0.15, 0.20, 0.25)}
        for seed in range(42, 47):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            o_uni = np.zeros(len(y_pa), dtype=np.float64)
            fids = np.zeros(len(y_pa), dtype=int)
            for fold, (tr, va) in enumerate(skf.split(X_pa, grp_pa)):
                fids[va] = fold
                mb = MBAIMNet(mimic_margin_weight=1.5, C_svm=2.0, C_lr=0.3, random_state=seed + fold)
                mb.fit([R_pa[tr], R_pl[tr], R_pr[tr]], y_pa[tr], extra_feats=X_pa[tr], is_mimic_mask=(grp_pa[tr] == "DD"))
                p_a = mb.predict_proba([R_pa[va], R_pl[va], R_pr[va]], extra_feats=X_pa[va], mode="zero_shot")
                p_l = 0.65 * train_tabular_baseline(X_pa[tr], y_pa[tr], X_pa[va], kind="lgbm", seed=seed + fold) + 0.35 * train_tabular_baseline(X_pa[tr], y_pa[tr], X_pa[va], kind="logreg", seed=seed + fold)
                o_uni[va] = _logit_to_prob(0.55 * _prob_to_logit(p_a) + 0.45 * _prob_to_logit(p_l))
            # Strictly fold-disjoint conformal sets computed INSIDE this seed's exact fold partition!
            for a in (0.05, 0.10, 0.15, 0.20, 0.25):
                cg = cv_plus_conformal_sets(o_uni, y_pa, o_uni, alpha=a, mondrian=True, exclude_self=True, cal_fold_ids=fids, method="CV+_PADS_strict")
                m = evaluate_dual_metrics(y_pa, o_uni, threshold=0.5, conformal_result=cg)
                per_alpha[a].append({
                    "coverage": m["conformal_coverage"],
                    "sel_acc": m["selective_conformal_accuracy"],
                    "sel_bal_acc": m["selective_balanced_accuracy"],
                })
        summary = []
        for a, rows in per_alpha.items():
            summary.append({
                "alpha": a,
                "conformal_coverage": float(np.mean([r["coverage"] for r in rows])),
                "conformal_coverage_sd": float(np.std([r["coverage"] for r in rows])),
                "selective_conformal_accuracy": float(np.mean([r["sel_acc"] for r in rows])),
                "selective_conformal_accuracy_sd": float(np.std([r["sel_acc"] for r in rows])),
                "selective_balanced_accuracy": float(np.mean([r["sel_bal_acc"] for r in rows])),
                "selective_balanced_accuracy_sd": float(np.std([r["sel_bal_acc"] for r in rows])),
            })
        return {"strict_per_seed_risk_coverage": summary}

    pads_strict_rc = ckpt.run_or_resume("nb07_v64_pads_strict_conformal", _run_pads_strict_conformal)
    logger.log("V64_PASS", "PADS_STRICT_CONFORMAL", json.dumps(pads_strict_rc))

    # ------------------------------------------------------------------
    # EXPERIMENT 4: Zero-Patient-Label 10-Healthy-Anchor Logit Offset Calibration (HRA-Cal) on Mobilise-D
    # ------------------------------------------------------------------
    def _run_mobilised_hra_cal() -> Dict[str, Any]:
        from papers.paper1_gait.baselines import PatchTST1D, predict_deep_1d_baseline
        from papers.paper1_gait.mobilise_d_loader import MOBILISED_COHORTS
        from sklearn.linear_model import LogisticRegression

        # Fit frozen source full models identically to NB05
        R_cg = np.stack([r["spd_fp64"] for r in recs], axis=0)
        R_cg_b = np.stack([r["spd_bands_fp64"] for r in recs], axis=0)
        R_cg_l = np.stack([r["spd_lag_fp64"] for r in recs], axis=0)
        E_cg = np.stack([r["energy_vec"] for r in recs], axis=0).astype(np.float64)
        H_cg = np.stack([r["harmonic_vec"] for r in recs], axis=0).astype(np.float32)

        def _ch(R, Rb, Rl):
            return [R, Rb[:, 0], Rb[:, 1], Rb[:, 2], Rb[:, 3], Rl]

        bures_full = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, n_speed_quantiles=3, use_so2_procrustes=True, C=0.5, random_state=42)
        bures_full.fit(R_cg, y_pd, is_mimic_mask=is_mimic, subject_ids=subject_ids, speeds=speeds, hc_mask=(pkeys == "HS"))
        aim_full = MBAIMNet(mimic_margin_weight=2.0, trim_fraction=0.10, C_svm=2.0, C_lr=0.5, random_state=42)
        aim_full.fit(_ch(R_cg, R_cg_b, R_cg_l), y_pd, extra_feats=E_cg, is_mimic_mask=is_mimic, subject_ids=subject_ids, hc_mask=(pkeys == "HS"))

        import lightgbm as lgb
        sc_h = StandardScaler().fit(H_cg)
        lgb_full = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.04, num_leaves=15, subsample_for_bin=2000,
            min_child_samples=15, subsample=0.8, colsample_bytree=0.8, class_weight="balanced",
            random_state=42, verbosity=-1,
        ).fit(sc_h.transform(H_cg), y_pd)

        hnet_states = [ckpt.load_torch(f"model_v61_so3_sw_hnet_s{s}") or ckpt.load_torch(f"model_v6_so3_sw_hnet_s{s}") for s in range(42, 52)]
        hnet_states = [st for st in hnet_states if st is not None]
        pt_states = [ckpt.load_torch(f"model_v6_patchtst1d_s{s}") for s in range(42, 52)]
        pt_states = [st for st in pt_states if st is not None]

        # Exact v6.1 meta-stacker coefficients (identical to NB05!)
        geo_stack = ckpt.load_json("nb04_v61_geoharmonic_stack") or ckpt.load_json("nb04_v6_geoharmonic_stack")
        meta_coef = np.array(geo_stack["meta_coef"], dtype=np.float64)
        meta_int = float(geo_stack["meta_intercept"])
        tau_a = float(np.mean(geo_j["fold_taus"]))

        # Source HS median logit (from OOF GeoHarmonic-v6 — strictly source-only!)
        src_hs_logits = _prob_to_logit(geo_agg["probs"][geo_agg["pkey"] == "HS"])
        src_hs_med = float(np.median(src_hs_logits))

        hra_cal_out: Dict[str, Any] = {"tau_frozen": tau_a, "src_hs_median_logit": src_hs_med, "suites": {}}
        for sname in ("lab", "fl_gt10s", "fl_lt10s"):
            mrecs = []
            for coh in MOBILISED_COHORTS:
                mc = ckpt.load_torch(f"nb02_v6_mobilise_d_{coh}")
                if mc and mc.get(sname):
                    mrecs.extend(mc[sname])
            if not mrecs:
                continue
            Rm = np.stack([r["spd_fp64"] for r in mrecs], axis=0)
            Rmb = np.stack([r["spd_bands_fp64"] for r in mrecs], axis=0)
            Rml = np.stack([r["spd_lag_fp64"] for r in mrecs], axis=0)
            Em = np.stack([r["energy_vec"] for r in mrecs], axis=0).astype(np.float64)
            Hm = np.stack([r["harmonic_vec"] for r in mrecs], axis=0).astype(np.float32)
            W6m = np.stack([r["window_6x1000"] for r in mrecs], axis=0).astype(np.float32)
            W9m = np.stack([r["window_9x1000"] for r in mrecs], axis=0).astype(np.float32)
            msids = np.array([r["subject_id"] for r in mrecs])
            my = np.array([int(r["y_pd"]) for r in mrecs], dtype=int)
            mgrp = np.array([r["group"] for r in mrecs])

            # Exact same deterministic first 10 HA subjects as NB05!
            ha_sids = sorted(set(msids[mgrp == "HA"].tolist()))
            n_anc = min(10, max(3, len(ha_sids) // 2))
            anc_sids = set(ha_sids[:n_anc])
            anc_mask = np.isin(msids, list(anc_sids))
            eval_mask = ~anc_mask
            assert int(np.sum(anc_mask)) >= 3, f"No HA anchors found in {sname}"

            p_hnet = np.mean([predict_slip_harmonic_net(st, Hm, X_win_eval=W9m)[0] for st in hnet_states], axis=0)
            p_aim = aim_full.predict_proba(_ch(Rm, Rmb, Rml), extra_feats=Em, mode="hra", subject_ids=msids, anchor_channels=_ch(Rm[anc_mask], Rmb[anc_mask], Rml[anc_mask]), anchor_subject_ids=msids[anc_mask])
            p_bur = bures_full.predict_proba(Rm, mode="hra", subject_ids=msids, anchor_matrices=Rm[anc_mask], anchor_subject_ids=msids[anc_mask])
            p_lgb = lgb_full.predict_proba(sc_h.transform(Hm))[:, 1].astype(np.float64)
            p_pt = np.mean([predict_deep_1d_baseline(PatchTST1D(in_ch=6), st, W6m) for st in pt_states], axis=0)

            Zm = np.column_stack([_prob_to_logit(p_hnet), _prob_to_logit(p_aim), _prob_to_logit(p_bur), _prob_to_logit(p_lgb), _prob_to_logit(p_pt)])
            p_geo_hra = _logit_to_prob(Zm[:, :len(meta_coef)] @ meta_coef + meta_int)

            ag_anc = _subject_aggregate(msids[anc_mask], my[anc_mask], p_geo_hra[anc_mask])
            ag_ev = _subject_aggregate(msids[eval_mask], my[eval_mask], p_geo_hra[eval_mask], {"grp": mgrp[eval_mask]})
            anc_med_logit = float(np.median(_prob_to_logit(ag_anc["probs"])))
            delta_shift = anc_med_logit - src_hs_med

            # Zero-patient-label healthy-anchor logit offset recalibration!
            p_cal = _logit_to_prob(_prob_to_logit(ag_ev["probs"]) - delta_shift)
            m_raw = evaluate_dual_metrics(ag_ev["y_true"], ag_ev["probs"], threshold=tau_a)
            m_cal = evaluate_dual_metrics(ag_ev["y_true"], p_cal, threshold=tau_a)

            hra_cal_out["suites"][sname] = {
                "n_anchors": int(len(ag_anc["y_true"])),
                "n_eval": int(len(ag_ev["y_true"])),
                "anc_median_logit": anc_med_logit,
                "logit_offset_applied": delta_shift,
                "raw_hra": {k: m_raw[k] for k in ("auroc", "overall_accuracy", "balanced_accuracy", "sensitivity", "specificity", "ece", "brier")},
                "cal_hra": {k: m_cal[k] for k in ("auroc", "overall_accuracy", "balanced_accuracy", "sensitivity", "specificity", "ece", "brier")},
            }
            logger.log("V64_PASS", f"HRA_CAL_{sname.upper()}", f"shift={delta_shift:+.3f} | Sens {100*m_raw['sensitivity']:.1f}%->{100*m_cal['sensitivity']:.1f}% | BalAcc {m_raw['balanced_accuracy']:.3f}->{m_cal['balanced_accuracy']:.3f}")
        return hra_cal_out

    hra_cal = ckpt.run_or_resume("nb07_v64_mobilised_hra_cal", _run_mobilised_hra_cal)

    payload = {
        "unconfounded_ablations": unconfounded_ablations,
        "so3_layer1_ablation": so3_ablation,
        "pads_strict_per_seed_conformal": pads_strict_rc,
        "mobilised_hra_cal": hra_cal,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = paths["results"] / "v64_final_ablation_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sync_to_drive(out_p, paths["drive_results"] / out_p.name)
    logger.log("V64_PASS", "COMPLETED", f"v6.4 verification pass finished in {time.time() - t0:.1f}s")
    return payload
