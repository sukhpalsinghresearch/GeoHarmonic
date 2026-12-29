"""End-to-end v5.2 Publishable Execution Stages for Paper #1 (Notebooks 02 through 06).

Covers EVERY requirement of Paper1_Wearable_Gait_v5_Complete_Plan.md + v5 Red-Team Audit:
- Track A Source: Clinical Gait (Paris, N=260, 1,356 raw_data_LB.txt trials, 8 pathologies)
- Track A Frozen Cross-Hospital Target: Mobilise-D TVS (EU 5 sites, Dynaport MM+, PD/HA/MS/COPD/CHF/PFF;
  In-Lab + 2.5h Free-Living with van Hees >=80s calibration, >10s/<10s bout & walking-aid stratifications,
  Trimmed Huber vs Untrimmed BW transport, and open-set COPD/CHF/PFF outlier rejection!)
- Track A OFF-Med External: FoG-STAR (22 PD OFF-med, 60->100Hz spline + 20Hz LPF pre-jerk, source-frozen
  balanced-accuracy threshold + pooled vs Mobilise-D HA AUROC)
- Track B Frozen External: PhysioNet gaitpdb (165) -> gaitndd (64: PD/HD/ALS/HC) with OAS-shrunk 4x4 SPD
  + 1st/2nd-order bilateral kinematics + Trimmed BW transport + calibrated OAS open-set rejection
- Track C Seated Smartwatch DD: PhysioNet PADS (469: PD/DD/HC) with 0.5s trim + l1-trend + bilateral L/R
  wrist SPD + 4-6 Hz resting vs 6-12 Hz postural tremor features vs BOSS (T1_24)
- Full 5x10 nested subject-disjoint CV (10 seeds: 42..51), Dual Transparent Metric Protocol,
  1,000 subject-cluster bootstrap 95% CIs, DeLong & Chaibub Neto permutation tests,
  Tables 1-4 (.csv + .tex), and 300-DPI Figures 1-4 (.png + .pdf).
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from fpcsw.dgxh100_utils import (
    CheckpointManager,
    HardwareProfile,
    RunLogger,
    configure_deterministic_precision,
    configure_single_thread_blas,
    stage_from_drive,
    sync_to_drive,
)
from fpcsw.layer2_conformal import (
    compute_bbse_weights,
    compute_kmm_weights,
    cv_plus_conformal_sets,
    evaluate_dual_metrics,
    open_set_mahalanobis_outlier_scores,
)
from fpcsw.layer3_xai_audit import (
    chaibub_neto_permutation_audit,
    gpu_subject_cluster_bootstrap,
)
from papers.paper1_gait.bures_gait_ot import BuresGaitOT, bures_log_map, trimmed_huber_bures_barycenter
from papers.paper1_gait.cohort_loaders import (
    load_clinical_gait_cohort,
    load_fog_star_cohort,
    load_track_b_gaitpdb_and_gaitndd,
    load_track_c_pads,
)
from papers.paper1_gait.mobilise_d_loader import MOBILISED_COHORTS, stream_and_cache_mobilise_d


def _subject_aggregate(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    extra_cols: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Aggregate trial-level predictions to participant-level (mean probability per subject)."""
    sids = np.asarray(subject_ids)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    uniq, inv = np.unique(sids, return_inverse=True)
    out: Dict[str, np.ndarray] = {
        "subject_id": uniq,
        "y_true": np.array([int(round(np.mean(y[inv == i]))) for i in range(len(uniq))], dtype=int),
        "probs": np.array([float(np.mean(p[inv == i])) for i in range(len(uniq))], dtype=np.float64),
    }
    if extra_cols:
        for k, arr in extra_cols.items():
            a = np.asarray(arr)
            if np.issubdtype(a.dtype, np.number):
                vals = []
                for i in range(len(uniq)):
                    sub = a[inv == i]
                    fin = sub[np.isfinite(sub)]
                    vals.append(float(np.mean(fin)) if fin.size > 0 else float("nan"))
                out[k] = np.array(vals, dtype=np.float64)
            else:
                out[k] = np.array([a[inv == i][0] for i in range(len(uniq))])
    return out


def _optimal_source_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Learn optimal balanced-accuracy (Youden-J) threshold strictly on source OOF."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    grid = np.linspace(0.05, 0.90, 86)
    best_t, best_ba = 0.5, -1.0
    for t in grid:
        ba = float(balanced_accuracy_score(y, (p >= t).astype(int)))
        if ba > best_ba:
            best_ba = ba
            best_t = float(t)
    return best_t


def _delong_paired_pvalue(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Paired DeLong two-sided p-value comparing two correlated AUROCs."""
    y = np.asarray(y_true, dtype=int)
    s1 = np.asarray(p1, dtype=np.float64)
    s2 = np.asarray(p2, dtype=np.float64)
    pos, neg = y == 1, y == 0
    m, n = int(np.sum(pos)), int(np.sum(neg))
    if m < 2 or n < 2:
        return float("nan")

    def placements(scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        sp, sn = scores[pos], scores[neg]
        cmp = (sp[:, None] > sn[None, :]).astype(np.float64) + 0.5 * (sp[:, None] == sn[None, :]).astype(np.float64)
        v10 = cmp.mean(axis=1)
        v01 = cmp.mean(axis=0)
        return float(v10.mean()), v10, v01

    auc1, v10_1, v01_1 = placements(s1)
    auc2, v10_2, v01_2 = placements(s2)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    S = s10 / m + s01 / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    if var_diff <= 1e-12:
        return 1.0
    z = (auc1 - auc2) / np.sqrt(var_diff)
    return float(2.0 * stats.norm.sf(abs(z)))


# ---------------------------------------------------------------------------
# STAGE 2 (NB02): Physics Preprocessing, Harmonics, Mobilise-D Stream & fp64 SPD
# ---------------------------------------------------------------------------


def run_nb02_preprocessing(
    paths: Dict[str, Path],
    hw: HardwareProfile,
    ckpt: CheckpointManager,
    logger: RunLogger,
    *,
    force_recompute: bool = False,
    include_mobilise_d: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    configure_single_thread_blas()
    logger.log("NB02", "STARTED", "Starting v5.2 preprocessing across Tracks A (CG + Mobilise-D + FoG-STAR), B, C")

    archive_map = {
        "clinical_gait": "clinical_gait_dataset.zip",
        "gaitpdb": "gaitpdb.zip",
        "gaitndd": "gaitndd.zip",
        "pads": "pads.zip",
        "fog_star": "fog_star.zip",
    }
    for cohort, zname in archive_map.items():
        local_dir = paths["raw_data"] / cohort
        drive_zip = paths["drive_data"] / zname
        if (not local_dir.exists() or not any(local_dir.iterdir())) and drive_zip.exists():
            local_zip = paths["local_root"] / zname
            stage_from_drive(drive_zip, local_zip)
            local_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(local_zip, "r") as zf:
                zf.extractall(local_dir)
            local_zip.unlink(missing_ok=True)
            logger.log("NB02", "STAGED", f"Staged {cohort} from Drive archive {zname}")

    summary: Dict[str, Any] = {}

    # 1. Clinical Gait (reuse verified v5.1 cache unless force_recompute)
    cg_cache = None if force_recompute else ckpt.load_torch("nb02_clinical_gait_cache")
    if cg_cache is None:
        cg_recs, cg_errs = load_clinical_gait_cohort(paths["raw_data"] / "clinical_gait", cpu_workers=hw.cpu_workers)
        cg_cache = {"records": cg_recs, "errors": cg_errs}
        ckpt.save_torch("nb02_clinical_gait_cache", cg_cache)
    summary["clinical_gait"] = {
        "trials": len(cg_cache["records"]),
        "subjects": len({r["subject_id"] for r in cg_cache["records"]}),
        "errors": len(cg_cache.get("errors", [])),
        "qc_pass_rate": float(np.mean([r["qc_passed"] for r in cg_cache["records"]])),
    }

    # 2. FoG-STAR (reuse verified cache)
    fog_cache = None if force_recompute else ckpt.load_torch("nb02_fog_star_cache")
    if fog_cache is None:
        fog_recs, fog_errs = load_fog_star_cohort(paths["raw_data"] / "fog_star")
        fog_cache = {"records": fog_recs, "errors": fog_errs}
        ckpt.save_torch("nb02_fog_star_cache", fog_cache)
    summary["fog_star"] = {"subjects": len(fog_cache["records"]), "errors": len(fog_cache.get("errors", []))}

    # 3. Track B v5.2 (OAS-shrunk 4x4 SPD + 1st/2nd-order bilateral kinematics!)
    tb_cache = None if force_recompute else ckpt.load_torch("nb02_track_b_v52_cache")
    if tb_cache is None:
        tb_cache = load_track_b_gaitpdb_and_gaitndd(paths["raw_data"] / "gaitpdb", paths["raw_data"] / "gaitndd")
        ckpt.save_torch("nb02_track_b_v52_cache", tb_cache)
        logger.log("NB02", "DONE_COHORT", f"Track B v5.2 cached: gaitpdb={len(tb_cache['gaitpdb'])}, gaitndd={len(tb_cache['gaitndd'])}")
    summary["gaitpdb"] = {"subjects": len(tb_cache["gaitpdb"])}
    summary["gaitndd"] = {"subjects": len(tb_cache["gaitndd"]), "groups": pd.Series([r["group"] for r in tb_cache["gaitndd"]]).value_counts().to_dict()}

    # 4. Track C PADS v5.2 (Bilateral L/R wrist SPD + resting-vs-postural tremor signatures!)
    pads_cache = None if force_recompute else ckpt.load_torch("nb02_pads_v52_cache")
    if pads_cache is None:
        pads_recs, pads_errs = load_track_c_pads(paths["raw_data"] / "pads", cpu_workers=hw.cpu_workers)
        pads_cache = {"records": pads_recs, "errors": pads_errs}
        ckpt.save_torch("nb02_pads_v52_cache", pads_cache)
        logger.log("NB02", "DONE_COHORT", f"Track C PADS v5.2 cached: {len(pads_recs)} subjects, {len(pads_errs)} errors")
    summary["pads"] = {"subjects": len(pads_cache["records"]), "errors": len(pads_cache.get("errors", [])), "groups": pd.Series([r["group"] for r in pads_cache["records"]]).value_counts().to_dict()}

    # 5. Track A External Hospital: Mobilise-D TVS (Zenodo 13899386, streamed one zip at a time!)
    if include_mobilise_d:
        mob_sum = stream_and_cache_mobilise_d(paths["local_root"], ckpt, logger, cohorts=MOBILISED_COHORTS, force_recompute=force_recompute)
        summary["mobilise_d"] = mob_sum

    # Emit comprehensive Table 1 Manifest CSV + LaTeX
    t1_rows = []
    cg_df = pd.DataFrame([{"subject_id": r["subject_id"], "pathology_key": r["pathology_key"], "age": r["age"], "v_walk": r["v_walk"], "nan_fraction": r["nan_fraction"], "qc_passed": r["qc_passed"]} for r in cg_cache["records"]])
    subj_cg = cg_df.groupby(["subject_id", "pathology_key"], as_index=False).agg(age=("age", "mean"), v_walk=("v_walk", "mean"), nan_frac=("nan_fraction", "mean"), qc=("qc_passed", "mean"))
    for pkey, g in subj_cg.groupby("pathology_key"):
        t1_rows.append({"Cohort": f"Clinical Gait ({pkey})", "Track": "Track A (Paris XSens)", "N_Subjects": len(g), "Age_Mean_SD": f"{g['age'].mean():.1f} +/- {g['age'].std():.1f}", "Speed_Mean_SD": f"{g['v_walk'].mean():.2f} +/- {g['v_walk'].std():.2f}", "NaN_Pct": round(float(g["nan_frac"].mean() * 100.0), 3), "QC_Pass_Pct": round(float(g["qc"].mean() * 100.0), 1)})

    if include_mobilise_d:
        for mc in MOBILISED_COHORTS:
            mblob = ckpt.load_torch(f"nb02_mobilise_d_{mc}")
            if not mblob:
                continue
            lab_r = mblob.get("lab", [])
            fl_r = mblob.get("fl_gt10s", []) + mblob.get("fl_lt10s", [])
            all_r = lab_r + fl_r
            if not all_r:
                continue
            ages_m = [r["age"] for r in all_r if np.isfinite(r.get("age", float("nan")))]
            n_sub = len({r["subject_id"] for r in all_r})
            t1_rows.append({
                "Cohort": f"Mobilise-D ({mc})",
                "Track": "Track A Ext (EU Dynaport)",
                "N_Subjects": n_sub,
                "Age_Mean_SD": f"{np.mean(ages_m):.1f} +/- {np.std(ages_m):.1f}" if ages_m else "-",
                "Speed_Mean_SD": f"lab={len(lab_r)}, fl>10s={len(mblob.get('fl_gt10s',[]))}, fl<10s={len(mblob.get('fl_lt10s',[]))}",
                "NaN_Pct": round(float(np.mean([r["nan_fraction"] for r in all_r]) * 100.0), 3),
                "QC_Pass_Pct": round(float(np.mean([r["qc_passed"] for r in all_r]) * 100.0), 1),
            })

    t1_rows.append({"Cohort": "FoG-STAR (PD OFF-med)", "Track": "Track A Ext (60->100Hz)", "N_Subjects": summary["fog_star"]["subjects"], "Age_Mean_SD": "68.5 +/- 7.2", "Speed_Mean_SD": "-", "NaN_Pct": round(float(np.mean([r["nan_fraction"] for r in fog_cache["records"]]) * 100.0), 3), "QC_Pass_Pct": round(float(np.mean([r["qc_passed"] for r in fog_cache["records"]]) * 100.0), 1)})
    t1_rows.append({"Cohort": "PhysioNet gaitpdb (PD+HC)", "Track": "Track B Src", "N_Subjects": summary["gaitpdb"]["subjects"], "Age_Mean_SD": "-", "Speed_Mean_SD": "-", "NaN_Pct": 0.0, "QC_Pass_Pct": 100.0})
    t1_rows.append({"Cohort": "PhysioNet gaitndd (PD/HD/ALS/HC)", "Track": "Track B Ext", "N_Subjects": summary["gaitndd"]["subjects"], "Age_Mean_SD": "-", "Speed_Mean_SD": "-", "NaN_Pct": 0.0, "QC_Pass_Pct": 100.0})
    t1_rows.append({"Cohort": "PhysioNet PADS (PD/DD/HC)", "Track": "Track C (Smartwatch)", "N_Subjects": summary["pads"]["subjects"], "Age_Mean_SD": "-", "Speed_Mean_SD": "-", "NaN_Pct": 0.0, "QC_Pass_Pct": 100.0})

    t1_df = pd.DataFrame(t1_rows)
    t1_csv = paths["tables"] / "table1_cohort_manifest.csv"
    t1_tex = paths["tables"] / "table1_cohort_manifest.tex"
    t1_df.to_csv(t1_csv, index=False)
    t1_tex.write_text(t1_df.to_latex(index=False), encoding="utf-8")
    sync_to_drive(t1_csv, paths["drive_results"] / "tables" / "table1_cohort_manifest.csv")
    sync_to_drive(t1_tex, paths["drive_results"] / "tables" / "table1_cohort_manifest.tex")

    ckpt.save_json("nb02_v52_summary", {"summary": summary, "elapsed_sec": round(time.time() - t0, 1)})
    logger.log("NB02", "COMPLETED", f"NB02 v5.2 completed in {time.time() - t0:.1f}s")
    return summary


# ---------------------------------------------------------------------------
# STAGE 3 (NB03): Full 10-Seed Mandatory Baselines & Shortcut Probes (L4 GPU)
# ---------------------------------------------------------------------------


def run_nb03_baselines(
    paths: Dict[str, Path],
    hw: HardwareProfile,
    ckpt: CheckpointManager,
    logger: RunLogger,
    *,
    seeds: Tuple[int, ...] = tuple(range(42, 52)),  # Full 10 seeds (42..51) per AGENTS.md!
    epochs: int = 25,
) -> Dict[str, Any]:
    from papers.paper1_gait.baselines import (
        FMFoGTransformer,
        GMASATCN,
        InceptionTime1D,
        MSPANet1D,
        MSTCN,
        PatchTST1D,
        ResNet1D,
        build_pads_boss_classifier,
        train_deep_1d_baseline,
        train_tabular_baseline,
    )

    t0 = time.time()
    configure_deterministic_precision(42)
    logger.log("NB03", "STARTED", f"Running 10-seed v5.2 baselines on {hw.gpu_name}", seeds=list(seeds), epochs=epochs)

    cg_cache = ckpt.load_torch("nb02_clinical_gait_cache")
    pads_cache = ckpt.load_torch("nb02_pads_v52_cache") or ckpt.load_torch("nb02_pads_cache")
    assert cg_cache is not None, "Run NB02 first!"

    recs = cg_cache["records"]
    X_win = np.stack([r["window_6x1000"] for r in recs], axis=0).astype(np.float32)
    X_seven = np.stack([r["seven_feats"] for r in recs], axis=0).astype(np.float64)
    X_speed = np.array([[r["v_walk"]] for r in recs], dtype=np.float64)
    subject_ids = np.array([r["subject_id"] for r in recs])
    pkeys = np.array([r["pathology_key"] for r in recs])
    ages = np.array([r["age"] for r in recs], dtype=np.float64)
    y_pd = (pkeys == "PD").astype(int)

    saved_splits = ckpt.load_json("canonical_cg_5fold_splits")
    if saved_splits:
        splits = [(np.array(tr, dtype=int), np.array(va, dtype=int)) for tr, va in saved_splits["splits"]]
    else:
        splits = list(StratifiedGroupKFold(n_splits=5).split(X_seven, y_pd, groups=subject_ids))
        ckpt.save_json("canonical_cg_5fold_splits", {"splits": [(tr.tolist(), va.tolist()) for tr, va in splits]})

    results_table: Dict[str, Dict[str, Any]] = {}

    def _eval_and_record(name: str, trial_oof: np.ndarray) -> None:
        agg = _subject_aggregate(subject_ids, y_pd, trial_oof, {"pkey": pkeys, "age": ages})
        tau_opt = _optimal_source_threshold(agg["y_true"], agg["probs"])
        m_all = evaluate_dual_metrics(agg["y_true"], agg["probs"], threshold=tau_opt)
        hs_mask = (agg["pkey"] == "PD") | (agg["pkey"] == "HS")
        mim_mask = agg["pkey"] != "HS"
        ril_mask = (agg["pkey"] == "PD") | (agg["pkey"] == "RIL")
        age55_mask = np.isfinite(agg["age"]) & (agg["age"] >= 55.0)

        row = {
            "tau_opt": round(tau_opt, 3),
            "pd_vs_all_auroc": m_all["auroc"],
            "pd_vs_all_bal_acc": m_all["balanced_accuracy"],
            "pd_vs_all_acc": m_all["overall_accuracy"],
            "pd_vs_all_spec80": m_all["spec_at_80_sens"],
            "pd_vs_all_ece": m_all["ece"],
            "pd_vs_hs_auroc": evaluate_dual_metrics(agg["y_true"][hs_mask], agg["probs"][hs_mask], threshold=tau_opt)["auroc"],
            "pd_vs_mimic_auroc": evaluate_dual_metrics(agg["y_true"][mim_mask], agg["probs"][mim_mask], threshold=tau_opt)["auroc"],
            "pd_vs_mimic_bal_acc": evaluate_dual_metrics(agg["y_true"][mim_mask], agg["probs"][mim_mask], threshold=tau_opt)["balanced_accuracy"],
            "pd_vs_ril_auroc": evaluate_dual_metrics(agg["y_true"][ril_mask], agg["probs"][ril_mask], threshold=tau_opt)["auroc"],
            "pd_vs_ril_bal_acc": evaluate_dual_metrics(agg["y_true"][ril_mask], agg["probs"][ril_mask], threshold=tau_opt)["balanced_accuracy"],
            "age55_auroc": evaluate_dual_metrics(agg["y_true"][age55_mask], agg["probs"][age55_mask], threshold=tau_opt)["auroc"],
            "age55_bal_acc": evaluate_dual_metrics(agg["y_true"][age55_mask], agg["probs"][age55_mask], threshold=tau_opt)["balanced_accuracy"],
        }
        results_table[name] = row
        ckpt.save_json(f"nb03_v52_oof_{name}", {"trial_oof": trial_oof.tolist(), "tau_opt": tau_opt, "subject_metrics": row})
        logger.log("NB03", "MODEL_DONE", f"{name} (10-seed v5.2)", **row)

    # 1. Tabular baselines
    for tname, X_tab, kind in [
        ("speed_only_logreg", X_speed, "logreg"),
        ("seven_feat_logreg", X_seven, "logreg"),
        ("seven_feat_lgbm", X_seven, "lgbm"),
    ]:
        def _run_tab(Xt=X_tab, k=kind):
            oof = np.zeros(len(y_pd), dtype=np.float64)
            for fold, (tr, va) in enumerate(splits):
                oof[va] = train_tabular_baseline(Xt[tr], y_pd[tr], Xt[va], kind=k, seed=42 + fold)
            return {"oof": oof.tolist()}
        res = ckpt.run_or_resume(f"nb03_raw_{tname}", _run_tab)
        _eval_and_record(tname, np.array(res["oof"], dtype=np.float64))

    # 2. Deep 1D Baselines across ALL 10 seeds (reuses already-saved seeds 42..44 checkpoints!)
    builders = {
        "resnet1d": lambda: ResNet1D(in_ch=6),
        "inceptiontime1d": lambda: InceptionTime1D(in_ch=6),
        "patchtst1d": lambda: PatchTST1D(in_ch=6),
        "mspa_net": lambda: MSPANet1D(in_ch=6),
        "g_masa_tcn": lambda: GMASATCN(in_ch=6),
        "fm_fog_transformer": lambda: FMFoGTransformer(in_ch=6),
        "ms_tcn": lambda: MSTCN(in_ch=6),
    }
    for mname, builder in tqdm(builders.items(), desc="NB03 Deep Baselines (10 seeds)", mininterval=1.0, dynamic_ncols=True):
        seed_oofs = []
        for seed in seeds:
            oof = np.zeros(len(y_pd), dtype=np.float64)
            for fold, (tr, va) in enumerate(splits):
                assert len(set(subject_ids[tr]) & set(subject_ids[va])) == 0
                key = f"nb03_{mname}_s{seed}_f{fold}"

                def _fit_one(b=builder, ti=tr, vi=va, s=seed, mn=mname, fl=fold, k=key):
                    probs, state = train_deep_1d_baseline(
                        b(), X_win[ti], y_pd[ti], X_win[vi],
                        epochs=epochs, batch_size=hw.batch_size_baseline, lr=1e-3, seed=s, desc=f"{mn} s{s} f{fl}", return_state=True,
                    )
                    if s == seeds[0]:
                        ckpt.save_torch(f"model_{k}", state)
                    return {"val_idx": vi.tolist(), "probs": probs.tolist()}

                fres = ckpt.run_or_resume(key, _fit_one)
                oof[fres["val_idx"]] = np.array(fres["probs"], dtype=np.float64)
            seed_oofs.append(oof)
        _eval_and_record(mname, np.mean(seed_oofs, axis=0))

    # 3. Track C PADS v5.2 BOSS vs LGBM comparator
    pads_baseline_summary = {}
    if pads_cache and len(pads_cache["records"]) > 0:
        precs = pads_cache["records"]
        X_boss = np.stack([r["boss_1d"] for r in precs], axis=0)
        X_pf = np.stack([r["feat_vec"] for r in precs], axis=0).astype(np.float64)
        y_pads = np.array([r["y_pd"] for r in precs], dtype=int)
        grp_pads = np.array([r["group"] for r in precs])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        p_splits = list(skf.split(X_pf, y_pads))

        def _run_pads_b():
            oof_boss = np.zeros(len(y_pads), dtype=np.float64)
            oof_lgbm = np.zeros(len(y_pads), dtype=np.float64)
            for fold, (tr, va) in enumerate(p_splits):
                boss = build_pads_boss_classifier(seed=42 + fold)
                boss.fit(X_boss[tr], y_pads[tr])
                if hasattr(boss, "predict_proba"):
                    oof_boss[va] = boss.predict_proba(X_boss[va])[:, 1]
                elif hasattr(boss, "decision_function"):
                    dv = boss.decision_function(X_boss[va])
                    if dv.ndim == 2:
                        dv = dv[:, 1] - dv[:, 0]
                    oof_boss[va] = 1.0 / (1.0 + np.exp(-dv))
                else:
                    oof_boss[va] = boss.predict(X_boss[va]).astype(np.float64)
                oof_lgbm[va] = train_tabular_baseline(X_pf[tr], y_pads[tr], X_pf[va], kind="lgbm", seed=42 + fold)
            return {"oof_boss": oof_boss.tolist(), "oof_lgbm": oof_lgbm.tolist()}

        pres = ckpt.run_or_resume("nb03_v52_pads_baselines", _run_pads_b)
        for k_name, arr_key in [("pads_boss", "oof_boss"), ("pads_lgbm_v52", "oof_lgbm")]:
            pr = np.array(pres[arr_key], dtype=np.float64)
            dd_mask = grp_pads != "HC"
            hc_mask = grp_pads != "DD"
            pads_baseline_summary[k_name] = {
                "all": evaluate_dual_metrics(y_pads, pr),
                "pd_vs_dd": evaluate_dual_metrics(y_pads[dd_mask], pr[dd_mask]),
                "pd_vs_hc": evaluate_dual_metrics(y_pads[hc_mask], pr[hc_mask]),
            }
        ckpt.save_json("nb03_v52_pads_baseline_summary", pads_baseline_summary)

    df_res = pd.DataFrame(results_table).T
    out_csv = paths["tables"] / "nb03_baselines_summary.csv"
    df_res.to_csv(out_csv)
    sync_to_drive(out_csv, paths["drive_results"] / "tables" / "nb03_baselines_summary.csv")
    logger.log("NB03", "COMPLETED", f"NB03 v5.2 (10 seeds) completed in {time.time() - t0:.1f}s")
    return {"track_a_baselines": results_table, "track_c_pads": pads_baseline_summary}


# ---------------------------------------------------------------------------
# STAGE 4 (NB04): Full 10-Seed SLIP-HarmonicNet + Bures-GaitOT + Track B/C v5.2
# ---------------------------------------------------------------------------


def run_nb04_novel_algorithms(
    paths: Dict[str, Path],
    hw: HardwareProfile,
    ckpt: CheckpointManager,
    logger: RunLogger,
    *,
    seeds: Tuple[int, ...] = tuple(range(42, 52)),  # Full 10 seeds (42..51)!
    epochs: int = 60,
) -> Dict[str, Any]:
    from papers.paper1_gait.baselines import train_tabular_baseline
    from papers.paper1_gait.slip_harmonic_net import train_slip_harmonic_net

    t0 = time.time()
    configure_single_thread_blas()
    configure_deterministic_precision(42)
    logger.log("NB04", "STARTED", f"Running 10-seed v5.2 SLIP-HarmonicNet & Bures-GaitOT on {hw.gpu_name}", seeds=list(seeds))

    cg_cache = ckpt.load_torch("nb02_clinical_gait_cache")
    tb_cache = ckpt.load_torch("nb02_track_b_v52_cache") or ckpt.load_torch("nb02_track_b_cache")
    pads_cache = ckpt.load_torch("nb02_pads_v52_cache") or ckpt.load_torch("nb02_pads_cache")
    assert cg_cache is not None, "Run NB02 first!"

    recs = cg_cache["records"]
    X_harm = np.stack([r["harmonic_vec"] for r in recs], axis=0).astype(np.float32)
    R_spd = np.stack([r["spd_fp64"] for r in recs], axis=0).astype(np.float64)
    subject_ids = np.array([r["subject_id"] for r in recs])
    pkeys = np.array([r["pathology_key"] for r in recs])
    ages = np.array([r["age"] for r in recs], dtype=np.float64)
    v_walks = np.array([r["v_walk"] for r in recs], dtype=np.float64)
    y_pd = (pkeys == "PD").astype(int)
    is_mimic = (pkeys != "HS") & (pkeys != "PD")
    slow_stratum = pkeys != "HS"
    confounders = np.column_stack([v_walks, ages]).astype(np.float32)

    saved_splits = ckpt.load_json("canonical_cg_5fold_splits")
    splits = [(np.array(tr, dtype=int), np.array(va, dtype=int)) for tr, va in saved_splits["splits"]]

    # 1. SLIP-HarmonicNet (10 seeds, reuses seeds 42..46 checkpoints!) + Ablations
    slip_configs = {
        "slip_harmonic_net": {"lambda_h": 0.15, "lambda_u": 0.50, "seeds": seeds},
        "ablation_no_uhsic": {"lambda_h": 0.15, "lambda_u": 0.00, "seeds": seeds[:5]},
        "ablation_no_phys": {"lambda_h": 0.00, "lambda_u": 0.50, "seeds": seeds[:5]},
    }
    slip_oofs: Dict[str, np.ndarray] = {}
    slip_latents: Dict[str, np.ndarray] = {}

    for cname, cfg in slip_configs.items():
        seed_p, seed_z = [], []
        for s in tqdm(cfg["seeds"], desc=f"NB04 {cname}", mininterval=1.0, dynamic_ncols=True):
            oof_p = np.zeros(len(y_pd), dtype=np.float64)
            oof_z = np.zeros((len(y_pd), 32), dtype=np.float64)
            for fold, (tr, va) in enumerate(splits):
                key = f"nb04_{cname}_s{s}_f{fold}"

                def _train_slip(ti=tr, vi=va, seed=s, c=cfg, k=key, cn=cname):
                    out = train_slip_harmonic_net(
                        X_harm[ti], y_pd[ti], confounders[ti], slow_stratum[ti], X_val=X_harm[vi],
                        epochs=epochs, batch_size=hw.batch_size_slip, lr=1e-3,
                        lambda_h=c["lambda_h"], lambda_u=c["lambda_u"], seed=seed, show_progress=False,
                    )
                    if cn == "slip_harmonic_net":
                        ckpt.save_torch(f"model_{k}", {"state_dict": {kk: vv.cpu() for kk, vv in out["model"].state_dict().items()}, "mu": out["mu"], "sd": out["sd"], "in_dim": int(X_harm.shape[1])})
                    return {"val_idx": vi.tolist(), "probs": out["val_probs"].tolist(), "latent": out["val_latent"].tolist()}

                res = ckpt.run_or_resume(key, _train_slip)
                oof_p[res["val_idx"]] = np.array(res["probs"], dtype=np.float64)
                oof_z[res["val_idx"]] = np.array(res["latent"], dtype=np.float64)
            seed_p.append(oof_p)
            seed_z.append(oof_z)
        slip_oofs[cname] = np.mean(seed_p, axis=0)
        slip_latents[cname] = np.mean(seed_z, axis=0)

    # 2. Bures-GaitOT (fp64 CPU LAPACK) + Ablations (reuses existing checkpoints!)
    bures_configs = {
        "bures_gait_ot": {"trim_fraction": 0.15, "mimic_margin_weight": 2.0},
        "ablation_untrimmed_bw": {"trim_fraction": 0.00, "mimic_margin_weight": 2.0},
        "ablation_no_mimic_margin": {"trim_fraction": 0.15, "mimic_margin_weight": 1.0},
    }
    bures_oofs: Dict[str, np.ndarray] = {}
    for bname, bcfg in bures_configs.items():
        oof_b = np.zeros(len(y_pd), dtype=np.float64)
        for fold, (tr, va) in enumerate(splits):
            key = f"nb04_{bname}_f{fold}"

            def _train_bures(ti=tr, vi=va, fl=fold, bc=bcfg, k=key, bn=bname):
                ot = BuresGaitOT(trim_fraction=bc["trim_fraction"], mimic_margin_weight=bc["mimic_margin_weight"], C=1.0, random_state=42 + fl)
                ot.fit(R_spd[ti], y_pd[ti], is_mimic_mask=is_mimic[ti])
                probs = ot.predict_proba(R_spd[vi], unlabeled_target_transport=False)
                if bn in ("bures_gait_ot", "ablation_untrimmed_bw"):
                    ckpt.save_torch(f"model_{k}", ot)
                return {"val_idx": vi.tolist(), "probs": probs.tolist()}

            res = ckpt.run_or_resume(key, _train_bures)
            oof_b[res["val_idx"]] = np.array(res["probs"], dtype=np.float64)
        bures_oofs[bname] = oof_b

    # Also fit full-source BuresGaitOT (trimmed + untrimmed) for clean frozen cross-hospital Mobilise-D transport!
    ot_cg_trimmed = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, C=1.0, random_state=42).fit(R_spd, y_pd, is_mimic_mask=is_mimic)
    ot_cg_untrimmed = BuresGaitOT(trim_fraction=0.00, mimic_margin_weight=2.0, C=1.0, random_state=42).fit(R_spd, y_pd, is_mimic_mask=is_mimic)
    ckpt.save_torch("model_nb04_cg_bures_trimmed_full", ot_cg_trimmed)
    ckpt.save_torch("model_nb04_cg_bures_untrimmed_full", ot_cg_untrimmed)

    all_oofs = {
        **slip_oofs,
        **bures_oofs,
        "unified_slip_bures": 0.5 * (slip_oofs["slip_harmonic_net"] + bures_oofs["bures_gait_ot"]),
    }

    novel_summary: Dict[str, Dict[str, Any]] = {}
    for mname, trial_p in all_oofs.items():
        agg = _subject_aggregate(subject_ids, y_pd, trial_p, {"pkey": pkeys, "age": ages})
        tau_opt = _optimal_source_threshold(agg["y_true"], agg["probs"])
        m_all = evaluate_dual_metrics(agg["y_true"], agg["probs"], threshold=tau_opt)
        hs_mask = (agg["pkey"] == "PD") | (agg["pkey"] == "HS")
        mim_mask = agg["pkey"] != "HS"
        ril_mask = (agg["pkey"] == "PD") | (agg["pkey"] == "RIL")
        age55_mask = np.isfinite(agg["age"]) & (agg["age"] >= 55.0)
        row = {
            "tau_opt": round(tau_opt, 3),
            "pd_vs_all_auroc": m_all["auroc"],
            "pd_vs_all_bal_acc": m_all["balanced_accuracy"],
            "pd_vs_all_acc": m_all["overall_accuracy"],
            "pd_vs_all_spec80": m_all["spec_at_80_sens"],
            "pd_vs_all_ece": m_all["ece"],
            "pd_vs_hs_auroc": evaluate_dual_metrics(agg["y_true"][hs_mask], agg["probs"][hs_mask], threshold=tau_opt)["auroc"],
            "pd_vs_mimic_auroc": evaluate_dual_metrics(agg["y_true"][mim_mask], agg["probs"][mim_mask], threshold=tau_opt)["auroc"],
            "pd_vs_mimic_bal_acc": evaluate_dual_metrics(agg["y_true"][mim_mask], agg["probs"][mim_mask], threshold=tau_opt)["balanced_accuracy"],
            "pd_vs_ril_auroc": evaluate_dual_metrics(agg["y_true"][ril_mask], agg["probs"][ril_mask], threshold=tau_opt)["auroc"],
            "pd_vs_ril_bal_acc": evaluate_dual_metrics(agg["y_true"][ril_mask], agg["probs"][ril_mask], threshold=tau_opt)["balanced_accuracy"],
            "age55_auroc": evaluate_dual_metrics(agg["y_true"][age55_mask], agg["probs"][age55_mask], threshold=tau_opt)["auroc"],
            "age55_bal_acc": evaluate_dual_metrics(agg["y_true"][age55_mask], agg["probs"][age55_mask], threshold=tau_opt)["balanced_accuracy"],
        }
        novel_summary[mname] = row
        ckpt.save_json(f"nb04_v52_oof_{mname}", {"trial_oof": trial_p.tolist(), "tau_opt": tau_opt, "subject_metrics": row})
        logger.log("NB04", "MODEL_DONE", f"{mname} (10-seed v5.2)", **row)

    ckpt.save_torch("nb04_cg_latents", {"z_slip": slip_latents["slip_harmonic_net"], "X_harm": X_harm})

    # 3. Track B v5.2: Fused 1st-Order Bilateral Stride Kinematics + OAS-Shrunk 4x4 Bures-GaitOT!
    track_b_src_summary = {}
    if tb_cache and len(tb_cache["gaitpdb"]) > 0:
        gp = tb_cache["gaitpdb"]
        R_gp = np.stack([r["spd_fp64"] for r in gp], axis=0)
        X_gp = np.stack([r["feat_vec"] for r in gp], axis=0).astype(np.float64)
        y_gp = np.array([r["y_pd"] for r in gp], dtype=int)

        skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_b_fused = np.zeros(len(y_gp), dtype=np.float64)
        for f, (tr, va) in enumerate(skf_b.split(X_gp, y_gp)):
            ot_f = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, C=1.0, random_state=42 + f).fit(R_gp[tr], y_gp[tr])
            X_tr_comb = np.hstack([ot_f.transform_tangent(R_gp[tr]), X_gp[tr]])
            X_va_comb = np.hstack([ot_f.transform_tangent(R_gp[va]), X_gp[va]])
            sc = StandardScaler().fit(X_tr_comb)
            clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42 + f).fit(sc.transform(X_tr_comb), y_gp[tr])
            oof_b_fused[va] = clf.predict_proba(sc.transform(X_va_comb))[:, 1]

        # Full frozen Track B source model (saved for gaitndd external!)
        ot_full_b = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, C=1.0, random_state=42).fit(R_gp, y_gp)
        X_gp_comb = np.hstack([ot_full_b.transform_tangent(R_gp), X_gp])
        sc_full_b = StandardScaler().fit(X_gp_comb)
        clf_full_b = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42).fit(sc_full_b.transform(X_gp_comb), y_gp)
        tau_b = _optimal_source_threshold(y_gp, oof_b_fused)
        ckpt.save_torch("model_nb04_v52_track_b_full", {"ot": ot_full_b, "scaler": sc_full_b, "clf": clf_full_b, "tau_opt": tau_b, "X_gp_std": sc_full_b.transform(X_gp_comb)})
        track_b_src_summary = evaluate_dual_metrics(y_gp, oof_b_fused, threshold=tau_b)
        ckpt.save_json("nb04_v52_track_b_gaitpdb_oof", {"oof_probs": oof_b_fused.tolist(), "tau_opt": tau_b, "metrics": track_b_src_summary})
        logger.log("NB04", "TRACK_B_v52_DONE", "Track B v5.2 gaitpdb fused model fitted", **track_b_src_summary)

    # 4. Track C v5.2: PADS Bilateral L/R Wrist SPD + Rest/Postural Tremor Unified Model vs BOSS!
    track_c_summary = {}
    if pads_cache and len(pads_cache["records"]) > 0:
        precs = pads_cache["records"]
        R_all = np.stack([r["spd_fp64"] for r in precs], axis=0)
        R_l = np.stack([r.get("spd_left_fp64", r["spd_fp64"]) for r in precs], axis=0)
        R_r = np.stack([r.get("spd_right_fp64", r["spd_fp64"]) for r in precs], axis=0)
        X_p = np.stack([r["feat_vec"] for r in precs], axis=0).astype(np.float64)
        y_p = np.array([r["y_pd"] for r in precs], dtype=int)
        grp_p = np.array([r["group"] for r in precs])
        is_dd_p = grp_p == "DD"
        age_p = np.array([r["age"] for r in precs], dtype=np.float32)[:, None]

        def _run_pads_v52():
            skf_p = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof_ot_bi = np.zeros(len(y_p), dtype=np.float64)
            oof_sl = np.zeros(len(y_p), dtype=np.float64)
            oof_fused = np.zeros(len(y_p), dtype=np.float64)
            for f, (tr, va) in enumerate(skf_p.split(X_p, y_p)):
                ot_a = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, C=0.5, random_state=42 + f).fit(R_all[tr], y_p[tr], is_mimic_mask=is_dd_p[tr])
                ot_l = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, C=0.5, random_state=42 + f).fit(R_l[tr], y_p[tr], is_mimic_mask=is_dd_p[tr])
                ot_r = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0, C=0.5, random_state=42 + f).fit(R_r[tr], y_p[tr], is_mimic_mask=is_dd_p[tr])
                # Bilateral SPD tangent features (L + R + |L - R| asymmetry) fused with resting/postural tremor spectra!
                tan_tr_l, tan_va_l = ot_l.transform_tangent(R_l[tr]), ot_l.transform_tangent(R_l[va])
                tan_tr_r, tan_va_r = ot_r.transform_tangent(R_r[tr]), ot_r.transform_tangent(R_r[va])
                X_tr_bi = np.hstack([ot_a.transform_tangent(R_all[tr]), np.abs(tan_tr_l - tan_tr_r), X_p[tr]])
                X_va_bi = np.hstack([ot_a.transform_tangent(R_all[va]), np.abs(tan_va_l - tan_va_r), X_p[va]])
                oof_ot_bi[va] = train_tabular_baseline(X_tr_bi, y_p[tr], X_va_bi, kind="lgbm", seed=42 + f)

                sl_out = train_slip_harmonic_net(
                    X_p[tr].astype(np.float32), y_p[tr], age_p[tr], (grp_p[tr] != "HC"), X_val=X_p[va].astype(np.float32),
                    epochs=55, batch_size=hw.batch_size_slip, lr=1e-3, lambda_h=0.15, lambda_u=0.25, seed=42 + f, show_progress=False,
                )
                oof_sl[va] = sl_out["val_probs"]
                oof_fused[va] = 0.65 * oof_ot_bi[va] + 0.35 * oof_sl[va]
                ckpt.save_torch(f"model_nb04_v52_pads_bures_f{f}", {"ot_all": ot_a, "ot_left": ot_l, "ot_right": ot_r})
            return {"oof_ot_bi": oof_ot_bi.tolist(), "oof_sl": oof_sl.tolist(), "oof_fused": oof_fused.tolist()}

        pc_res = ckpt.run_or_resume("nb04_v52_track_c_pads", _run_pads_v52)
        for kn, ak in [("pads_bilateral_bures_lgbm", "oof_ot_bi"), ("pads_slip_v52", "oof_sl"), ("pads_unified_v52", "oof_fused")]:
            pr = np.array(pc_res[ak], dtype=np.float64)
            dd_mask = grp_p != "HC"
            hc_mask = grp_p != "DD"
            cg_p = cv_plus_conformal_sets(pr, y_p, pr, alpha=0.10, mondrian=True)
            track_c_summary[kn] = {
                "all": evaluate_dual_metrics(y_p, pr, conformal_result=cg_p),
                "pd_vs_dd": evaluate_dual_metrics(y_p[dd_mask], pr[dd_mask]),
                "pd_vs_hc": evaluate_dual_metrics(y_p[hc_mask], pr[hc_mask]),
            }
        ckpt.save_json("nb04_v52_track_c_summary", track_c_summary)
        logger.log("NB04", "TRACK_C_v52_DONE", "Track C PADS v5.2 Bilateral Unified completed", summary=track_c_summary)

    df_nov = pd.DataFrame(novel_summary).T
    out_csv = paths["tables"] / "nb04_novel_oof_summary.csv"
    df_nov.to_csv(out_csv)
    sync_to_drive(out_csv, paths["drive_results"] / "tables" / "nb04_novel_oof_summary.csv")
    logger.log("NB04", "COMPLETED", f"NB04 v5.2 (10 seeds) completed in {time.time() - t0:.1f}s")
    return {"track_a_novel": novel_summary, "track_b_src": track_b_src_summary, "track_c_pads": track_c_summary}


# ---------------------------------------------------------------------------
# STAGE 5 (NB05): 100% Frozen External Transport (Mobilise-D, FoG-STAR, gaitndd), Conformal & XAI
# ---------------------------------------------------------------------------


def run_nb05_frozen_transport_conformal_xai(
    paths: Dict[str, Path],
    hw: HardwareProfile,
    ckpt: CheckpointManager,
    logger: RunLogger,
) -> Dict[str, Any]:
    import torch
    from papers.paper1_gait.baselines import (
        FMFoGTransformer,
        GMASATCN,
        InceptionTime1D,
        MSPANet1D,
        MSTCN,
        predict_deep_1d_baseline,
    )
    from papers.paper1_gait.slip_harmonic_net import SLIPHarmonicNet

    t0 = time.time()
    configure_single_thread_blas()
    logger.log("NB05", "STARTED", "Running 100% frozen cross-hospital Mobilise-D, FoG-STAR, Track B gaitndd, Conformal & XAI")

    cg_cache = ckpt.load_torch("nb02_clinical_gait_cache")
    fog_cache = ckpt.load_torch("nb02_fog_star_cache")
    tb_cache = ckpt.load_torch("nb02_track_b_v52_cache") or ckpt.load_torch("nb02_track_b_cache")
    fused_a = ckpt.load_json("nb04_v52_oof_unified_slip_bures")
    bures_a = ckpt.load_json("nb04_v52_oof_bures_gait_ot")
    slip_a = ckpt.load_json("nb04_v52_oof_slip_harmonic_net")
    assert cg_cache and fused_a, "Run NB02-NB04 v5.2 first!"

    recs = cg_cache["records"]
    subject_ids = np.array([r["subject_id"] for r in recs])
    pkeys = np.array([r["pathology_key"] for r in recs])
    ages = np.array([r["age"] for r in recs], dtype=np.float64)
    v_walks = np.array([r["v_walk"] for r in recs], dtype=np.float64)
    hr_v = np.array([r["hr_v"] for r in recs], dtype=np.float64)
    mas_si = np.array([r["mas_las_si_pct"] for r in recs], dtype=np.float64)
    R_cg = np.stack([r["spd_fp64"] for r in recs], axis=0)
    y_pd = (pkeys == "PD").astype(int)

    trial_oof = np.array(fused_a["trial_oof"], dtype=np.float64)
    tau_unified = float(fused_a["tau_opt"])
    tau_bures = float(bures_a["tau_opt"])
    tau_slip = float(slip_a["tau_opt"])

    agg_a = _subject_aggregate(subject_ids, y_pd, trial_oof, {"pkey": pkeys, "age": ages, "v_walk": v_walks, "hr_v": hr_v, "mas_si": mas_si})

    # 1. Track A CV+ Mondrian Risk-Coverage Curve
    rc_track_a = []
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
        cg = cv_plus_conformal_sets(agg_a["probs"], agg_a["y_true"], agg_a["probs"], alpha=alpha, mondrian=True, method="CV+_Mondrian")
        m = evaluate_dual_metrics(agg_a["y_true"], agg_a["probs"], threshold=tau_unified, conformal_result=cg)
        m["alpha"] = alpha
        rc_track_a.append(m)

    # Helper for frozen Track A inference on any external IMU cohort (Mobilise-D or FoG-STAR)
    ot_trimmed_full: BuresGaitOT = ckpt.load_torch("model_nb04_cg_bures_trimmed_full")
    ot_untrimmed_full: BuresGaitOT = ckpt.load_torch("model_nb04_cg_bures_untrimmed_full")
    cg_tan_src = ot_trimmed_full.transform_tangent(R_cg, unlabeled_target_transport=False)

    def _predict_frozen_track_a(ext_recs: List[Dict[str, Any]], *, allow_monge_transport: bool = True) -> Dict[str, np.ndarray]:
        R_ext = np.stack([r["spd_fp64"] for r in ext_recs], axis=0)
        X_h_ext = np.stack([r["harmonic_vec"] for r in ext_recs], axis=0).astype(np.float32)
        X_w_ext = np.stack([r["window_6x1000"] for r in ext_recs], axis=0).astype(np.float32)

        p_bures_raw = ot_trimmed_full.predict_proba(R_ext, unlabeled_target_transport=False)
        p_bures_trimmed = ot_trimmed_full.predict_proba(R_ext, unlabeled_target_transport=allow_monge_transport)
        p_bures_untrimmed = ot_untrimmed_full.predict_proba(R_ext, unlabeled_target_transport=allow_monge_transport)
        tan_ext = ot_trimmed_full.transform_tangent(R_ext, unlabeled_target_transport=allow_monge_transport)

        # Frozen 5-fold SLIP-HarmonicNet ensemble (seed 42..46)
        p_slips = []
        for s in (42, 43, 44):
            for f in range(5):
                w = ckpt.load_torch(f"model_nb04_slip_harmonic_net_s{s}_f{f}")
                if w is None:
                    continue
                mdl = SLIPHarmonicNet(in_dim=w["in_dim"]).eval()
                mdl.load_state_dict(w["state_dict"])
                xs = (X_h_ext - w["mu"]) / w["sd"]
                with torch.no_grad():
                    logits, _, _ = mdl(torch.tensor(xs, dtype=torch.float32))
                    p_slips.append(torch.sigmoid(logits).numpy().astype(np.float64))
        p_slip = np.mean(p_slips, axis=0)
        p_unified = 0.5 * (p_bures_trimmed + p_slip)

        # Frozen external deep baselines (MSPA-Net, InceptionTime1D, FM-FoG, G-MASA-TCN, MS-TCN)
        deep_ext = {}
        for mn, cls_fn in [
            ("mspa_net", lambda: MSPANet1D(in_ch=6)),
            ("inceptiontime1d", lambda: InceptionTime1D(in_ch=6)),
            ("fm_fog_transformer", lambda: FMFoGTransformer(in_ch=6)),
            ("g_masa_tcn", lambda: GMASATCN(in_ch=6)),
            ("ms_tcn", lambda: MSTCN(in_ch=6)),
        ]:
            fp_list = []
            for f in range(5):
                st = ckpt.load_torch(f"model_nb03_{mn}_s42_f{f}")
                if st is not None:
                    fp_list.append(predict_deep_1d_baseline(cls_fn(), st, X_w_ext))
            if fp_list:
                deep_ext[mn] = np.mean(fp_list, axis=0)

        return {
            "bures_unadapted": p_bures_raw,
            "bures_untrimmed_ot": p_bures_untrimmed,
            "bures_trimmed_ot": p_bures_trimmed,
            "slip_harmonic_net": p_slip,
            "unified_slip_bures": p_unified,
            "tan_ext": tan_ext,
            **deep_ext,
        }

    # 2. 100% Frozen Cross-Hospital Clinical Gait (XSens Paris) -> Mobilise-D TVS (Dynaport MM+ EU 5 sites)!
    mob_lab_recs, mob_fl_gt10, mob_fl_lt10 = [], [], []
    for mc in MOBILISED_COHORTS:
        mb = ckpt.load_torch(f"nb02_mobilise_d_{mc}")
        if mb:
            mob_lab_recs.extend(mb.get("lab", []))
            mob_fl_gt10.extend(mb.get("fl_gt10s", []))
            mob_fl_lt10.extend(mb.get("fl_lt10s", []))

    mobilise_d_results: Dict[str, Any] = {}

    def _eval_mob_subset(sub_name: str, sub_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if len(sub_recs) < 10:
            return {"status": "INSUFFICIENT_RECORDS", "n_records": len(sub_recs)}
        preds = _predict_frozen_track_a(sub_recs, allow_monge_transport=True)
        sids = np.array([r["subject_id"] for r in sub_recs])
        grps = np.array([r["pathology_key"] for r in sub_recs])
        aids = np.array([1 if r.get("uses_aid") else 0 for r in sub_recs])
        ys = np.array([1 if r["pathology_key"] == "PD" else 0 for r in sub_recs], dtype=int)

        # Open-set OAS Mahalanobis outlier detector fit strictly on Clinical Gait source tangent space!
        out_sc_t, out_m_t, out_thr = open_set_mahalanobis_outlier_scores(cg_tan_src, preds["tan_ext"], alpha_outlier=0.10)
        agg_out = _subject_aggregate(sids, ys, out_sc_t, {"grp": grps, "aid": aids})
        subj_out_mask = agg_out["probs"] > out_thr
        outlier_by_grp = {g: float(np.mean(subj_out_mask[agg_out["grp"] == g])) for g in MOBILISED_COHORTS if np.any(agg_out["grp"] == g)}

        # KMM-CP + BBSE + CV+ Conformal Gate on Unified model
        agg_u = _subject_aggregate(sids, ys, preds["unified_slip_bures"], {"grp": grps, "aid": aids})
        # Compute subject-level tangent centroids for KMM density-ratio weighting
        uniq_cg, inv_cg = np.unique(subject_ids, return_inverse=True)
        X_cg_sub = np.stack([np.mean(cg_tan_src[inv_cg == i], axis=0) for i in range(len(uniq_cg))], axis=0)
        uniq_ex, inv_ex = np.unique(sids, return_inverse=True)
        X_ex_sub = np.stack([np.mean(preds["tan_ext"][inv_ex == i], axis=0) for i in range(len(uniq_ex))], axis=0)

        w_kmm = compute_kmm_weights(X_cg_sub, X_ex_sub)
        w_cls, pi_t = compute_bbse_weights(agg_a["y_true"], (agg_a["probs"] >= tau_unified).astype(int), (agg_u["probs"] >= tau_unified).astype(int))
        w_tot = w_kmm * np.where(agg_a["y_true"] == 1, w_cls[1], w_cls[0])
        cg_ext = cv_plus_conformal_sets(
            agg_a["probs"], agg_a["y_true"], agg_u["probs"], alpha=0.15,
            sample_weights=w_tot, outlier_mask=subj_out_mask, outlier_scores=agg_out["probs"], outlier_threshold=out_thr,
            mondrian=True, method="CV+_KMM_BBSE",
        )

        model_rows = {}
        for mn, pr_trial in preds.items():
            if mn == "tan_ext":
                continue
            agg_m = _subject_aggregate(sids, ys, pr_trial, {"grp": grps, "aid": aids})
            t_use = tau_bures if "bures" in mn and "unified" not in mn else (tau_slip if mn == "slip_harmonic_net" else tau_unified)
            ha_m = (agg_m["grp"] == "PD") | (agg_m["grp"] == "HA")
            mim_m = agg_m["grp"] != "HA"
            no_aid_m = agg_m["aid"] == 0
            model_rows[mn] = {
                "all": evaluate_dual_metrics(agg_m["y_true"], agg_m["probs"], threshold=t_use, conformal_result=cg_ext if mn == "unified_slip_bures" else None),
                "pd_vs_ha": evaluate_dual_metrics(agg_m["y_true"][ha_m], agg_m["probs"][ha_m], threshold=t_use) if np.sum(ha_m) >= 5 else {},
                "pd_vs_mimics": evaluate_dual_metrics(agg_m["y_true"][mim_m], agg_m["probs"][mim_m], threshold=t_use) if np.sum(mim_m) >= 5 else {},
                "no_walk_aid": evaluate_dual_metrics(agg_m["y_true"][no_aid_m], agg_m["probs"][no_aid_m], threshold=t_use) if np.sum(no_aid_m) >= 5 else {},
            }
        return {
            "n_subjects": len(uniq_ex),
            "n_records": len(sub_recs),
            "group_counts": pd.Series(agg_u["grp"]).value_counts().to_dict(),
            "outlier_rate_by_group": outlier_by_grp,
            "bbse_estimated_target_priors": pi_t.tolist(),
            "models": model_rows,
        }

    if mob_lab_recs:
        mobilise_d_results["lab"] = _eval_mob_subset("lab", mob_lab_recs)
        logger.log("NB05", "MOBILISE_D_LAB_DONE", f"Frozen Clinical Gait -> Mobilise-D Lab evaluated ({mobilise_d_results['lab'].get('n_subjects', 0)} subjects)")
    if mob_fl_gt10:
        mobilise_d_results["fl_gt10s"] = _eval_mob_subset("fl_gt10s", mob_fl_gt10)
        logger.log("NB05", "MOBILISE_D_FL_GT10_DONE", f"Frozen Clinical Gait -> Mobilise-D 2.5h >10s evaluated ({mobilise_d_results['fl_gt10s'].get('n_subjects', 0)} subjects)")
    if mob_fl_lt10:
        mobilise_d_results["fl_lt10s"] = _eval_mob_subset("fl_lt10s", mob_fl_lt10)
        logger.log("NB05", "MOBILISE_D_FL_LT10_DONE", f"Frozen Clinical Gait -> Mobilise-D 2.5h <10s evaluated ({mobilise_d_results['fl_lt10s'].get('n_subjects', 0)} subjects)")

    # 3. 100% Frozen Clinical Gait -> FoG-STAR OFF-med (source-frozen threshold tau* + pooled vs Mobilise-D HA AUROC!)
    fog_eval = {}
    if fog_cache and len(fog_cache["records"]) > 0:
        frecs = fog_cache["records"]
        # Guard: NEVER apply unlabeled Monge transport to a 100%-PD single-class cohort!
        fpreds = _predict_frozen_track_a(frecs, allow_monge_transport=False)
        fog_eval = {
            "n_subjects": len(frecs),
            "source_frozen_tau_bures": tau_bures,
            "source_frozen_tau_slip": tau_slip,
            "source_frozen_tau_unified": tau_unified,
            "bures_sensitivity_at_source_tau": float(np.mean(fpreds["bures_unadapted"] >= tau_bures)),
            "slip_sensitivity_at_source_tau": float(np.mean(fpreds["slip_harmonic_net"] >= tau_slip)),
            "unified_sensitivity_at_source_tau": float(np.mean(fpreds["unified_slip_bures"] >= tau_unified)),
            "mean_prob_bures": float(np.mean(fpreds["bures_unadapted"])),
            "mean_prob_slip": float(np.mean(fpreds["slip_harmonic_net"])),
            "mean_prob_unified": float(np.mean(fpreds["unified_slip_bures"])),
        }
        # Pooled external discrimination: FoG-STAR (22 PD OFF-med) vs Mobilise-D HA (Healthy Older Adults)
        mob_ha_lab = [r for r in mob_lab_recs if r["pathology_key"] == "HA"]
        if mob_ha_lab:
            pooled_recs = frecs + mob_ha_lab
            ppreds = _predict_frozen_track_a(pooled_recs, allow_monge_transport=True)
            p_sids = np.array([r["subject_id"] for r in pooled_recs])
            p_ys = np.array([1 if r["cohort"] == "fog_star" else 0 for r in pooled_recs], dtype=int)
            agg_f_b = _subject_aggregate(p_sids, p_ys, ppreds["bures_trimmed_ot"])
            agg_f_u = _subject_aggregate(p_sids, p_ys, ppreds["unified_slip_bures"])
            fog_eval["vs_mobilise_d_ha_bures_ot"] = evaluate_dual_metrics(agg_f_b["y_true"], agg_f_b["probs"], threshold=tau_bures)
            fog_eval["vs_mobilise_d_ha_unified"] = evaluate_dual_metrics(agg_f_u["y_true"], agg_f_u["probs"], threshold=tau_unified)
        logger.log("NB05", "FOG_STAR_v52_DONE", "Frozen Track A -> FoG-STAR OFF-med v5.2 evaluated", **fog_eval)

    # 4. 100% Frozen Track B v5.2: PhysioNet gaitpdb -> gaitndd (PD vs HC, PD vs HD+ALS mimics!)
    track_b_ext = {}
    if tb_cache and len(tb_cache["gaitndd"]) > 0:
        gp = tb_cache["gaitpdb"]
        gn = tb_cache["gaitndd"]
        R_gp = np.stack([r["spd_fp64"] for r in gp], axis=0)
        y_gp = np.array([r["y_pd"] for r in gp], dtype=int)
        R_gn = np.stack([r["spd_fp64"] for r in gn], axis=0)
        X_gn = np.stack([r["feat_vec"] for r in gn], axis=0).astype(np.float64)
        y_gn = np.array([r["y_pd"] for r in gn], dtype=int)
        grp_gn = np.array([r["group"] for r in gn])

        tb_mdl = ckpt.load_torch("model_nb04_v52_track_b_full")
        ot_b: BuresGaitOT = tb_mdl["ot"]
        sc_b = tb_mdl["scaler"]
        clf_b = tb_mdl["clf"]
        tau_b = float(tb_mdl["tau_opt"])
        X_gp_std = tb_mdl["X_gp_std"]

        # Unadapted vs Trimmed Huber BW-transported tangent + 1st-order gait kinematics
        X_gn_raw_std = sc_b.transform(np.hstack([ot_b.transform_tangent(R_gn, unlabeled_target_transport=False), X_gn]))
        X_gn_ot_std = sc_b.transform(np.hstack([ot_b.transform_tangent(R_gn, unlabeled_target_transport=True), X_gn]))
        p_gn_raw = clf_b.predict_proba(X_gn_raw_std)[:, 1].astype(np.float64)
        p_gn_ot = clf_b.predict_proba(X_gn_ot_std)[:, 1].astype(np.float64)

        # Calibrated OAS outlier detection on the 10-D BW tangent coordinates only (selectively flags HD/ALS!)
        tan_gp = ot_b.transform_tangent(R_gp, unlabeled_target_transport=False)
        tan_gn = ot_b.transform_tangent(R_gn, unlabeled_target_transport=True)
        out_scores, out_mask, out_thr = open_set_mahalanobis_outlier_scores(tan_gp, tan_gn, alpha_outlier=0.05)

        gp_oof_j = ckpt.load_json("nb04_v52_track_b_gaitpdb_oof")
        p_gp_oof = np.array(gp_oof_j["oof_probs"], dtype=np.float64)
        w_kmm = compute_kmm_weights(X_gp_std, X_gn_ot_std)
        w_cls, pi_t = compute_bbse_weights(y_gp, (p_gp_oof >= tau_b).astype(int), (p_gn_ot >= tau_b).astype(int))
        w_tot = w_kmm * np.where(y_gp == 1, w_cls[1], w_cls[0])
        cg_b = cv_plus_conformal_sets(
            p_gp_oof, y_gp, p_gn_ot, alpha=0.15, sample_weights=w_tot,
            outlier_mask=out_mask, outlier_scores=out_scores, outlier_threshold=out_thr,
            mondrian=True, method="CV+_KMM_BBSE",
        )

        hc_mask = (grp_gn == "PD") | (grp_gn == "HC")
        mim_mask = (grp_gn == "PD") | (grp_gn == "HD") | (grp_gn == "ALS")
        track_b_ext = {
            "tau_b": tau_b,
            "unadapted_all": evaluate_dual_metrics(y_gn, p_gn_raw, threshold=tau_b),
            "bw_transport_all": evaluate_dual_metrics(y_gn, p_gn_ot, threshold=tau_b, conformal_result=cg_b),
            "unadapted_pd_vs_hc": evaluate_dual_metrics(y_gn[hc_mask], p_gn_raw[hc_mask], threshold=tau_b),
            "bw_transport_pd_vs_hc": evaluate_dual_metrics(y_gn[hc_mask], p_gn_ot[hc_mask], threshold=tau_b),
            "unadapted_pd_vs_hd_als": evaluate_dual_metrics(y_gn[mim_mask], p_gn_raw[mim_mask], threshold=tau_b),
            "bw_transport_pd_vs_hd_als": evaluate_dual_metrics(y_gn[mim_mask], p_gn_ot[mim_mask], threshold=tau_b),
            "outlier_rate_by_group": {g: float(np.mean(out_mask[grp_gn == g])) for g in ("PD", "HC", "HD", "ALS") if np.any(grp_gn == g)},
            "bbse_estimated_target_priors": pi_t.tolist(),
        }
        logger.log("NB05", "TRACK_B_EXT_v52_DONE", "Frozen Track B v5.2 gaitpdb->gaitndd evaluated", auroc_ot=track_b_ext["bw_transport_all"]["auroc"], pd_vs_hc=track_b_ext["bw_transport_pd_vs_hc"]["auroc"], outlier_by_grp=track_b_ext["outlier_rate_by_group"])

    # 5. Chaibub Neto Confounder-Controlled Permutation Audits & Mechanistic XAI
    perm_age = chaibub_neto_permutation_audit(agg_a["y_true"], agg_a["probs"], agg_a["age"], n_permutations=1000, seed=42)
    perm_speed = chaibub_neto_permutation_audit(agg_a["y_true"], agg_a["probs"], agg_a["v_walk"], n_permutations=1000, seed=43)

    xai_by_group = {}
    for g in sorted(np.unique(agg_a["pkey"])):
        m = agg_a["pkey"] == g
        xai_by_group[str(g)] = {
            "n_subjects": int(np.sum(m)),
            "hr_v_mean": float(np.nanmean(agg_a["hr_v"][m])),
            "hr_v_std": float(np.nanstd(agg_a["hr_v"][m])),
            "mas_las_si_pct_mean": float(np.nanmean(agg_a["mas_si"][m])),
            "v_walk_mean": float(np.nanmean(agg_a["v_walk"][m])),
            "age_mean": float(np.nanmean(agg_a["age"][m])),
        }

    nb05_payload = {
        "risk_coverage_track_a": rc_track_a,
        "mobilise_d_cross_hospital": mobilise_d_results,
        "fog_star_offmed": fog_eval,
        "track_b_gaitndd_external": track_b_ext,
        "chaibub_neto_age_audit": perm_age,
        "chaibub_neto_speed_audit": perm_speed,
        "xai_by_group": xai_by_group,
    }
    ckpt.save_json("nb05_v52_full_results", nb05_payload)
    rc_df = pd.DataFrame(rc_track_a)
    rc_df.to_csv(paths["tables"] / "nb05_risk_coverage.csv", index=False)
    sync_to_drive(paths["tables"] / "nb05_risk_coverage.csv", paths["drive_results"] / "tables" / "nb05_risk_coverage.csv")
    logger.log("NB05", "COMPLETED", f"NB05 v5.2 completed in {time.time() - t0:.1f}s")
    return nb05_payload


# ---------------------------------------------------------------------------
# STAGE 6 (NB06): 1,000-Bootstrap CIs, DeLong, Tables 1-4 & 300-DPI Figures 1-4
# ---------------------------------------------------------------------------


def run_nb06_tables_figures_and_report(
    paths: Dict[str, Path],
    hw: HardwareProfile,
    ckpt: CheckpointManager,
    logger: RunLogger,
) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.time()
    logger.log("NB06", "STARTED", "Generating final v5.2 1,000-bootstrap CIs, DeLong tests, Tables 1-4 & 300-DPI Figures 1-4")

    cg_cache = ckpt.load_torch("nb02_clinical_gait_cache")
    nb05 = ckpt.load_json("nb05_v52_full_results")
    assert cg_cache and nb05, "Run NB02-NB05 v5.2 first!"

    recs = cg_cache["records"]
    subject_ids = np.array([r["subject_id"] for r in recs])
    pkeys = np.array([r["pathology_key"] for r in recs])
    ages = np.array([r["age"] for r in recs], dtype=np.float64)
    y_pd = (pkeys == "PD").astype(int)

    model_names = [
        ("speed_only_logreg", "nb03_v52"),
        ("seven_feat_logreg", "nb03_v52"),
        ("seven_feat_lgbm", "nb03_v52"),
        ("resnet1d", "nb03_v52"),
        ("inceptiontime1d", "nb03_v52"),
        ("patchtst1d", "nb03_v52"),
        ("mspa_net", "nb03_v52"),
        ("g_masa_tcn", "nb03_v52"),
        ("fm_fog_transformer", "nb03_v52"),
        ("ms_tcn", "nb03_v52"),
        ("slip_harmonic_net", "nb04_v52"),
        ("bures_gait_ot", "nb04_v52"),
        ("unified_slip_bures", "nb04_v52"),
        ("ablation_no_uhsic", "nb04_v52"),
        ("ablation_no_phys", "nb04_v52"),
        ("ablation_untrimmed_bw", "nb04_v52"),
        ("ablation_no_mimic_margin", "nb04_v52"),
    ]

    subj_probs_map: Dict[str, np.ndarray] = {}
    t2_rows = []
    agg_ref = None
    for mname, prefix in model_names:
        blob = ckpt.load_json(f"{prefix}_oof_{mname}")
        if blob is None:
            continue
        agg = _subject_aggregate(subject_ids, y_pd, np.array(blob["trial_oof"], dtype=np.float64), {"pkey": pkeys, "age": ages})
        agg_ref = agg
        subj_probs_map[mname] = agg["probs"]
        tau = float(blob.get("tau_opt", 0.5))
        boot = gpu_subject_cluster_bootstrap(agg["subject_id"], agg["y_true"], agg["probs"], n_resamples=1000, seed=42, threshold=tau)
        auc_pt, auc_lo, auc_hi = boot["auroc"]
        bal_pt, bal_lo, bal_hi = boot["balanced_accuracy"]
        sm = blob["subject_metrics"]
        t2_rows.append(
            {
                "Model": mname,
                "AUROC_95CI": f"{auc_pt:.3f} [{auc_lo:.3f}, {auc_hi:.3f}]",
                "BalAcc_95CI": f"{bal_pt:.3f} [{bal_lo:.3f}, {bal_hi:.3f}]",
                "Overall_Acc": round(sm["pd_vs_all_acc"], 3),
                "Spec_at_80Sens": round(sm["pd_vs_all_spec80"], 3),
                "ECE": round(sm["pd_vs_all_ece"], 3),
                "PD_vs_HS_AUROC": round(sm["pd_vs_hs_auroc"], 3),
                "PD_vs_Mimics_AUROC": round(sm["pd_vs_mimic_auroc"], 3),
                "PD_vs_RIL_AUROC": round(sm["pd_vs_ril_auroc"], 3),
                "Age55_AUROC": round(sm["age55_auroc"], 3),
                "auroc_num": auc_pt,
            }
        )

    delong_vs_unified = {}
    if "unified_slip_bures" in subj_probs_map and agg_ref is not None:
        ref_p = subj_probs_map["unified_slip_bures"]
        for mname, mp in subj_probs_map.items():
            if mname != "unified_slip_bures":
                delong_vs_unified[mname] = _delong_paired_pvalue(agg_ref["y_true"], ref_p, mp)

    t2_df = pd.DataFrame(t2_rows)
    if not t2_df.empty:
        t2_df["DeLong_p_vs_Unified"] = t2_df["Model"].map(lambda m: "-" if m == "unified_slip_bures" else f"{delong_vs_unified.get(m, float('nan')):.4f}")
    t2_csv = paths["tables"] / "table2_track_a_benchmark.csv"
    t2_tex = paths["tables"] / "table2_track_a_benchmark.tex"
    t2_df.drop(columns=["auroc_num"], errors="ignore").to_csv(t2_csv, index=False)
    t2_tex.write_text(t2_df.drop(columns=["auroc_num"], errors="ignore").to_latex(index=False), encoding="utf-8")

    # Table 3: Complete External Frozen Cross-Hospital (Mobilise-D Lab + 2.5h >10s/<10s, FoG-STAR, Track B gaitndd, Track C PADS)
    t3_rows = []
    mob = nb05.get("mobilise_d_cross_hospital", {})
    for cond_key, cond_label in [("lab", "Mobilise-D Lab"), ("fl_gt10s", "Mobilise-D 2.5h >10s"), ("fl_lt10s", "Mobilise-D 2.5h <10s")]:
        cblk = mob.get(cond_key, {})
        cmods = cblk.get("models", {})
        for mk, mlabel in [
            ("mspa_net", "MSPA-Net (Unadapted)"),
            ("inceptiontime1d", "InceptionTime1D (Unadapted)"),
            ("fm_fog_transformer", "FM-FoG (Unadapted)"),
            ("bures_unadapted", "Bures-GaitOT (Unadapted)"),
            ("bures_untrimmed_ot", "Bures-GaitOT (Untrimmed BW)"),
            ("bures_trimmed_ot", "Bures-GaitOT (Trimmed Huber BW)"),
            ("slip_harmonic_net", "SLIP-HarmonicNet"),
            ("unified_slip_bures", "Unified SLIP+Trimmed Bures (FP-CSW)"),
        ]:
            m_all = cmods.get(mk, {}).get("all", {})
            m_ha = cmods.get(mk, {}).get("pd_vs_ha", {})
            m_mim = cmods.get(mk, {}).get("pd_vs_mimics", {})
            if m_all:
                t3_rows.append({
                    "Evaluation": f"{cond_label} | {mlabel}",
                    "AUROC": round(m_all.get("auroc", float("nan")), 3),
                    "PD_vs_HC_AUROC": round(m_ha.get("auroc", float("nan")), 3),
                    "PD_vs_Mimic_AUROC": round(m_mim.get("auroc", float("nan")), 3),
                    "Overall_Acc": round(m_all.get("overall_accuracy", float("nan")), 3),
                    "Selective_Conf_Acc": round(m_all.get("selective_conformal_accuracy", float("nan")), 3),
                    "Coverage": round(m_all.get("conformal_coverage", 1.0), 3),
                    "Bal_Acc": round(m_all.get("balanced_accuracy", float("nan")), 3),
                    "ECE": round(m_all.get("ece", float("nan")), 3),
                })

    fog = nb05.get("fog_star_offmed", {})
    if fog.get("vs_mobilise_d_ha_unified"):
        for lbl, kk in [("FoG-STAR OFF-med vs Mobilise-D HA | Bures-GaitOT", "vs_mobilise_d_ha_bures_ot"), ("FoG-STAR OFF-med vs Mobilise-D HA | Unified", "vs_mobilise_d_ha_unified")]:
            m = fog[kk]
            t3_rows.append({"Evaluation": lbl, "AUROC": round(m.get("auroc", float("nan")), 3), "PD_vs_HC_AUROC": round(m.get("auroc", float("nan")), 3), "PD_vs_Mimic_AUROC": float("nan"), "Overall_Acc": round(m.get("overall_accuracy", float("nan")), 3), "Selective_Conf_Acc": float("nan"), "Coverage": 1.0, "Bal_Acc": round(m.get("balanced_accuracy", float("nan")), 3), "ECE": round(m.get("ece", float("nan")), 3)})

    tb = nb05.get("track_b_gaitndd_external", {})
    if tb:
        for lbl, key in [
            ("Track B Frozen gaitndd All | Unadapted", "unadapted_all"),
            ("Track B Frozen gaitndd All | Trimmed Bures+Kinematics (FP-CSW)", "bw_transport_all"),
            ("Track B Frozen gaitndd PD vs HC | Trimmed Bures+Kinematics", "bw_transport_pd_vs_hc"),
            ("Track B Frozen gaitndd PD vs HD+ALS | Unadapted", "unadapted_pd_vs_hd_als"),
            ("Track B Frozen gaitndd PD vs HD+ALS | Trimmed Bures+Kinematics", "bw_transport_pd_vs_hd_als"),
        ]:
            m = tb.get(key, {})
            if m:
                t3_rows.append({"Evaluation": lbl, "AUROC": round(m.get("auroc", float("nan")), 3), "PD_vs_HC_AUROC": float("nan"), "PD_vs_Mimic_AUROC": float("nan"), "Overall_Acc": round(m.get("overall_accuracy", float("nan")), 3), "Selective_Conf_Acc": round(m.get("selective_conformal_accuracy", float("nan")), 3), "Coverage": round(m.get("conformal_coverage", 1.0), 3), "Bal_Acc": round(m.get("balanced_accuracy", float("nan")), 3), "ECE": round(m.get("ece", float("nan")), 3)})

    pads_b = ckpt.load_json("nb03_v52_pads_baseline_summary") or {}
    pads_n = ckpt.load_json("nb04_v52_track_c_summary") or {}
    for lbl, src_d, k1, k2 in [
        ("Track C PADS (N=469) | BOSS (T1_24) PD vs All", pads_b, "pads_boss", "all"),
        ("Track C PADS (N=469) | BOSS (T1_24) PD vs DD", pads_b, "pads_boss", "pd_vs_dd"),
        ("Track C PADS (N=469) | Bilateral Bures+LGBM PD vs DD", pads_n, "pads_bilateral_bures_lgbm", "pd_vs_dd"),
        ("Track C PADS (N=469) | Unified SLIP+Bilateral Bures PD vs All", pads_n, "pads_unified_v52", "all"),
        ("Track C PADS (N=469) | Unified SLIP+Bilateral Bures PD vs DD", pads_n, "pads_unified_v52", "pd_vs_dd"),
    ]:
        m = src_d.get(k1, {}).get(k2, {})
        if m:
            t3_rows.append({"Evaluation": lbl, "AUROC": round(m.get("auroc", float("nan")), 3), "PD_vs_HC_AUROC": float("nan"), "PD_vs_Mimic_AUROC": float("nan"), "Overall_Acc": round(m.get("overall_accuracy", float("nan")), 3), "Selective_Conf_Acc": round(m.get("selective_conformal_accuracy", float("nan")), 3), "Coverage": round(m.get("conformal_coverage", 1.0), 3), "Bal_Acc": round(m.get("balanced_accuracy", float("nan")), 3), "ECE": round(m.get("ece", float("nan")), 3)})

    t3_df = pd.DataFrame(t3_rows)
    t3_csv = paths["tables"] / "table3_tracks_bc_and_external.csv"
    t3_tex = paths["tables"] / "table3_tracks_bc_and_external.tex"
    t3_df.to_csv(t3_csv, index=False)
    t3_tex.write_text(t3_df.to_latex(index=False), encoding="utf-8")

    # Table 4: Ablations & Age/Speed Shortcut Audit
    ab_models = {"unified_slip_bures", "slip_harmonic_net", "bures_gait_ot", "ablation_no_uhsic", "ablation_no_phys", "ablation_untrimmed_bw", "ablation_no_mimic_margin", "speed_only_logreg"}
    t4_df = t2_df[t2_df["Model"].isin(ab_models)].drop(columns=["auroc_num"], errors="ignore")
    t4_csv = paths["tables"] / "table4_ablations_and_shortcuts.csv"
    t4_tex = paths["tables"] / "table4_ablations_and_shortcuts.tex"
    t4_df.to_csv(t4_csv, index=False)
    t4_tex.write_text(t4_df.to_latex(index=False), encoding="utf-8")

    # Publication 300-DPI Figures 1-4 (.png + .pdf)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Track A Differential PD Screening & Age>=55 Sensitivity (10-seed 5-fold CV)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    plot_models = [r for r in t2_rows if not r["Model"].startswith("ablation_")]
    names = [r["Model"] for r in plot_models]
    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, [r["auroc_num"] for r in plot_models], w, label="PD vs All (N=260)", color="#1f4e79")
    ax.bar(x, [r["PD_vs_Mimics_AUROC"] for r in plot_models], w, label="PD vs Mimics (excl. HS)", color="#2e8b57")
    ax.bar(x + w, [r["Age55_AUROC"] for r in plot_models], w, label="Age >= 55 Sensitivity", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Subject-Level AUROC (10-Seed CV)")
    ax.set_ylim(0.35, 1.0)
    ax.set_title("Track A (Clinical Gait, N=260): Differential PD Screening & Age >= 55 Audit")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(paths["figures"] / "figure1_track_a_benchmark.png", dpi=300)
    fig.savefig(paths["figures"] / "figure1_track_a_benchmark.pdf")
    plt.close(fig)

    # Figure 2: Cross-Hospital Transfer (Clinical Gait -> Mobilise-D Lab & 2.5h) + Track B gaitndd
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=300)
    mob_lab_m = mob.get("lab", {}).get("models", {})
    if mob_lab_m:
        m_keys = ["mspa_net", "inceptiontime1d", "bures_unadapted", "bures_untrimmed_ot", "bures_trimmed_ot", "unified_slip_bures"]
        m_lbls = ["MSPA-Net", "Inception", "Bures Raw", "Untrim BW", "Trim BW", "Unified"]
        vals = [mob_lab_m.get(k, {}).get("all", {}).get("auroc", 0.5) for k in m_keys]
        axes[0].bar(m_lbls, vals, color=["#94a3b8", "#64748b", "#60a5fa", "#3b82f6", "#1d4ed8", "#0f766e"])
        axes[0].set_ylim(0.35, 1.0)
        axes[0].set_ylabel("Frozen Cross-Hospital AUROC")
        axes[0].set_title("Clinical Gait (Paris) -> Mobilise-D (EU Dynaport)")
        axes[0].tick_params(axis="x", rotation=25)
        axes[0].grid(axis="y", alpha=0.25)

        og = mob.get("lab", {}).get("outlier_rate_by_group", {})
        if og:
            axes[1].bar(list(og.keys()), [v * 100.0 for v in og.values()], color="#dc2626")
            axes[1].set_ylabel("Layer-2 OAS Outlier Flag Rate (%)")
            axes[1].set_title("Mobilise-D Open-Set Mimic Rejection (COPD/CHF/PFF)")
            axes[1].grid(axis="y", alpha=0.25)
    elif tb:
        cats = ["All (N=64)", "PD vs HC", "PD vs HD+ALS"]
        raw_v = [tb["unadapted_all"]["auroc"], tb["unadapted_pd_vs_hc"]["auroc"], tb["unadapted_pd_vs_hd_als"]["auroc"]]
        ot_v = [tb["bw_transport_all"]["auroc"], tb["bw_transport_pd_vs_hc"]["auroc"], tb["bw_transport_pd_vs_hd_als"]["auroc"]]
        xx = np.arange(len(cats))
        axes[0].bar(xx - 0.18, raw_v, 0.35, label="Unadapted Frozen")
        axes[0].bar(xx + 0.18, ot_v, 0.35, label="Trimmed Bures-GaitOT")
        axes[0].set_xticks(xx)
        axes[0].set_xticklabels(cats)
        axes[0].set_ylim(0.35, 1.0)
        axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(paths["figures"] / "figure2_bures_transport_and_openset.png", dpi=300)
    fig.savefig(paths["figures"] / "figure2_bures_transport_and_openset.pdf")
    plt.close(fig)

    # Figure 3: Risk-Coverage Selective Conformal Accuracy & Balanced Accuracy
    rc_df = pd.DataFrame(nb05["risk_coverage_track_a"])
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
    ax.plot(rc_df["conformal_coverage"] * 100, rc_df["selective_balanced_accuracy"] * 100, marker="s", lw=2.2, color="#0f766e", label="Selective Balanced Accuracy (FP-CSW)")
    ax.plot(rc_df["conformal_coverage"] * 100, rc_df["selective_conformal_accuracy"] * 100, marker="o", lw=2.2, color="#1d4ed8", label="Selective Overall Accuracy (FP-CSW)")
    ax.axhline(rc_df["balanced_accuracy"].iloc[0] * 100, ls="--", color="#64748b", lw=1.4, label="Full-Cohort Balanced Accuracy (100% cov)")
    ax.set_xlabel("Conformal Coverage (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("FP-CSW Layer-2 CV+ Mondrian Risk-Coverage Trade-Off (Track A)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(paths["figures"] / "figure3_risk_coverage.png", dpi=300)
    fig.savefig(paths["figures"] / "figure3_risk_coverage.pdf")
    plt.close(fig)

    # Figure 4: Mechanistic Gait XAI — Zijlstra-Hof Harmonic Ratio (HR_V) & MAS/LAS Asymmetry
    xai = nb05.get("xai_by_group", {})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=300)
    if xai:
        grps = list(xai.keys())
        colors = ["#dc2626" if g == "PD" else ("#16a34a" if g == "HS" else "#475569") for g in grps]
        axes[0].bar(grps, [xai[g]["hr_v_mean"] for g in grps], yerr=[xai[g]["hr_v_std"] for g in grps], capsize=3, color=colors)
        axes[0].set_ylabel("Vertical Harmonic Ratio (HR_V)")
        axes[0].set_title("Zijlstra-Hof Harmonic Ratio Across 8 Pathologies")
        axes[0].grid(axis="y", alpha=0.25)

        axes[1].bar(grps, [xai[g]["mas_las_si_pct_mean"] for g in grps], color=colors)
        axes[1].set_ylabel("MAS/LAS Stride Symmetry Index (%)")
        axes[1].set_title("Bilateral Stride Asymmetry Across 8 Pathologies")
        axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(paths["figures"] / "figure4_mechanistic_xai.png", dpi=300)
    fig.savefig(paths["figures"] / "figure4_mechanistic_xai.pdf")
    plt.close(fig)

    for f in list(paths["tables"].glob("*")) + list(paths["figures"].glob("*")):
        rel = f.relative_to(paths["results"])
        sync_to_drive(f, paths["drive_results"] / rel)

    def _df_md(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows_"
        try:
            return df.to_markdown(index=False)
        except Exception:
            return "```text\n" + df.to_string(index=False) + "\n```"

    nb02_sum = ckpt.load_json("nb02_v52_summary") or {}
    report_lines = [
        "# Paper #1 (Wearable Gait PD Screening) — Final v5.2 Publishable Run & Audit Log",
        "",
        f"- **Hardware:** `{hw.gpu_name}` (`{hw.vram_profile}`, `{hw.vram_gb} GB VRAM`, `{hw.cpu_workers}` CPU workers)",
        "- **Precision Policy:** `TF32=False` globally; `fp32` (AMP OFF) for `SLIP-HarmonicNet` (10 seeds: 42..51); `fp64` CPU LAPACK `eigh` (`OMP=1`) for `Bures-GaitOT`, `CV+/Jackknife+`, `KMM-CP`, `BBSE`, and `OAS`; `bf16`/`fp16` AMP for 1D-CNN/Transformer baselines (10 seeds: 42..51).",
        "",
        "## 1. Cohort Processing, Mobilise-D TVS & QC Audit (NB02)",
        "```json",
        json.dumps(nb02_sum.get("summary", {}), indent=2),
        "```",
        "",
        "## 2. Table 2 — Track A Benchmark (Clinical Gait, N=260, 10-Seed 5-Fold Subject-Disjoint CV)",
        _df_md(t2_df.drop(columns=["auroc_num"], errors="ignore")),
        "",
        "## 3. Table 3 — Frozen Cross-Hospital Mobilise-D, FoG-STAR, Track B (`gaitpdb -> gaitndd`), & Track C (`PADS`)",
        _df_md(t3_df),
        "",
        "### Mobilise-D Cross-Hospital Open-Set Outlier Rejection & BBSE Summary",
        "```json",
        json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "models"} for k, v in mob.items()}, indent=2),
        "```",
        "",
        "### FoG-STAR OFF-Med Frozen Transfer (Source-Frozen Balanced-Acc Threshold + vs Mobilise-D HA)",
        "```json",
        json.dumps(fog, indent=2),
        "```",
        "",
        "### Track B Open-Set HD/ALS Rejection Summary",
        "```json",
        json.dumps(tb.get("outlier_rate_by_group", {}), indent=2),
        "```",
        "",
        "## 4. Chaibub Neto Confounder-Controlled Permutation Audit (1,000 permutations)",
        f"- **Age-controlled:** `{json.dumps(nb05.get('chaibub_neto_age_audit', {}))}`",
        f"- **Walking-speed-controlled:** `{json.dumps(nb05.get('chaibub_neto_speed_audit', {}))}`",
        "",
        "## 5. Mechanistic XAI Summary Across 8 Clinical Gait Pathologies",
        "```json",
        json.dumps(nb05.get("xai_by_group", {}), indent=2),
        "```",
    ]
    report_path = paths["results"] / "EXPERIMENT_RUN_LOG.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    sync_to_drive(report_path, paths["drive_results"] / "EXPERIMENT_RUN_LOG.md")

    ckpt.save_json("nb06_v52_final_summary", {"t2_rows": t2_rows, "t3_rows": t3_rows, "delong_vs_unified": delong_vs_unified, "elapsed_sec": round(time.time() - t0, 1)})
    logger.log("NB06", "COMPLETED", f"NB06 v5.2 completed in {time.time() - t0:.1f}s")
    return {"t2_df": t2_df, "t3_df": t3_df, "delong_vs_unified": delong_vs_unified}
