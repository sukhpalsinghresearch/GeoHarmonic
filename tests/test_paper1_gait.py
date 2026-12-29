"""Comprehensive unit & numerical verification tests for Paper #1 + FP-CSW (synthetic only)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fpcsw.dgxh100_utils import (
    CheckpointManager,
    configure_deterministic_precision,
    configure_single_thread_blas,
    detect_hardware_profile,
)
from fpcsw.layer1_qc import run_gait_qc_sentinel
from fpcsw.layer2_conformal import (
    compute_bbse_weights,
    compute_kmm_weights,
    cv_plus_conformal_sets,
    evaluate_dual_metrics,
    open_set_mahalanobis_outlier_scores,
)
from fpcsw.layer3_xai_audit import (
    chaibub_neto_permutation_audit,
    compute_mas_las_asymmetry,
    compute_zijlstra_hof_harmonic_ratio,
    gpu_subject_cluster_bootstrap,
)
from papers.paper1_gait.bures_gait_ot import (
    BuresGaitOT,
    MBAIMNet,
    aim_distance,
    aim_log_map,
    build_block_normalized_spd,
    build_multiband_spd_bank,
    bures_log_map,
    bures_monge_map,
    bures_wasserstein_distance,
    so2_procrustes_align_spd,
    trimmed_huber_bures_barycenter,
)
from papers.paper1_gait.cohort_loaders import _map_pads_condition_exact
from papers.paper1_gait.data_audit import (
    assert_zero_subject_overlap,
    convert_dynaport_units,
    enforce_raw_lb_only,
)
from papers.paper1_gait.physics_preprocessing import (
    canonical_anatomical_so3_align,
    extract_fourier_stride_harmonics,
    harmonize_imu_signal,
    preprocess_pads_smartwatch,
    segment_yaw_gated_straight_bouts,
    static_phase_so3_gravity_align,
    van_hees_unit_sphere_calibrate,
)


class TestPaper1GaitSuite(unittest.TestCase):
    def setUp(self) -> None:
        configure_single_thread_blas()
        configure_deterministic_precision(42)

    def test_data_audit_guards(self) -> None:
        # Must reject processed.txt
        with self.assertRaises(ValueError):
            enforce_raw_lb_only(["subj01/raw_data_LB.txt", "subj01/processed.txt"])
        ok = enforce_raw_lb_only(["subj01/raw_data_LB.txt"])
        self.assertEqual(len(ok), 1)

        # Dynaport unit conversion + double-conversion guard
        acc_g = np.tile([1.0, 0.0, 0.0], (50, 1))
        gyro_deg = np.tile([90.0, 0.0, 0.0], (50, 1))
        acc_si, gyro_si = convert_dynaport_units(acc_g, gyro_deg)
        self.assertAlmostEqual(float(np.median(np.linalg.norm(acc_si, axis=1))), 9.80665, places=4)
        self.assertAlmostEqual(float(gyro_si[0, 0]), np.pi / 2.0, places=4)
        with self.assertRaises(ValueError):
            convert_dynaport_units(acc_si, gyro_si)

        # Overlap == 0 enforcement
        res = assert_zero_subject_overlap({"clinical_gait": ["CG_1", "CG_2"], "mobilise_d": ["MD_1", "MD_2"]})
        self.assertEqual(res["overlap"], 0)
        with self.assertRaises(AssertionError):
            assert_zero_subject_overlap({"a": ["S1", "S2"], "b": ["S2", "S3"]})

    def test_physics_preprocessing_and_van_hees_guard(self) -> None:
        # Synthetic 60 Hz walking signal with 5% NaN drops (FoG-STAR scenario)
        fs = 60.0
        t = np.arange(int(12 * fs)) / fs
        acc = np.column_stack(
            [
                9.81 + 1.8 * np.sin(2 * np.pi * 1.9 * t) + 0.4 * np.sin(2 * np.pi * 3.8 * t),
                0.8 * np.cos(2 * np.pi * 1.9 * t),
                0.5 * np.sin(2 * np.pi * 0.95 * t),
            ]
        )
        gyro = np.column_stack([0.08 * np.sin(2 * np.pi * 0.95 * t), 0.2 * np.cos(2 * np.pi * 0.95 * t), 0.1 * np.sin(2 * np.pi * 1.9 * t)])
        acc[50:65, 0] = np.nan

        harm = harmonize_imu_signal(acc, gyro, fs_in_hz=60.0, fs_out_hz=100.0, lpf_hz=20.0)
        self.assertTrue(np.all(np.isfinite(harm["acc"])))
        self.assertTrue(np.all(np.isfinite(harm["jerk"])))
        self.assertGreater(harm["nan_fraction"], 0.0)

        acc_al, gyro_al, R = static_phase_so3_gravity_align(harm["acc"], harm["gyro"])
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=5)

        bouts = segment_yaw_gated_straight_bouts(gyro_al, fs_hz=100.0)
        self.assertGreaterEqual(len(bouts), 1)

        feats = extract_fourier_stride_harmonics(acc_al, gyro_al, fs_hz=100.0)
        self.assertTrue(np.all(np.isfinite(feats["feature_vector"])))
        self.assertGreaterEqual(feats["n_clean_strides"], 5)

        qc = run_gait_qc_sentinel(acc_al, gyro_al, feats["n_clean_strides"], nan_fraction=harm["nan_fraction"])
        self.assertTrue(qc.passed)

        # van Hees MUST refuse Clinical Gait
        with self.assertRaises(ValueError):
            van_hees_unit_sphere_calibrate(acc_al, cohort_name="clinical_gait")

        # PADS 0.5 s trim + l1-trend gravity removal
        pads_out = preprocess_pads_smartwatch(acc_al, gyro_al, fs_hz=100.0, trim_sec=0.5)
        self.assertEqual(len(pads_out["acc"]), len(acc_al) - 100)
        self.assertLess(abs(float(np.mean(pads_out["acc"][:, 0]))), 0.5)

    def test_bures_gait_ot_fp64(self) -> None:
        rng = np.random.default_rng(7)
        Rs_src = []
        y_src = []
        for i in range(40):
            cls = 1 if i < 20 else 0
            scale = 1.6 if cls == 1 else 0.8
            acc = rng.normal(0.0, scale, size=(200, 3))
            jerk = rng.normal(0.0, scale * 1.2, size=(200, 3))
            gyro = rng.normal(0.0, 0.5 + 0.5 * cls, size=(200, 3))
            Rs_src.append(build_block_normalized_spd(acc, jerk, gyro))
            y_src.append(cls)
        Rs_src = np.stack(Rs_src, axis=0)
        y_src = np.array(y_src)

        B1 = trimmed_huber_bures_barycenter(Rs_src[:20], trim_fraction=0.15)
        B2 = trimmed_huber_bures_barycenter(Rs_src[20:], trim_fraction=0.15)
        T = bures_monge_map(B1, B2)
        mapped = T @ B1 @ T.T
        self.assertLess(bures_wasserstein_distance(mapped, B2), 1e-4)

        ot = BuresGaitOT(trim_fraction=0.15, mimic_margin_weight=2.0).fit(
            Rs_src, y_src, is_mimic_mask=(y_src == 0)
        )
        probs = ot.predict_proba(Rs_src, unlabeled_target_transport=True)
        self.assertEqual(probs.shape, (40,))
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_conformal_xai_and_checkpoint_resume(self) -> None:
        rng = np.random.default_rng(123)
        X_tr = rng.normal(0.0, 1.0, size=(60, 8))
        y_tr = (X_tr[:, 0] > 0).astype(int)
        X_te = np.vstack([rng.normal(0.0, 1.0, size=(20, 8)), rng.normal(8.0, 1.0, size=(5, 8))])

        out_scores, out_mask, thr = open_set_mahalanobis_outlier_scores(X_tr, X_te, alpha_outlier=0.05)
        self.assertTrue(np.all(out_mask[-5:]))  # injected open-set outliers must be caught

        w_kmm = compute_kmm_weights(X_tr, X_te[:20])
        self.assertEqual(w_kmm.shape, (60,))
        p_oof = np.clip(1.0 / (1.0 + np.exp(-2.0 * X_tr[:, 0])), 0.01, 0.99)
        p_te = np.clip(1.0 / (1.0 + np.exp(-2.0 * X_te[:, 0])), 0.01, 0.99)
        w_cls, _ = compute_bbse_weights(y_tr, (p_oof >= 0.5).astype(int), (p_te >= 0.5).astype(int))
        w_tot = w_kmm * np.where(y_tr == 1, w_cls[1], w_cls[0])

        cg = cv_plus_conformal_sets(
            p_oof,
            y_tr,
            p_te,
            alpha=0.10,
            sample_weights=w_tot,
            outlier_mask=out_mask,
            outlier_scores=out_scores,
            outlier_threshold=thr,
        )
        metrics = evaluate_dual_metrics(np.concatenate([(X_te[:20, 0] > 0).astype(int), np.zeros(5, dtype=int)]), p_te, conformal_result=cg)
        self.assertIn("overall_accuracy", metrics)
        self.assertIn("selective_conformal_accuracy", metrics)

        perm = chaibub_neto_permutation_audit(y_tr, p_oof, confounder=rng.normal(70, 5, size=60), n_permutations=50)
        self.assertTrue(np.isfinite(perm["p_value"]))

        boot = gpu_subject_cluster_bootstrap(np.arange(60), y_tr, p_oof, n_resamples=100)
        self.assertIn("auroc", boot)

        # CheckpointManager atomic save/resume test
        with tempfile.TemporaryDirectory() as tmp:
            cm = CheckpointManager(Path(tmp) / "local", Path(tmp) / "drive")
            calls = {"n": 0}

            def work():
                calls["n"] += 1
                return {"score": 0.91}

            r1 = cm.run_or_resume("fold_0_seed_42", work)
            r2 = cm.run_or_resume("fold_0_seed_42", work)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(r1, r2)
            self.assertTrue((Path(tmp) / "drive" / "fold_0_seed_42.json").exists())

    def test_torch_slip_harmonic_net_if_available(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed in local Windows Anaconda env (tested on Colab/DGX).")
        from papers.paper1_gait.slip_harmonic_net import train_slip_harmonic_net

        rng = np.random.default_rng(42)
        X = rng.normal(0.0, 1.0, size=(64, 24)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
        conf = rng.normal(0.0, 1.0, size=(64, 2)).astype(np.float32)
        slow = np.ones(64, dtype=bool)
        res = train_slip_harmonic_net(X, y, conf, slow, X_val=X[:16], epochs=3, batch_size=32, show_progress=False)
        self.assertEqual(res["val_probs"].shape, (16,))
        self.assertTrue(np.all(np.isfinite(res["val_probs"])))
        hp = detect_hardware_profile()
        self.assertIn(hp.vram_profile, {"80GB", "40GB", "24GB_L4", "16GB_T4", "DEV_CPU"})

    def test_v6_canonical_so3_and_rotated_jerk(self) -> None:
        fs = 100.0
        t = np.arange(int(12 * fs)) / fs
        # True anatomical gait: V=even(2f0), AP=even(2f0)+braking, ML=odd(1f0)
        f0 = 0.95
        acc_true = np.column_stack([
            9.81 + 2.2 * np.cos(2 * np.pi * 2 * f0 * t) + 0.6 * np.cos(2 * np.pi * 4 * f0 * t),
            1.4 * np.cos(2 * np.pi * 2 * f0 * t + 0.3) + 0.5 * np.cos(2 * np.pi * 4 * f0 * t),
            1.1 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 3 * f0 * t),
        ])
        gyro_true = np.column_stack([
            0.12 * np.sin(2 * np.pi * f0 * t),
            0.25 * np.cos(2 * np.pi * f0 * t),
            0.35 * np.cos(2 * np.pi * 2 * f0 * t),
        ])
        jerk_true = np.gradient(acc_true, 1.0 / fs, axis=0)
        # Apply an arbitrary 3D rotation (including 90-deg horizontal yaw swap + 18-deg tilt!)
        th = np.deg2rad(90.0)
        Rz = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(th), -np.sin(th)], [0.0, np.sin(th), np.cos(th)]])
        ph = np.deg2rad(18.0)
        Rx = np.array([[np.cos(ph), -np.sin(ph), 0.0], [np.sin(ph), np.cos(ph), 0.0], [0.0, 0.0, 1.0]])
        R_rand = Rz @ Rx
        acc_rot = acc_true @ R_rand.T
        gyro_rot = gyro_true @ R_rand.T
        jerk_rot = jerk_true @ R_rand.T

        acc_al, gyro_al, jerk_al, R = canonical_anatomical_so3_align(acc_rot, gyro_rot, jerk_rot, fs_hz=fs)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
        self.assertLess(float(np.max(np.abs(acc_al - acc_rot @ R.T))), 1e-10)
        self.assertLess(float(np.max(np.abs(gyro_al - gyro_rot @ R.T))), 1e-10)
        self.assertLess(float(np.max(np.abs(jerk_al - jerk_rot @ R.T))), 1e-10)
        # Vertical gravity must sit strictly on axis 0
        self.assertGreater(float(np.mean(acc_al[:, 0])), 9.5)
        self.assertLess(abs(float(np.mean(acc_al[:, 1]))), 0.2)
        self.assertLess(abs(float(np.mean(acc_al[:, 2]))), 0.2)

    def test_v6_bures_isometry_aim_gl_invariance_and_so2_procrustes(self) -> None:
        rng = np.random.default_rng(2026)
        # Non-commuting random 9x9 SPD matrices
        A = rng.normal(0.0, 1.0, size=(9, 9))
        B = rng.normal(0.0, 1.0, size=(9, 9))
        R1 = A @ A.T + 0.5 * np.eye(9)
        R2 = B @ B.T + 0.5 * np.eye(9)

        # 1. Exact Bures-Wasserstein tangent isometry
        d_bw = bures_wasserstein_distance(R1, R2)
        phi = bures_log_map(R1, R2)
        self.assertAlmostEqual(float(np.linalg.norm(phi)), d_bw, places=8)

        # 2. Exact GL(d) invariance of AIM distance & tangent isometry
        G = rng.normal(0.0, 1.0, size=(9, 9)) + 2.0 * np.eye(9)
        d_aim_1 = aim_distance(R1, R2)
        d_aim_2 = aim_distance(G @ R1 @ G.T, G @ R2 @ G.T)
        self.assertAlmostEqual(d_aim_1, d_aim_2, places=7)
        self.assertAlmostEqual(float(np.linalg.norm(aim_log_map(R1, R2))), d_aim_1, places=8)

        # 3. Exact recovery of a synthetic 90-deg horizontal yaw swap via SO(2)-Procrustes!
        th = np.pi / 2.0
        R3 = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(th), -np.sin(th)], [0.0, np.sin(th), np.cos(th)]])
        Q_true = np.kron(np.eye(3), R3)
        R_swapped = Q_true @ R1 @ Q_true.T
        for metric in ("bures", "aim"):
            Q_est, _, _ = so2_procrustes_align_spd(R_swapped, R1, metric=metric)
            R_rec = Q_est @ R_swapped @ Q_est.T
            dist_fn = bures_wasserstein_distance if metric == "bures" else aim_distance
            self.assertLess(dist_fn(R_rec, R1), 1e-4)

        # 4. Multi-Band SPD bank + MBAIMNet end-to-end fit/predict (Zero-Shot, U-RPA, HRA)
        Rs_b, Rs_4, Rs_l, Es, ys = [], [], [], [], []
        for i in range(24):
            cls = 1 if i < 12 else 0
            acc = rng.normal(0.0, 1.5 if cls else 0.9, size=(500, 3))
            jerk = np.gradient(acc, 0.01, axis=0)
            gyro = rng.normal(0.0, 0.6 if cls else 0.3, size=(500, 3))
            bank = build_multiband_spd_bank(acc, jerk, gyro, fs_hz=100.0)
            Rs_b.append(bank["spd_broad"])
            Rs_4.append(bank["spd_bands"])
            Rs_l.append(bank["spd_lag"])
            Es.append(bank["energy_vec"])
            ys.append(cls)
        Rs_b, Rs_4, Rs_l, Es, ys = np.stack(Rs_b), np.stack(Rs_4), np.stack(Rs_l), np.stack(Es), np.array(ys)
        chs = [Rs_b, Rs_4[:, 0], Rs_4[:, 1], Rs_4[:, 2], Rs_4[:, 3], Rs_l]
        mb = MBAIMNet().fit(chs, ys, extra_feats=Es, hc_mask=(ys == 0))
        for mode in ("zero_shot", "unsupervised", "hra"):
            p = mb.predict_proba(
                chs, extra_feats=Es, mode=mode,
                anchor_channels=[c[ys == 0] for c in chs] if mode == "hra" else None,
            )
            self.assertEqual(p.shape, (24,))
            self.assertTrue(np.all(np.isfinite(p)))

    def test_v6_pads_exact_labels_and_cv_plus_zero_self_leakage(self) -> None:
        # Exact PADS condition mapping: Atypical Parkinsonism MUST map to DD (0), NEVER PD (1)!
        self.assertEqual(_map_pads_condition_exact("Parkinson's"), ("PD", 1))
        self.assertEqual(_map_pads_condition_exact("Atypical Parkinsonism"), ("DD", 0))
        self.assertEqual(_map_pads_condition_exact("Essential Tremor"), ("DD", 0))
        self.assertEqual(_map_pads_condition_exact("Healthy"), ("HC", 0))

        # True fold-disjoint CV+ (exclude_self=True + cal_fold_ids) must run cleanly with (N, N) matrix
        rng = np.random.default_rng(99)
        n = 40
        y = np.array([1] * 20 + [0] * 20)
        p_oof = np.clip(np.where(y == 1, rng.uniform(0.6, 0.95, n), rng.uniform(0.05, 0.4, n)), 0.01, 0.99)
        fold_ids = np.arange(n) % 5
        cal_mat = np.tile(p_oof[None, :], (n, 1))
        cg = cv_plus_conformal_sets(
            p_oof, y, cal_mat, alpha=0.15, mondrian=True, exclude_self=True, cal_fold_ids=fold_ids
        )
        self.assertEqual(cg.prediction_sets.shape, (n, 2))
        self.assertGreater(float(np.mean(~cg.abstain_mask)), 0.2)

    def test_v6_figures_smoke_render(self) -> None:
        from papers.paper1_gait.figures_v6 import (
            make_figure2_track_a_nature,
            make_figure3_cross_hospital_nature,
            make_figure4_conformal_nature,
            make_figure5_mechanistic_xai_nature,
            write_drawio_architecture_figure1,
        )

        import pandas as pd

        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            f1 = write_drawio_architecture_figure1(out_dir / "figure1_v6_architecture.drawio")
            self.assertTrue(f1.exists() and f1.stat().st_size > 1000)

            y_a = np.array([1] * 24 + [0] * 100)
            pk_a = np.array(["PD"] * 24 + ["HS"] * 50 + ["RIL"] * 25 + ["CVA"] * 25)
            p_geo = np.clip(np.where(y_a == 1, rng.uniform(0.55, 0.95, len(y_a)), rng.uniform(0.05, 0.45, len(y_a))), 0.01, 0.99)
            p_base = np.clip(np.where(y_a == 1, rng.uniform(0.4, 0.85, len(y_a)), rng.uniform(0.15, 0.6, len(y_a))), 0.01, 0.99)
            t2_rich = [
                {
                    "model_key": m,
                    "auroc_pt": 0.84 - 0.04 * i, "auroc_lo": 0.76 - 0.04 * i, "auroc_hi": 0.91 - 0.04 * i,
                    "mimic_auroc_pt": 0.82 - 0.04 * i, "mimic_auroc_lo": 0.72 - 0.04 * i, "mimic_auroc_hi": 0.90 - 0.04 * i,
                    "ril_auroc_pt": 0.79 - 0.04 * i, "ril_auroc_lo": 0.68 - 0.04 * i, "ril_auroc_hi": 0.88 - 0.04 * i,
                }
                for i, m in enumerate(["geoharmonic_v6", "mb_aimnet", "so3_sw_hnet", "bures_gait_ot_v6", "inceptiontime1d", "mspa_net", "seven_feat_lgbm", "speed_only_logreg"])
            ]
            agg_preds = {
                "geoharmonic_v6": {"y_true": y_a, "probs": p_geo, "pkey": pk_a},
                "mb_aimnet": {"y_true": y_a, "probs": p_base, "pkey": pk_a},
                "inceptiontime1d": {"y_true": y_a, "probs": p_base, "pkey": pk_a},
            }
            chaibub = {
                "geoharmonic_v6": {"speed": {"observed_auroc": 0.84, "null_mean": 0.50, "p_value": 0.002, "null_samples": rng.normal(0.50, 0.05, 200).tolist()}},
                "inceptiontime1d": {"speed": {"observed_auroc": 0.72, "null_mean": 0.51, "p_value": 0.015, "null_samples": rng.normal(0.51, 0.05, 200).tolist()}},
            }
            f2_png, f2_pdf = make_figure2_track_a_nature(t2_rich, agg_preds, chaibub, out_dir / "fig2")
            self.assertTrue(f2_png.exists() and f2_pdf.exists())

            mob_results = {
                k: {
                    "models": {
                        "inceptiontime1d": {"auroc": 0.61 - 0.03 * i},
                        "bures_zs": {"auroc": 0.64 - 0.03 * i},
                        "bures_no_procrustes": {"auroc": 0.62 - 0.03 * i},
                        "bures_so2_urpa": {"auroc": 0.71 - 0.03 * i},
                        "geoharmonic_urpa": {"auroc": 0.76 - 0.03 * i},
                        "geoharmonic_hra": {"auroc": 0.82 - 0.03 * i},
                    }
                }
                for i, k in enumerate(["lab", "fl_gt10s", "fl_lt10s"])
            }
            f3_png, f3_pdf = make_figure3_cross_hospital_nature(
                rng.normal(0, 1, (30, 12)), rng.normal(3, 1, (30, 12)), rng.normal(0.2, 1, (30, 12)),
                mob_results,
                {"ood_auroc": 0.79, "per_group": {g: {"rate": 0.1 + 0.1 * i, "wilson_lo": 0.02 + 0.05 * i, "wilson_hi": 0.25 + 0.1 * i, "k": i + 1, "n": 18, "fisher_p_vs_ref": 0.15} for i, g in enumerate(["HA", "PD", "MS", "COPD", "CHF", "PFF"])}},
                [{"label": "Track B Frozen", "auroc": 0.81, "ci_lo": 0.71, "ci_hi": 0.90, "is_ours": True}, {"label": "Track C BOSS", "auroc": 0.75, "ci_lo": 0.70, "ci_hi": 0.80, "is_ours": False}],
                out_dir / "fig3",
            )
            self.assertTrue(f3_png.exists() and f3_pdf.exists())

            rc = [{
                "alpha": a, "conformal_coverage": 0.4 + 1.5 * a, "n_accepted": int(100 + 200 * a),
                "selective_conformal_accuracy": 0.94 - 0.3 * a, "selective_balanced_accuracy": 0.85 - 0.2 * a,
                "selective_acc_ci_lo": 0.88 - 0.3 * a, "selective_acc_ci_hi": 0.98 - 0.2 * a,
                "balanced_accuracy": 0.78, "overall_accuracy": 0.82,
                "n_pd_accepted": int(8 + 40 * a), "n_pos": 24, "selective_ppv": 0.72 - 0.2 * a,
            } for a in (0.05, 0.10, 0.15, 0.20, 0.25)]
            f4_png, f4_pdf = make_figure4_conformal_nature(
                rc, rc, rc, rc,
                {"PD": {"correct_singleton": 15, "error_singleton": 3, "ambiguous": 4, "ood": 2}, "HS": {"correct_singleton": 45, "error_singleton": 2, "ambiguous": 3, "ood": 0}, "RIL": {"correct_singleton": 16, "error_singleton": 2, "ambiguous": 4, "ood": 2}},
                out_dir / "fig4",
            )
            self.assertTrue(f4_png.exists() and f4_pdf.exists())

            cg_df = pd.DataFrame({
                "sid": [f"S{i}" for i in range(90)],
                "pkey": ["PD"] * 30 + ["HS"] * 30 + ["RIL"] * 30,
                "hr_v": np.concatenate([rng.normal(1.8, 0.3, 30), rng.normal(2.5, 0.3, 30), rng.normal(2.0, 0.3, 30)]),
                "mas_las_si_pct": np.concatenate([rng.normal(6.5, 2.0, 30), rng.normal(2.1, 0.9, 30), rng.normal(8.2, 2.5, 30)]),
            })
            pads_psd = {
                "HC_mean": np.array([0.1, 0.2, 0.15, 0.05]), "HC_se": np.array([0.02] * 4),
                "PD_mean": np.array([0.3, 0.5, 0.35, 0.12]), "PD_se": np.array([0.03] * 4),
                "DD_mean": np.array([0.2, 0.3, 0.45, 0.18]), "DD_se": np.array([0.03] * 4),
            }
            f5_png, f5_pdf = make_figure5_mechanistic_xai_nature(cg_df, rng.normal(0.0, 0.3, (9, 9)), pads_psd, out_dir / "fig5")
            self.assertTrue(f5_png.exists() and f5_pdf.exists())


if __name__ == "__main__":
    unittest.main()
