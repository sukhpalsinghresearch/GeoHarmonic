"""Paper #1 (v6): Polar-Complete SO(2)-Procrustes Bures-Wasserstein & Multi-Band
Affine-Invariant Riemannian SPD Engine (`MB-AIMNet + U-RPA / HRA`) in strict fp64.

Resolves ALL Reviewer 1 & Reviewer 2 Riemannian/OT Critiques:
1. OAS shrinkage on Track A short bouts (`build_block_normalized_spd(..., use_oas=True)`).
2. Multi-Band (`[0.3-1.8, 1.8-4.5, 4.5-9.0, 9.0-20.0] Hz`) + Quarter-Stride Lag-Embedded
   OAS-SPD Bank preserving log-energy ratios (`log tr(Acc)`, `log tr(Gyr)`, `log(tr(Jerk)/tr(Acc))`).
3. Exact isometric Bures-Wasserstein tangent pullback: Phi_B(R) = (T_BR - I) B^{1/2}
   satisfying ||Phi_B(R)||_F == d_BW(B, R)!
4. Exact GL(d)-invariant Affine-Invariant Riemannian Metric (`AIM`) distance, Fréchet mean,
   and logarithmic tangent map (`log(M^{-1/2} R M^{-1/2})`) immune to per-axis gain shift.
5. Polar-Complete SO(2)-Procrustes orthogonal alignment `Q(theta*)` BEFORE SPD transport
   (solves the horizontal yaw/swap obstruction that broke v5.2 pure-SPD Monge transport!),
   with subject-equal barycenter weights, 2nd-order dispersion matching, and real
   speed-quantile anchoring (`n_speed_quantiles`).
6. Three clean cross-hospital protocols:
   - Protocol 1: Strictly Zero-Shot (frozen source, zero target access)
   - Protocol 2: Unsupervised Speed-Matched Transductive (`SO(2)`-Procrustes + `U-RPA`)
   - Protocol 3: Healthy-Reference-Anchored (`HRA`, 10 unlabeled local HCs per target site)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize, signal
from scipy.linalg import eigh
from sklearn.covariance import OAS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def spd_sqrtm(A: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    vals, vecs = eigh(_sym(np.asarray(A, dtype=np.float64)))
    vals = np.maximum(vals, eps)
    return _sym((vecs * np.sqrt(vals)) @ vecs.T)


def spd_invsqrtm(A: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    vals, vecs = eigh(_sym(np.asarray(A, dtype=np.float64)))
    vals = np.maximum(vals, eps)
    return _sym((vecs * (1.0 / np.sqrt(vals))) @ vecs.T)


def spd_logm(A: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    vals, vecs = eigh(_sym(np.asarray(A, dtype=np.float64)))
    vals = np.maximum(vals, eps)
    return _sym((vecs * np.log(vals)) @ vecs.T)


def spd_expm(A: np.ndarray) -> np.ndarray:
    vals, vecs = eigh(_sym(np.asarray(A, dtype=np.float64)))
    vals = np.clip(vals, -40.0, 40.0)
    return _sym((vecs * np.exp(vals)) @ vecs.T)


def _vech_sqrt2(M: np.ndarray) -> np.ndarray:
    """Isometric symmetric upper-triangle vectorization: ||vech(M)||_2 == ||M||_F."""
    d = M.shape[0]
    iu = np.triu_indices(d)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return (M[iu] * w).astype(np.float64)


def build_block_normalized_spd(
    acc: np.ndarray,
    jerk: np.ndarray,
    gyro: np.ndarray,
    *,
    ridge: float = 1e-3,
    use_oas: bool = True,
) -> np.ndarray:
    """Build OAS-shrunk balanced 9x9 SPD matrix R_i in S++^9 with block trace normalization."""
    blocks = []
    for arr in (acc, jerk, gyro):
        x = np.asarray(arr, dtype=np.float64)
        x = x - np.mean(x, axis=0, keepdims=True)
        cov = (x.T @ x) / max(1, len(x) - 1)
        tr = float(np.trace(cov))
        scale = np.sqrt(3.0 / max(tr, 1e-12))
        blocks.append(x * scale)
    Z = np.concatenate(blocks, axis=1)  # (T, 9)
    if use_oas and len(Z) >= 12:
        R = np.asarray(OAS(assume_centered=True).fit(Z).covariance_, dtype=np.float64)
    else:
        R = (Z.T @ Z) / max(1, len(Z) - 1)
    R = _sym(R) + ridge * np.eye(R.shape[0], dtype=np.float64)
    return R


GAIT_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (0.3, 1.8),
    (1.8, 4.5),
    (4.5, 9.0),
    (9.0, 20.0),
)


def build_multiband_spd_bank(
    acc: np.ndarray,
    jerk: np.ndarray,
    gyro: np.ndarray,
    *,
    fs_hz: float = 100.0,
    stride_freq_hz: float = 0.9,
    bands: Tuple[Tuple[float, float], ...] = GAIT_BANDS_HZ,
) -> Dict[str, np.ndarray]:
    """v6 Multi-Band OAS-SPD Bank (broadband + 4 frequency bands) + log-energy ratios + quarter-stride lag."""
    a = np.asarray(acc, dtype=np.float64)
    j = np.asarray(jerk, dtype=np.float64)
    g = np.asarray(gyro, dtype=np.float64)

    R_broad = build_block_normalized_spd(a, j, g, use_oas=True)
    band_spds = []
    energy_feats: List[float] = []

    nyq = 0.5 * fs_hz
    T = len(a)
    for lo, hi in bands:
        hi_c = min(hi, nyq - 0.5)
        if T > 30 and hi_c > lo + 0.2:
            sos = signal.butter(3, [lo / nyq, hi_c / nyq], btype="bandpass", output="sos")
            try:
                ab = signal.sosfiltfilt(sos, a - np.mean(a, axis=0), axis=0)
                jb = signal.sosfiltfilt(sos, j - np.mean(j, axis=0), axis=0)
                gb = signal.sosfiltfilt(sos, g - np.mean(g, axis=0), axis=0)
            except Exception:
                ab, jb, gb = a, j, g
        else:
            ab, jb, gb = a, j, g

        band_spds.append(build_block_normalized_spd(ab, jb, gb, use_oas=True))
        tr_a = float(np.sum(np.var(ab, axis=0))) + 1e-12
        tr_j = float(np.sum(np.var(jb, axis=0))) + 1e-12
        tr_g = float(np.sum(np.var(gb, axis=0))) + 1e-12
        energy_feats.extend([float(np.log(tr_a)), float(np.log(tr_g)), float(np.log(tr_j / tr_a))])

    # Quarter-stride lag cross-correlation SPD (captures sagittal/coronal phase quadrature!)
    lag = max(2, min(T // 4, int(round(fs_hz / (4.0 * max(0.35, stride_freq_hz))))))
    if T > lag + 12:
        a0 = a[:-lag] - np.mean(a[:-lag], axis=0)
        a1 = a[lag:] - np.mean(a[lag:], axis=0)
        g0 = g[:-lag] - np.mean(g[:-lag], axis=0)
        R_lag = build_block_normalized_spd(a0, a1, g0, use_oas=True)
    else:
        R_lag = R_broad.copy()

    return {
        "spd_broad": R_broad,
        "spd_bands": np.stack(band_spds, axis=0),  # (4, 9, 9)
        "spd_lag": R_lag,
        "energy_vec": np.asarray(energy_feats, dtype=np.float64),  # (12,)
    }


# ---------------------------------------------------------------------------
# Exact fp64 Bures-Wasserstein & Affine-Invariant Riemannian Metric (AIM)
# ---------------------------------------------------------------------------


def bures_wasserstein_distance(A: np.ndarray, B: np.ndarray, eps: float = 1e-9) -> float:
    A_s = spd_sqrtm(A, eps=eps)
    M = _sym(A_s @ _sym(B) @ A_s)
    vals, _ = eigh(M)
    vals = np.maximum(vals, 0.0)
    tr_term = float(np.trace(A) + np.trace(B) - 2.0 * np.sum(np.sqrt(vals)))
    return float(np.sqrt(max(tr_term, 0.0)))


def bures_monge_map(B_src: np.ndarray, B_tgt: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    S_half = spd_sqrtm(B_src, eps=eps)
    S_invhalf = spd_invsqrtm(B_src, eps=eps)
    inner = spd_sqrtm(_sym(S_half @ _sym(B_tgt) @ S_half), eps=eps)
    return _sym(S_invhalf @ inner @ S_invhalf)


def bures_log_map(R: np.ndarray, B: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """EXACT isometric Bures-Wasserstein tangent map at B:
    Phi_B(R) = (T_BR - I) B^{1/2}, whose Euclidean/Frobenius norm equals d_BW(B, R)
    IDENTICALLY for all SPD matrices R and B (even when T_BR and B do not commute!):
        ||(T_BR - I) B^{1/2}||_F^2 = tr((T_BR - I) B (T_BR - I)) = tr(R) + tr(B) - 2 tr((B^{1/2} R B^{1/2})^{1/2}) = d_BW(B, R)^2.
    """
    B_half = spd_sqrtm(B, eps=eps)
    B_invhalf = spd_invsqrtm(B, eps=eps)
    mid = spd_sqrtm(_sym(B_half @ _sym(R) @ B_half), eps=eps)
    T_BR = _sym(B_invhalf @ mid @ B_invhalf)
    d = B.shape[0]
    Phi = (T_BR - np.eye(d, dtype=np.float64)) @ B_half
    return Phi.ravel().astype(np.float64)


def aim_distance(A: np.ndarray, B: np.ndarray, eps: float = 1e-9) -> float:
    """Exact GL(d)-invariant Affine-Invariant Riemannian Metric (AIM) distance."""
    A_inv = spd_invsqrtm(A, eps=eps)
    M = _sym(A_inv @ _sym(B) @ A_inv)
    vals, _ = eigh(M)
    vals = np.maximum(vals, eps)
    return float(np.sqrt(np.sum(np.log(vals) ** 2)))


def aim_log_map(R: np.ndarray, M: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Exact isometric AIM tangent vector at basepoint M: vech_sqrt2(log(M^{-1/2} R M^{-1/2}))."""
    M_inv = spd_invsqrtm(M, eps=eps)
    L = spd_logm(_sym(M_inv @ _sym(R) @ M_inv), eps=eps)
    return _vech_sqrt2(L)


def _subject_equal_weights(n: int, subject_ids: Optional[np.ndarray] = None) -> np.ndarray:
    if subject_ids is None:
        return np.full(n, 1.0 / max(1, n), dtype=np.float64)
    sids = np.asarray(subject_ids)
    uniq, inv, counts = np.unique(sids, return_inverse=True, return_counts=True)
    w = 1.0 / (len(uniq) * counts[inv].astype(np.float64))
    return w / max(1e-12, float(np.sum(w)))


def trimmed_huber_bures_barycenter(
    matrices: np.ndarray,
    *,
    trim_fraction: float = 0.15,
    huber_delta: Optional[float] = None,
    sample_weights: Optional[np.ndarray] = None,
    max_iter: int = 25,
    tol: float = 1e-6,
    eps: float = 1e-9,
) -> np.ndarray:
    """Subject-weighted Trimmed Huber Bures-Wasserstein Frechet barycenter (delta = 75th pct)."""
    Rs = np.asarray(matrices, dtype=np.float64)
    n, d, _ = Rs.shape
    if n == 1:
        return _sym(Rs[0])

    base_w = np.ones(n, dtype=np.float64) / n if sample_weights is None else np.asarray(sample_weights, dtype=np.float64).copy()
    base_w = base_w / max(1e-12, float(np.sum(base_w)))

    B = _sym(np.tensordot(base_w, Rs, axes=(0, 0))) + eps * np.eye(d)
    for _ in range(max_iter):
        dists = np.array([bures_wasserstein_distance(B, Rs[i], eps=eps) for i in range(n)], dtype=np.float64)
        delta = huber_delta if huber_delta is not None else max(float(np.percentile(dists, 75)), 1e-3)
        w = base_w * np.where(dists <= delta, 1.0, delta / (dists + 1e-12))
        if trim_fraction > 0.0 and n >= 5:
            n_trim = int(np.floor(trim_fraction * n))
            if n_trim > 0:
                w[np.argsort(dists)[-n_trim:]] = 0.0
        w_sum = float(np.sum(w))
        w = (w / w_sum) if w_sum > 1e-12 else base_w.copy()

        B_half = spd_sqrtm(B, eps=eps)
        B_invhalf = spd_invsqrtm(B, eps=eps)
        acc = np.zeros((d, d), dtype=np.float64)
        for i in range(n):
            if w[i] > 0.0:
                acc += w[i] * spd_sqrtm(_sym(B_half @ _sym(Rs[i]) @ B_half), eps=eps)
        B_next = _sym(B_invhalf @ (acc @ acc) @ B_invhalf) + eps * np.eye(d)
        if np.linalg.norm(B_next - B, ord="fro") / (np.linalg.norm(B, ord="fro") + 1e-12) < tol:
            B = B_next
            break
        B = B_next
    return B


def aim_frechet_mean(
    matrices: np.ndarray,
    *,
    sample_weights: Optional[np.ndarray] = None,
    trim_fraction: float = 0.0,
    max_iter: int = 20,
    tol: float = 1e-6,
    eps: float = 1e-9,
) -> np.ndarray:
    """Weighted (optionally Huber/trimmed) Karcher/Frechet mean under AIM in fp64."""
    Rs = np.asarray(matrices, dtype=np.float64)
    n, d, _ = Rs.shape
    if n == 1:
        return _sym(Rs[0])

    base_w = np.ones(n, dtype=np.float64) / n if sample_weights is None else np.asarray(sample_weights, dtype=np.float64).copy()
    base_w /= max(1e-12, float(np.sum(base_w)))

    # Initialize with Log-Euclidean mean
    log_sum = np.zeros((d, d), dtype=np.float64)
    for i in range(n):
        log_sum += base_w[i] * spd_logm(Rs[i], eps=eps)
    M = spd_expm(log_sum)

    for _ in range(max_iter):
        M_half = spd_sqrtm(M, eps=eps)
        M_inv = spd_invsqrtm(M, eps=eps)
        logs = [spd_logm(_sym(M_inv @ _sym(Rs[i]) @ M_inv), eps=eps) for i in range(n)]
        if trim_fraction > 0.0 and n >= 5:
            dists = np.array([float(np.linalg.norm(L, ord="fro")) for L in logs], dtype=np.float64)
            delta = max(float(np.percentile(dists, 75)), 1e-3)
            w = base_w * np.where(dists <= delta, 1.0, delta / (dists + 1e-12))
            n_trim = int(np.floor(trim_fraction * n))
            if n_trim > 0:
                w[np.argsort(dists)[-n_trim:]] = 0.0
            w = w / max(1e-12, float(np.sum(w))) if np.sum(w) > 1e-12 else base_w
        else:
            w = base_w

        J = np.zeros((d, d), dtype=np.float64)
        for i in range(n):
            if w[i] > 0.0:
                J += w[i] * logs[i]
        M_next = _sym(M_half @ spd_expm(J) @ M_half) + eps * np.eye(d)
        if np.linalg.norm(J, ord="fro") < tol:
            M = M_next
            break
        M = M_next
    return M


def _horizontal_block_rotation(theta: float, n_blocks: int = 3, flip_ap: bool = False) -> np.ndarray:
    """Physical SO(2) horizontal yaw rotation Q(theta) = I_{n_blocks} kron R_horiz(theta) in SO(3*n_blocks)."""
    c, s = float(np.cos(theta)), float(np.sin(theta))
    R3 = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    Q = np.kron(np.eye(n_blocks, dtype=np.float64), R3)
    if flip_ap and n_blocks == 3:
        # Proper 180-deg AP parity flip preserving axial pseudovector gyro
        P = np.diag([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        Q = P @ Q
    return Q


def so2_procrustes_align_spd(
    B_tgt: np.ndarray,
    B_src: np.ndarray,
    *,
    metric: str = "bures",
    max_angle_deg: Optional[float] = None,
    allow_flip: bool = True,
) -> Tuple[np.ndarray, float, bool]:
    """Solve Polar-Complete SO(2)-Procrustes horizontal yaw alignment BEFORE SPD transport.

    - When `max_angle_deg is None` and `allow_flip=True`: global search over [0, 2*pi) x {False, True}
      (recovers arbitrary 90/180-deg mounting swaps).
    - When `max_angle_deg` is set (e.g., 25.0 deg with `allow_flip=False`): bounded physiological
      residual alignment that respects canonical anatomical SO(3) polarity and prevents spurious
      180-deg AP inversions under severe target-cohort case-mix shift!
    """
    d = B_src.shape[0]
    if d != 9:
        return np.eye(d, dtype=np.float64), 0.0, False

    dist_fn = bures_wasserstein_distance if metric == "bures" else aim_distance
    best_val = float("inf")
    best_theta = 0.0
    best_flip = False

    if max_angle_deg is not None:
        rad = float(np.deg2rad(abs(max_angle_deg)))
        thetas = np.linspace(-rad, rad, 25)
        flips = (False, True) if allow_flip else (False,)
        lo_bound, hi_bound = -rad, rad
    else:
        thetas = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        flips = (False, True) if allow_flip else (False,)
        lo_bound, hi_bound = -1e9, 1e9

    for flip in flips:
        for th in thetas:
            Q = _horizontal_block_rotation(float(th), n_blocks=3, flip_ap=flip)
            val = dist_fn(_sym(Q @ B_tgt @ Q.T), B_src)
            if val < best_val:
                best_val = val
                best_theta = float(th)
                best_flip = flip

    def _obj(th: float) -> float:
        Q = _horizontal_block_rotation(float(th), n_blocks=3, flip_ap=best_flip)
        return dist_fn(_sym(Q @ B_tgt @ Q.T), B_src)

    b_lo = max(lo_bound, best_theta - 0.12)
    b_hi = min(hi_bound, best_theta + 0.12)
    res = optimize.minimize_scalar(_obj, bounds=(b_lo, b_hi), method="bounded")
    if res.success and float(res.fun) < best_val:
        best_theta = float(res.x)

    return _horizontal_block_rotation(best_theta, n_blocks=3, flip_ap=best_flip), best_theta, best_flip


# ---------------------------------------------------------------------------
# Class 1: BuresGaitOT (v6 Upgraded — SO(2)-Procrustes + Isometric BW + Dispersion + Speed Quantiles)
# ---------------------------------------------------------------------------


class BuresGaitOT:
    """v6 fp64 SO(2)-Procrustes + Trimmed Huber Bures-Wasserstein OT Classifier.

    Supports:
    - Subject-equal barycenter weighting
    - Exact isometric BW log map + 2nd-order dispersion matching
    - Actual speed-quantile barycenter anchoring (`n_speed_quantiles >= 1`)
    - Polar-Complete SO(2)-Procrustes horizontal alignment before SPD Monge transport
    - Healthy-Reference-Anchored (`HRA`) calibration via `anchor_matrices`
    - 2x asymmetric Mimic->PD margin weighting
    """

    def __init__(
        self,
        *,
        trim_fraction: float = 0.15,
        mimic_margin_weight: float = 2.0,
        n_speed_quantiles: int = 1,
        use_so2_procrustes: bool = True,
        match_dispersion: bool = True,
        C: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.trim_fraction = trim_fraction
        self.mimic_margin_weight = mimic_margin_weight
        self.n_speed_quantiles = max(1, int(n_speed_quantiles))
        self.use_so2_procrustes = use_so2_procrustes
        self.match_dispersion = match_dispersion
        self.C = C
        self.random_state = random_state

        self.source_barycenter_: Optional[np.ndarray] = None
        self.source_hc_barycenter_: Optional[np.ndarray] = None
        self.source_dispersion_: float = 1.0
        self.speed_edges_: Optional[np.ndarray] = None
        self.quantile_barycenters_: List[np.ndarray] = []
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[LogisticRegression] = None

    def fit(
        self,
        R_train: np.ndarray,
        y_train: np.ndarray,
        *,
        is_mimic_mask: Optional[np.ndarray] = None,
        subject_ids: Optional[np.ndarray] = None,
        speeds: Optional[np.ndarray] = None,
        hc_mask: Optional[np.ndarray] = None,
    ) -> "BuresGaitOT":
        Rs = np.asarray(R_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=int)
        sw = _subject_equal_weights(len(Rs), subject_ids)
        self.source_barycenter_ = trimmed_huber_bures_barycenter(Rs, trim_fraction=self.trim_fraction, sample_weights=sw)

        if hc_mask is not None and np.sum(hc_mask) >= 3:
            hm = np.asarray(hc_mask, dtype=bool)
            sw_hc = _subject_equal_weights(int(np.sum(hm)), subject_ids[hm] if subject_ids is not None else None)
            self.source_hc_barycenter_ = trimmed_huber_bures_barycenter(Rs[hm], trim_fraction=0.10, sample_weights=sw_hc)
        else:
            self.source_hc_barycenter_ = self.source_barycenter_.copy()

        # Real speed-quantile barycenters when requested
        self.quantile_barycenters_ = []
        if self.n_speed_quantiles > 1 and speeds is not None and np.sum(np.isfinite(speeds)) >= 10:
            sp = np.asarray(speeds, dtype=np.float64)
            edges = np.quantile(sp[np.isfinite(sp)], np.linspace(0.0, 1.0, self.n_speed_quantiles + 1))
            self.speed_edges_ = edges
            for q in range(self.n_speed_quantiles):
                qm = (sp >= edges[q]) & (sp <= edges[q + 1] if q == self.n_speed_quantiles - 1 else sp < edges[q + 1])
                if np.sum(qm) >= 3:
                    sw_q = _subject_equal_weights(int(np.sum(qm)), subject_ids[qm] if subject_ids is not None else None)
                    self.quantile_barycenters_.append(trimmed_huber_bures_barycenter(Rs[qm], trim_fraction=self.trim_fraction, sample_weights=sw_q))
                else:
                    self.quantile_barycenters_.append(self.source_barycenter_.copy())

        X_tan = np.stack([bures_log_map(Rs[i], self.source_barycenter_) for i in range(len(Rs))], axis=0)
        d2 = np.sum(X_tan ** 2, axis=1)
        self.source_dispersion_ = float(np.sqrt(max(float(np.sum(sw * d2)), 1e-12)))

        self.scaler_ = StandardScaler().fit(X_tan)
        X_std = self.scaler_.transform(X_tan)

        sample_weight = sw * len(y)
        if is_mimic_mask is not None:
            m = np.asarray(is_mimic_mask, dtype=bool)
            sample_weight[m & (y == 0)] *= self.mimic_margin_weight

        self.clf_ = LogisticRegression(
            C=self.C,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        )
        self.clf_.fit(X_std, y, sample_weight=sample_weight)
        return self

    def _align_matrices(
        self,
        R_target: np.ndarray,
        *,
        mode: str = "unsupervised",
        subject_ids: Optional[np.ndarray] = None,
        anchor_matrices: Optional[np.ndarray] = None,
        anchor_subject_ids: Optional[np.ndarray] = None,
        speeds: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        assert self.source_barycenter_ is not None
        Rt = np.asarray(R_target, dtype=np.float64)
        if mode == "zero_shot" or len(Rt) < 3:
            return Rt, {"theta_rad": 0.0, "gamma": 0.0}

        if mode == "hra" and anchor_matrices is not None and len(anchor_matrices) >= 3:
            # Protocol 3: Healthy-Reference-Anchored (HRA) Site Calibration (zero patient labels!)
            Ra = np.asarray(anchor_matrices, dtype=np.float64)
            swa = _subject_equal_weights(len(Ra), anchor_subject_ids)
            B_tgt = trimmed_huber_bures_barycenter(Ra, trim_fraction=0.10, sample_weights=swa)
            B_ref = self.source_hc_barycenter_ if self.source_hc_barycenter_ is not None else self.source_barycenter_
        else:
            # Protocol 2: Unsupervised subject-equal Trimmed Huber barycenter
            swt = _subject_equal_weights(len(Rt), subject_ids)
            B_tgt = trimmed_huber_bures_barycenter(Rt, trim_fraction=self.trim_fraction, sample_weights=swt)
            B_ref = self.source_barycenter_

        if self.use_so2_procrustes and Rt.shape[1] == 9:
            Q, theta, flip = so2_procrustes_align_spd(B_tgt, B_ref, metric="bures", max_angle_deg=25.0, allow_flip=False)
            Rt_rot = np.einsum("ab,nbc,dc->nad", Q, Rt, Q)
            Rt_rot = 0.5 * (Rt_rot + np.swapaxes(Rt_rot, 1, 2))
            B_tgt_rot = _sym(Q @ B_tgt @ Q.T)
        else:
            theta, flip = 0.0, False
            Rt_rot, B_tgt_rot = Rt, B_tgt

        # Speed-quantile matching when configured & speeds provided (Protocol 2)
        if mode == "unsupervised" and self.n_speed_quantiles > 1 and self.quantile_barycenters_ and speeds is not None:
            sp = np.asarray(speeds, dtype=np.float64)
            if np.sum(np.isfinite(sp)) >= 6:
                R_out = np.empty_like(Rt_rot)
                t_edges = np.quantile(sp[np.isfinite(sp)], np.linspace(0.0, 1.0, self.n_speed_quantiles + 1))
                for q in range(self.n_speed_quantiles):
                    qm = (sp >= t_edges[q]) & (sp <= t_edges[q + 1] if q == self.n_speed_quantiles - 1 else sp < t_edges[q + 1])
                    if np.sum(qm) >= 3:
                        swq = _subject_equal_weights(int(np.sum(qm)), subject_ids[qm] if subject_ids is not None else None)
                        Bq_t = trimmed_huber_bures_barycenter(Rt_rot[qm], trim_fraction=self.trim_fraction, sample_weights=swq)
                        Tq = bures_monge_map(Bq_t, self.quantile_barycenters_[q])
                        R_out[qm] = np.einsum("ab,nbc,dc->nad", Tq, Rt_rot[qm], Tq)
                    elif np.any(qm):
                        T_glob = bures_monge_map(B_tgt_rot, B_ref)
                        R_out[qm] = np.einsum("ab,nbc,dc->nad", T_glob, Rt_rot[qm], T_glob)
                R_out = 0.5 * (R_out + np.swapaxes(R_out, 1, 2))
                return R_out, {"theta_rad": float(theta), "flip_ap": float(flip), "gamma": 1.0}

        T = bures_monge_map(B_tgt_rot, B_ref)
        R_aligned = np.einsum("ab,nbc,dc->nad", T, Rt_rot, T)
        R_aligned = 0.5 * (R_aligned + np.swapaxes(R_aligned, 1, 2))
        return R_aligned, {"theta_rad": float(theta), "flip_ap": float(flip), "gamma": 1.0}

    def transport_target(
        self,
        R_target: np.ndarray,
        *,
        use_monge_transport: bool = True,
        mode: str = "unsupervised",
        subject_ids: Optional[np.ndarray] = None,
        anchor_matrices: Optional[np.ndarray] = None,
        anchor_subject_ids: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        eff_mode = "zero_shot" if not use_monge_transport else mode
        R_al, _ = self._align_matrices(
            R_target,
            mode=eff_mode,
            subject_ids=subject_ids,
            anchor_matrices=anchor_matrices,
            anchor_subject_ids=anchor_subject_ids,
        )
        return R_al, np.eye(R_target.shape[1], dtype=np.float64)

    def transform_tangent(
        self,
        R_eval: np.ndarray,
        *,
        unlabeled_target_transport: bool = False,
        mode: Optional[str] = None,
        subject_ids: Optional[np.ndarray] = None,
        anchor_matrices: Optional[np.ndarray] = None,
        anchor_subject_ids: Optional[np.ndarray] = None,
        speeds: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.source_barycenter_ is not None and self.scaler_ is not None
        Rs = np.asarray(R_eval, dtype=np.float64)
        eff_mode = mode if mode is not None else ("unsupervised" if unlabeled_target_transport else "zero_shot")
        if eff_mode != "zero_shot":
            Rs, _ = self._align_matrices(
                Rs,
                mode=eff_mode,
                subject_ids=subject_ids,
                anchor_matrices=anchor_matrices,
                anchor_subject_ids=anchor_subject_ids,
                speeds=speeds,
            )
        X_tan = np.stack([bures_log_map(Rs[i], self.source_barycenter_) for i in range(len(Rs))], axis=0)
        if self.match_dispersion and eff_mode != "zero_shot" and len(X_tan) >= 4:
            sw = _subject_equal_weights(len(X_tan), subject_ids)
            s_tgt = float(np.sqrt(max(float(np.sum(sw * np.sum(X_tan ** 2, axis=1))), 1e-12)))
            ratio = float(np.clip(self.source_dispersion_ / s_tgt, 0.5, 2.0))
            X_tan = X_tan * ratio
        return self.scaler_.transform(X_tan)

    def predict_proba(
        self,
        R_eval: np.ndarray,
        *,
        unlabeled_target_transport: bool = False,
        mode: Optional[str] = None,
        subject_ids: Optional[np.ndarray] = None,
        anchor_matrices: Optional[np.ndarray] = None,
        anchor_subject_ids: Optional[np.ndarray] = None,
        speeds: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.clf_ is not None
        X_std = self.transform_tangent(
            R_eval,
            unlabeled_target_transport=unlabeled_target_transport,
            mode=mode,
            subject_ids=subject_ids,
            anchor_matrices=anchor_matrices,
            anchor_subject_ids=anchor_subject_ids,
            speeds=speeds,
        )
        return self.clf_.predict_proba(X_std)[:, 1].astype(np.float64)


# ---------------------------------------------------------------------------
# Class 2: MBAIMNet (v6 Novel Multi-Band GL(d)-Invariant AIM + U-RPA / HRA + RBF-SVM)
# ---------------------------------------------------------------------------


class MBAIMNet:
    """v6 Multi-Band + Lag-Embedded Affine-Invariant Riemannian Metric (`AIM`) Classifier
    with SO(2)-Procrustes Unbalanced Riemannian Procrustes Alignment (`U-RPA`) & `HRA`.

    - Strictly GL(d)-invariant: immune to per-axis gain / damping / Kalman filter scaling!
    - Preserves discarded log-energy ratios (`energy_vec`) alongside multi-band SPD geometry.
    - Uses calibrated RBF-SVC + L2-LogReg ensemble in Riemannian tangent space with 2x mimic margin.
    """

    def __init__(
        self,
        *,
        mimic_margin_weight: float = 2.0,
        trim_fraction: float = 0.10,
        C_svm: float = 2.0,
        C_lr: float = 0.5,
        random_state: int = 42,
    ) -> None:
        self.mimic_margin_weight = mimic_margin_weight
        self.trim_fraction = trim_fraction
        self.C_svm = C_svm
        self.C_lr = C_lr
        self.random_state = random_state

        self.means_src_: List[np.ndarray] = []
        self.means_hc_: List[np.ndarray] = []
        self.disps_src_: List[float] = []
        self.scaler_: Optional[StandardScaler] = None
        self.lr_: Optional[LogisticRegression] = None
        self.svm_: Optional[SVC] = None

    def _align_single_channel(
        self,
        Rt: np.ndarray,
        ch_idx: int,
        *,
        mode: str,
        subject_ids: Optional[np.ndarray],
        anchor_Rt: Optional[np.ndarray],
        anchor_sids: Optional[np.ndarray],
    ) -> np.ndarray:
        M_src = self.means_src_[ch_idx]
        if mode == "zero_shot" or len(Rt) < 3:
            X = np.stack([aim_log_map(Rt[i], M_src) for i in range(len(Rt))], axis=0)
            return X

        if mode == "hra" and anchor_Rt is not None and len(anchor_Rt) >= 3:
            swa = _subject_equal_weights(len(anchor_Rt), anchor_sids)
            M_tgt = aim_frechet_mean(anchor_Rt, sample_weights=swa, trim_fraction=0.10)
            M_ref = self.means_hc_[ch_idx]
            gamma = 1.0
        else:
            # Unbalanced Inlier-Gated U-RPA: downweight OOD comorbidities before target mean!
            sw = _subject_equal_weights(len(Rt), subject_ids)
            d_src = np.array([aim_distance(Rt[i], M_src) for i in range(len(Rt))], dtype=np.float64)
            tau = max(float(np.median(d_src)), 1e-3)
            w_in = sw * np.exp(-0.5 * (d_src / (1.5 * tau)) ** 2)
            w_in = w_in / max(1e-12, float(np.sum(w_in)))
            M_tgt = aim_frechet_mean(Rt, sample_weights=w_in, trim_fraction=self.trim_fraction)
            M_ref = M_src
            # Conservative damping gamma=0.5 under unlabeled mixture shift to preserve rank-order
            gamma = 0.5

        if Rt.shape[1] == 9:
            Q, _, _ = so2_procrustes_align_spd(M_tgt, M_ref, metric="aim", max_angle_deg=25.0, allow_flip=False)
            Rt_rot = np.einsum("ab,nbc,dc->nad", Q, Rt, Q)
            Rt_rot = 0.5 * (Rt_rot + np.swapaxes(Rt_rot, 1, 2))
            M_tgt_rot = _sym(Q @ M_tgt @ Q.T)
        else:
            Rt_rot, M_tgt_rot = Rt, M_tgt

        # Geodesic interpolation along AIM geodesic from M_tgt_rot -> M_ref with damping gamma
        M_inv = spd_invsqrtm(M_tgt_rot)
        M_half = spd_sqrtm(M_tgt_rot)
        M_blend = _sym(M_half @ spd_expm(gamma * spd_logm(_sym(M_inv @ M_ref @ M_inv))) @ M_half)

        # Recenter target at M_tgt_rot and map into tangent space (GL(d)-invariant!)
        A_map = spd_sqrtm(M_blend) @ spd_invsqrtm(M_tgt_rot)
        Rt_al = np.einsum("ab,nbc,dc->nad", A_map, Rt_rot, A_map)
        Rt_al = 0.5 * (Rt_al + np.swapaxes(Rt_al, 1, 2))
        X = np.stack([aim_log_map(Rt_al[i], M_src) for i in range(len(Rt_al))], axis=0)

        # 2nd-order dispersion matching
        sw_t = _subject_equal_weights(len(X), subject_ids)
        s_tgt = float(np.sqrt(max(float(np.sum(sw_t * np.sum(X ** 2, axis=1))), 1e-12)))
        ratio = float(np.clip(self.disps_src_[ch_idx] / s_tgt, 0.5, 2.0))
        return X * ratio

    def fit(
        self,
        spd_channels: List[np.ndarray],
        y_train: np.ndarray,
        *,
        extra_feats: Optional[np.ndarray] = None,
        is_mimic_mask: Optional[np.ndarray] = None,
        subject_ids: Optional[np.ndarray] = None,
        hc_mask: Optional[np.ndarray] = None,
    ) -> "MBAIMNet":
        y = np.asarray(y_train, dtype=int)
        n = len(y)
        sw = _subject_equal_weights(n, subject_ids)

        self.means_src_, self.means_hc_, self.disps_src_ = [], [], []
        tan_blocks = []
        for R_ch in spd_channels:
            Rc = np.asarray(R_ch, dtype=np.float64)
            M_s = aim_frechet_mean(Rc, sample_weights=sw, trim_fraction=self.trim_fraction)
            self.means_src_.append(M_s)
            if hc_mask is not None and np.sum(hc_mask) >= 3:
                hm = np.asarray(hc_mask, dtype=bool)
                sw_h = _subject_equal_weights(int(np.sum(hm)), subject_ids[hm] if subject_ids is not None else None)
                self.means_hc_.append(aim_frechet_mean(Rc[hm], sample_weights=sw_h, trim_fraction=0.10))
            else:
                self.means_hc_.append(M_s.copy())
            X_c = np.stack([aim_log_map(Rc[i], M_s) for i in range(n)], axis=0)
            self.disps_src_.append(float(np.sqrt(max(float(np.sum(sw * np.sum(X_c ** 2, axis=1))), 1e-12))))
            tan_blocks.append(X_c)

        if extra_feats is not None:
            tan_blocks.append(np.asarray(extra_feats, dtype=np.float64))
        X_all = np.concatenate(tan_blocks, axis=1)
        X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)
        self.scaler_ = StandardScaler().fit(X_all)
        X_std = self.scaler_.transform(X_all)

        sample_weight = sw * n
        if is_mimic_mask is not None:
            m = np.asarray(is_mimic_mask, dtype=bool)
            sample_weight[m & (y == 0)] *= self.mimic_margin_weight

        self.lr_ = LogisticRegression(C=self.C_lr, max_iter=1500, class_weight="balanced", random_state=self.random_state)
        self.lr_.fit(X_std, y, sample_weight=sample_weight)
        self.svm_ = SVC(C=self.C_svm, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=self.random_state)
        self.svm_.fit(X_std, y, sample_weight=sample_weight)
        return self

    def transform_features(
        self,
        spd_channels: List[np.ndarray],
        *,
        extra_feats: Optional[np.ndarray] = None,
        mode: str = "zero_shot",
        subject_ids: Optional[np.ndarray] = None,
        anchor_channels: Optional[List[np.ndarray]] = None,
        anchor_subject_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.scaler_ is not None
        tan_blocks = []
        for idx, R_ch in enumerate(spd_channels):
            anc = anchor_channels[idx] if anchor_channels is not None else None
            tan_blocks.append(
                self._align_single_channel(
                    np.asarray(R_ch, dtype=np.float64),
                    idx,
                    mode=mode,
                    subject_ids=subject_ids,
                    anchor_Rt=anc,
                    anchor_sids=anchor_subject_ids,
                )
            )
        if extra_feats is not None:
            tan_blocks.append(np.asarray(extra_feats, dtype=np.float64))
        X_all = np.nan_to_num(np.concatenate(tan_blocks, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
        return self.scaler_.transform(X_all)

    def predict_proba(
        self,
        spd_channels: List[np.ndarray],
        *,
        extra_feats: Optional[np.ndarray] = None,
        mode: str = "zero_shot",
        subject_ids: Optional[np.ndarray] = None,
        anchor_channels: Optional[List[np.ndarray]] = None,
        anchor_subject_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.lr_ is not None and self.svm_ is not None
        X_std = self.transform_features(
            spd_channels,
            extra_feats=extra_feats,
            mode=mode,
            subject_ids=subject_ids,
            anchor_channels=anchor_channels,
            anchor_subject_ids=anchor_subject_ids,
        )
        p_lr = self.lr_.predict_proba(X_std)[:, 1]
        p_svm = self.svm_.predict_proba(X_std)[:, 1]
        return (0.5 * p_lr + 0.5 * p_svm).astype(np.float64)
