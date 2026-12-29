"""Paper #1 Notebook 02 backend (v6): Canonical SO(3) (V, AP, ML) Alignment,
Bellanca 20-Harmonic Stride Physics, Rotated Jerk & PADS LPF-Pre-Jerk Preprocessing.

Resolves ALL 4-Agent Peer Review Signal-Processing Bugs:
- Fix 1: Rotates ALL 3 vectors identically (acc, gyro, AND jerk @ R_anat.T!)
- Fix 2: Full Anatomical (V, AP, ML) Canonicalization in SO(3):
  * Bout-local upright gravity -> +V (never 2.5h sitting/lying!)
  * Horizontal AP via Zijlstra-Hof even/odd stride-harmonic Rayleigh quotient in e_V^perp
  * Forward +AP sign via inverted-pendulum heel-strike braking correlation
  * Right-handed ML = e_V x e_AP (det(R_anat) = +1)
- Fix 3: Unbiased autocorrelation stride detector (f_step in [0.75, 3.0] Hz, no 1.2 Hz cutoff!),
  Hann-tapered acc+gyro harmonics (k=1..10), Bellanca 20-harmonic HR_V/AP/ML,
  0.3 Hz high-pass filtered coronal RoM, Freeze Index (0.5-3 vs 3-8 Hz), IMU step SI%
- Fix 4: 60->100 Hz spline + uniform 20 Hz zero-phase LPF strictly BEFORE differentiating jerk
  (including Track C PADS!)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import interpolate, optimize, signal, sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import spsolve

G_MPS2 = 9.80665


def interpolate_nan_gaps(arr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Interpolate NaN gaps along axis=0; returns `(clean_arr, nan_fraction)`."""
    x = np.asarray(arr, dtype=np.float64).copy()
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    else:
        squeeze = False

    nan_mask = ~np.isfinite(x)
    nan_frac = float(np.mean(nan_mask))
    if nan_frac == 0.0:
        return (x[:, 0] if squeeze else x), 0.0

    t = np.arange(x.shape[0], dtype=np.float64)
    for col in range(x.shape[1]):
        valid = np.isfinite(x[:, col])
        if np.sum(valid) < 2:
            x[:, col] = 0.0
        else:
            x[~valid, col] = np.interp(t[~valid], t[valid], x[valid, col])
    return (x[:, 0] if squeeze else x), nan_frac


def harmonize_imu_signal(
    acc_mps2: np.ndarray,
    gyro_rads: np.ndarray,
    fs_in_hz: float,
    *,
    fs_out_hz: float = 100.0,
    lpf_hz: float = 20.0,
    lpf_order: int = 4,
) -> Dict[str, Any]:
    """Red-Team Fix #4: NaN interp -> 60->100 Hz cubic spline -> uniform 20 Hz zero-phase LPF
    STRICTLY BEFORE differentiating jerk.
    """
    acc_clean, nan_acc = interpolate_nan_gaps(acc_mps2)
    gyro_clean, nan_gyro = interpolate_nan_gaps(gyro_rads)
    nan_frac = max(nan_acc, nan_gyro)

    n_in = len(acc_clean)
    if abs(fs_in_hz - fs_out_hz) > 1e-6 and n_in >= 4:
        t_in = np.arange(n_in, dtype=np.float64) / fs_in_hz
        duration = t_in[-1]
        n_out = max(4, int(round(duration * fs_out_hz)) + 1)
        t_out = np.linspace(0.0, duration, n_out)
        cs_acc = interpolate.CubicSpline(t_in, acc_clean, axis=0)
        cs_gyro = interpolate.CubicSpline(t_in, gyro_clean, axis=0)
        acc_100 = cs_acc(t_out)
        gyro_100 = cs_gyro(t_out)
    else:
        acc_100 = acc_clean
        gyro_100 = gyro_clean

    nyq = 0.5 * fs_out_hz
    sos = signal.butter(lpf_order, min(lpf_hz, nyq - 1.0) / nyq, btype="lowpass", output="sos")
    padlen = min(3 * (2 * sos.shape[0] + 1), max(0, len(acc_100) - 1))
    if len(acc_100) > padlen + 2:
        acc_lpf = signal.sosfiltfilt(sos, acc_100, axis=0)
        gyro_lpf = signal.sosfiltfilt(sos, gyro_100, axis=0)
    else:
        acc_lpf = acc_100.copy()
        gyro_lpf = gyro_100.copy()

    dt = 1.0 / fs_out_hz
    jerk_lpf = np.gradient(acc_lpf, dt, axis=0)

    return {
        "acc": acc_lpf,
        "gyro": gyro_lpf,
        "jerk": jerk_lpf,
        "fs_hz": fs_out_hz,
        "nan_fraction": nan_frac,
    }


def _rodrigues_align_to_unit_v(g_hat: np.ndarray, target: np.ndarray = np.array([1.0, 0.0, 0.0])) -> np.ndarray:
    """Compute SO(3) rotation matrix R mapping unit vector `g_hat` -> `target` (Vertical = axis 0)."""
    g = g_hat / (np.linalg.norm(g_hat) + 1e-12)
    t = target / (np.linalg.norm(target) + 1e-12)
    c = float(np.clip(np.dot(g, t), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        orth = np.array([0.0, 1.0, 0.0]) if abs(g[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        v = np.cross(g, orth)
        v /= np.linalg.norm(v)
        return 2.0 * np.outer(v, v) - np.eye(3)
    v = np.cross(g, t)
    s = np.linalg.norm(v)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s + 1e-12))


def static_phase_so3_gravity_align(
    acc_mps2: np.ndarray,
    gyro_rads: np.ndarray,
    *,
    gyro_static_thresh: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Static-phase SO(3) gravity tilt alignment onto axis 0 (+V)."""
    acc = np.asarray(acc_mps2, dtype=np.float64)
    gyro = np.asarray(gyro_rads, dtype=np.float64)
    g_mag = np.linalg.norm(gyro, axis=1)
    static_mask = g_mag < gyro_static_thresh
    if np.sum(static_mask) >= 20:
        g_vec = np.median(acc[static_mask], axis=0)
    else:
        g_vec = np.mean(acc, axis=0)
    R = _rodrigues_align_to_unit_v(g_vec, target=np.array([1.0, 0.0, 0.0]))
    return acc @ R.T, gyro @ R.T, R


def estimate_step_stride_frequency(acc_v: np.ndarray, fs_hz: float = 100.0) -> Tuple[float, float, float]:
    """Unbiased autocorrelation step/stride frequency estimator (f_step in [0.75, 3.0] Hz).

    Avoids the v5.2 `argmax(|V_fft|)` >= 1.2 Hz cutoff that mis-tracked slow CVA/RIL walkers
    and artificially inflated k=2 even harmonic ratios.
    Returns `(f0_stride_hz, f_step_hz, fea_autoy)`.
    """
    v = np.asarray(acc_v, dtype=np.float64)
    v = v - np.mean(v)
    T = len(v)
    if T < int(1.5 * fs_hz) or np.std(v) < 1e-6:
        return 0.9, 1.8, 0.0

    # Bandpass 0.5-6 Hz for clean unbiased autocorrelation peak detection
    nyq = 0.5 * fs_hz
    sos = signal.butter(2, [0.5 / nyq, min(6.0, nyq - 0.5) / nyq], btype="bandpass", output="sos")
    try:
        vf = signal.sosfiltfilt(sos, v)
    except Exception:
        vf = v
    vf = vf / (np.std(vf) + 1e-12)

    max_lag = min(T - 1, int(round(2.7 * fs_hz)))
    acf = np.zeros(max_lag + 1, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        acf[lag] = float(np.mean(vf[:-lag] * vf[lag:]))

    # Step period lies in [0.33 s (3.0 Hz), 1.33 s (0.75 Hz)]
    lo_step = max(1, int(round(fs_hz / 3.0)))
    hi_step = min(max_lag - 1, int(round(fs_hz / 0.75)))
    if hi_step <= lo_step + 2:
        return 0.9, 1.8, 0.0

    # Stride period lies in [0.66 s (1.5 Hz), 2.66 s (0.375 Hz)]
    seg_step = acf[lo_step : hi_step + 1]
    peaks, _ = signal.find_peaks(seg_step, prominence=0.05)
    if peaks.size > 0:
        best_step_lag = int(lo_step + peaks[np.argmax(seg_step[peaks])])
    else:
        best_step_lag = int(lo_step + np.argmax(seg_step))
    f_step = float(np.clip(fs_hz / best_step_lag, 0.75, 3.0))

    # Refine stride lag near 2 * best_step_lag
    stride_target = int(round(2.0 * best_step_lag))
    lo_str = max(best_step_lag + 5, int(round(0.80 * stride_target)))
    hi_str = min(max_lag, int(round(1.20 * stride_target)))
    if hi_str > lo_str:
        best_stride_lag = int(lo_str + np.argmax(acf[lo_str : hi_str + 1]))
        fea_autoy = float(acf[best_stride_lag])
        f0 = float(np.clip(fs_hz / best_stride_lag, 0.375, 1.5))
    else:
        f0 = 0.5 * f_step
        fea_autoy = float(acf[min(max_lag, stride_target)])

    return f0, f_step, fea_autoy


def canonical_anatomical_so3_align(
    acc_mps2: np.ndarray,
    gyro_rads: np.ndarray,
    jerk_mps3: Optional[np.ndarray] = None,
    *,
    fs_hz: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """v6 Full Anatomical (V, AP, ML) 3D Canonicalization in SO(3) (det R_anat = +1).

    1. Vertical +V: bout-local upright mean gravity vector (works cleanly on BOTH
       short clinical trials and extracted 2.5h Free-Living walking bouts — never
       corrupted by sitting/reclining periods!).
    2. Horizontal AP line: generalized Rayleigh quotient maximizing even/odd
       stride-harmonic ratio in the horizontal plane `e_V^perp` (Zijlstra-Hof physics:
       AP repeats at 2*f0 even harmonics, ML repeats at 1*f0 odd harmonics!).
    3. Forward +AP sign: inverted-pendulum heel-strike braking correlation
       `median(a_AP at vertical heel-strike peaks) < 0` -> flip sign so +AP is forward.
    4. Right-handed ML: `e_ML = e_V x e_AP`, guaranteeing `det(R_anat) = +1` so axial
       pseudovector `gyro` transforms identically to `acc` and `jerk`!
    5. Rotates ALL THREE vectors identically (`acc @ R.T`, `gyro @ R.T`, `jerk @ R.T`).
    """
    acc = np.asarray(acc_mps2, dtype=np.float64)
    gyro = np.asarray(gyro_rads, dtype=np.float64)
    jerk = np.asarray(jerk_mps3, dtype=np.float64) if jerk_mps3 is not None else None

    # 1. Bout-local upright vertical unit vector (+V along positive specific force ~+9.81)
    g_mean = np.mean(acc, axis=0)
    g_norm = float(np.linalg.norm(g_mean))
    if g_norm < 1e-6:
        e_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        e_v = g_mean / g_norm

    # Orthonormal basis U_perp = [u1, u2] spanning horizontal plane e_V^perp
    ref = np.array([0.0, 1.0, 0.0]) if abs(e_v[0]) > 0.8 else np.array([1.0, 0.0, 0.0])
    u1 = np.cross(e_v, ref)
    u1 /= np.linalg.norm(u1) + 1e-12
    u2 = np.cross(e_v, u1)
    u2 /= np.linalg.norm(u2) + 1e-12
    U_perp = np.column_stack([u1, u2])  # (3, 2)

    a_v = acc @ e_v
    a_perp = (acc - np.mean(acc, axis=0)) @ U_perp  # (T, 2)

    # 2. Zijlstra-Hof even/odd harmonic Rayleigh quotient in horizontal plane
    f0, f_step, _ = estimate_step_stride_frequency(a_v, fs_hz=fs_hz)
    T = len(a_perp)
    if T >= int(1.5 * fs_hz):
        win = np.hanning(T)[:, None]
        A_p = np.fft.rfft(a_perp * win, axis=0)  # (F, 2)
        freqs = np.fft.rfftfreq(T, d=1.0 / fs_hz)
        E_even = np.zeros((2, 2), dtype=np.float64)
        E_odd = np.zeros((2, 2), dtype=np.float64)
        for m in range(1, 6):
            for k, E_mat in ((2 * m, E_even), (2 * m - 1, E_odd)):
                fk = k * f0
                if fk >= 0.45 * fs_hz:
                    continue
                idx = int(np.argmin(np.abs(freqs - fk)))
                v_c = A_p[idx]
                E_mat += np.real(np.outer(v_c, np.conj(v_c)))
        E_tot = E_even + E_odd
        tr_e = float(np.trace(E_tot))
        if tr_e > 1e-10:
            reg = 1e-3 * tr_e * np.eye(2, dtype=np.float64)
            vals, vecs = eigh(E_even, E_tot + reg)
            c_star = vecs[:, -1]  # Maximizer of even / (even + odd) = AP axis!
        else:
            c_star = np.array([1.0, 0.0], dtype=np.float64)
    else:
        c_star = np.array([1.0, 0.0], dtype=np.float64)

    d_ap = U_perp @ c_star
    d_ap /= np.linalg.norm(d_ap) + 1e-12

    # 3. Resolve forward +AP sign via inverted-pendulum heel-strike braking coupling
    # At vertical heel-strike peaks (positive vertical acceleration), AP experiences braking (<0)
    a_v_ac = a_v - np.mean(a_v)
    a_ap_ac = (acc - np.mean(acc, axis=0)) @ d_ap
    min_dist = max(15, int(round(0.60 * fs_hz / max(0.75, f_step))))
    hs_peaks, _ = signal.find_peaks(a_v_ac, distance=min_dist, prominence=max(0.2 * np.std(a_v_ac), 1e-4))
    if hs_peaks.size >= 2:
        med_braking = float(np.median(a_ap_ac[hs_peaks]))
        if med_braking > 0.0:
            d_ap = -d_ap
    e_ap = d_ap

    # 4. Right-handed ML axis (det R_anat = +1)
    e_ml = np.cross(e_v, e_ap)
    e_ml /= np.linalg.norm(e_ml) + 1e-12
    e_ap = np.cross(e_ml, e_v)
    e_ap /= np.linalg.norm(e_ap) + 1e-12

    R_anat = np.vstack([e_v, e_ap, e_ml])  # rows = [V, AP, ML]
    if np.linalg.det(R_anat) < 0:
        R_anat[2] = -R_anat[2]

    acc_al = acc @ R_anat.T
    gyro_al = gyro @ R_anat.T
    jerk_al = (jerk @ R_anat.T) if jerk is not None else None
    return acc_al, gyro_al, jerk_al, R_anat


def van_hees_unit_sphere_calibrate(
    acc_mps2: np.ndarray,
    *,
    cohort_name: str,
    fs_hz: float = 100.0,
    min_static_seconds: float = 80.0,
    window_sec: float = 10.0,
    std_thresh_mps2: float = 0.13,
    min_axis_range_mps2: float = 3.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Red-Team Fix #2: van Hees unit-sphere gravity calibration STRICTLY on Mobilise-D 2.5h."""
    if cohort_name != "mobilise_d_2p5h":
        raise ValueError(
            f"van Hees unit-sphere calibration is strictly restricted to 'mobilise_d_2p5h' "
            f"(got '{cohort_name}')."
        )

    acc = np.asarray(acc_mps2, dtype=np.float64)
    win = max(10, int(round(window_sec * fs_hz)))
    static_pts = []
    for start in range(0, len(acc) - win + 1, win):
        seg = acc[start : start + win]
        if np.all(np.std(seg, axis=0) < std_thresh_mps2):
            static_pts.append(np.mean(seg, axis=0))

    static_sec = len(static_pts) * window_sec
    if len(static_pts) < 4 or static_sec < min_static_seconds:
        return acc.copy(), {"applied": False, "reason": "insufficient_static_seconds", "static_sec": static_sec}

    pts = np.asarray(static_pts, dtype=np.float64)
    axis_ranges = np.ptp(pts, axis=0)
    if np.any(axis_ranges < min_axis_range_mps2):
        return acc.copy(), {
            "applied": False,
            "reason": "insufficient_spherical_coverage",
            "static_sec": static_sec,
            "axis_ranges": axis_ranges.tolist(),
        }

    def residual(params: np.ndarray) -> np.ndarray:
        b, s = params[:3], params[3:6]
        return np.linalg.norm((pts + b[None, :]) * s[None, :], axis=1) - G_MPS2

    res = optimize.least_squares(
        residual,
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
        bounds=([-2.0, -2.0, -2.0, 0.85, 0.85, 0.85], [2.0, 2.0, 2.0, 1.15, 1.15, 1.15]),
        loss="huber",
    )
    b_hat, s_hat = res.x[:3], res.x[3:6]
    acc_cal = (acc + b_hat[None, :]) * s_hat[None, :]
    err_before = float(np.mean(np.abs(np.linalg.norm(pts, axis=1) - G_MPS2)))
    err_after = float(np.mean(np.abs(np.linalg.norm((pts + b_hat) * s_hat, axis=1) - G_MPS2)))
    return acc_cal, {
        "applied": True,
        "static_sec": static_sec,
        "offset": b_hat.tolist(),
        "scale": s_hat.tolist(),
        "err_before_mps2": err_before,
        "err_after_mps2": err_after,
    }


def segment_yaw_gated_straight_bouts(
    gyro_rads: np.ndarray,
    *,
    fs_hz: float = 100.0,
    yaw_thresh_rads: float = 0.52,
    min_bout_sec: float = 3.0,
) -> List[Tuple[int, int]]:
    """Yaw-gated straight walking bout segmentation (`|omega_V| < tau`)."""
    yaw = np.abs(np.asarray(gyro_rads, dtype=np.float64)[:, 0])
    k = max(3, int(round(0.5 * fs_hz)))
    yaw_sm = np.convolve(yaw, np.ones(k) / k, mode="same")
    straight = yaw_sm < yaw_thresh_rads
    min_len = int(round(min_bout_sec * fs_hz))

    bouts: List[Tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(straight):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start >= min_len:
                bouts.append((start, idx))
            start = None
    if start is not None and len(straight) - start >= min_len:
        bouts.append((start, len(straight)))
    return bouts


def extract_fourier_stride_harmonics(
    acc_v_ap_ml: np.ndarray,
    gyro_v_ap_ml: np.ndarray,
    *,
    fs_hz: float = 100.0,
    k_max: int = 10,
) -> Dict[str, Any]:
    """v6 Zero-Drift Fourier Stride Harmonics (acc + gyro, k=1..10, Hann-tapered),
    Bellanca 20-Harmonic Zijlstra-Hof HRs, V-AP & V-ML phase coupling, 0.3 Hz HPF coronal RoM,
    Freeze Index (3-8 Hz / 0.5-3 Hz), IMU-derived step asymmetry, and multi-band spectral ratios.
    """
    from fpcsw.layer3_xai_audit import compute_imu_step_asymmetry, compute_zijlstra_hof_harmonic_ratio

    acc = np.asarray(acc_v_ap_ml, dtype=np.float64)
    gyro = np.asarray(gyro_v_ap_ml, dtype=np.float64)
    T = len(acc)

    f0, f_step, fea_autoy = estimate_step_stride_frequency(acc[:, 0], fs_hz=fs_hz)
    omega_0 = 2.0 * np.pi * f0

    # Integer-stride crop + Hann taper to eliminate spectral leakage & bout-length scaling
    stride_n = max(10, int(round(fs_hz / f0)))
    n_str = max(1, T // stride_n)
    if n_str >= 2:
        T_use = n_str * stride_n
        s0 = (T - T_use) // 2
        acc_u = acc[s0 : s0 + T_use]
        gyr_u = gyro[s0 : s0 + T_use]
    else:
        acc_u, gyr_u, T_use = acc, gyro, T

    win = np.hanning(T_use)
    win_norm = float(np.sum(win)) + 1e-12
    freqs = np.fft.rfftfreq(T_use, d=1.0 / fs_hz)

    harm_feats: List[float] = []
    phase_v: List[float] = []
    phase_v_ap: List[float] = []
    phase_v_ml: List[float] = []

    # Acc harmonics (V, AP, ML) normalized by total axis RMS for hardware-gain robustness
    for axis in range(3):
        x = acc_u[:, axis] - np.mean(acc_u[:, axis])
        rms = float(np.std(x)) + 1e-9
        A_fft = np.fft.rfft(x * win) / win_norm
        for k in range(1, k_max + 1):
            fk = k * f0
            idx = int(np.argmin(np.abs(freqs - fk)))
            A_k = A_fft[idx]
            V_k = A_k / (1j * k * omega_0)
            X_k = -A_k / ((k * omega_0) ** 2)
            harm_feats.extend([float(np.abs(A_k) / rms), float(np.abs(V_k)), float(np.abs(X_k))])
            if axis == 0:
                phase_v.append(float(np.angle(A_k)))
            elif axis == 1:
                phase_v_ap.append(float(np.cos(phase_v[k - 1] - np.angle(A_k))))
            else:
                phase_v_ml.append(float(np.cos(phase_v[k - 1] - np.angle(A_k))))

    # Gyro harmonics (V, AP, ML; k=1..6 normalized amplitudes)
    gyro_harm: List[float] = []
    for axis in range(3):
        gx = gyr_u[:, axis] - np.mean(gyr_u[:, axis])
        g_rms = float(np.std(gx)) + 1e-9
        G_fft = np.fft.rfft(gx * win) / win_norm
        for k in range(1, min(6, k_max) + 1):
            idx = int(np.argmin(np.abs(freqs - k * f0)))
            gyro_harm.append(float(np.abs(G_fft[idx]) / g_rms))

    # Freeze Index (3-8 Hz / 0.5-3 Hz) & multi-band spectral ratios (T1_39 / T1_05)
    ap_psd = (np.abs(np.fft.rfft((acc_u[:, 1] - np.mean(acc_u[:, 1])) * win)) ** 2) / max(1, T_use)
    v_psd = (np.abs(np.fft.rfft((acc_u[:, 0] - np.mean(acc_u[:, 0])) * win)) ** 2) / max(1, T_use)
    p_loco = float(np.sum(ap_psd[(freqs >= 0.5) & (freqs < 3.0)]))
    p_frz = float(np.sum(ap_psd[(freqs >= 3.0) & (freqs <= 8.0)]))
    freeze_idx = float(np.log((p_frz + 1e-8) / (p_loco + 1e-8)))
    band_ratios = []
    for psd in (v_psd, ap_psd):
        tot = float(np.sum(psd[(freqs >= 0.3) & (freqs <= 20.0)])) + 1e-12
        for lo, hi in ((0.3, 1.8), (1.8, 4.5), (4.5, 9.0), (9.0, 20.0)):
            band_ratios.append(float(np.sum(psd[(freqs >= lo) & (freqs < hi)]) / tot))

    # Bellanca 20-harmonic Zijlstra-Hof HRs (n_harmonics=10)
    hrs = compute_zijlstra_hof_harmonic_ratio(acc, stride_freq_hz=f0, fs_hz=fs_hz, n_harmonics=10)

    # 0.3 Hz high-pass filtered coronal RoM (eliminates random-walk bout-length drift!)
    dt = 1.0 / fs_hz
    raw_angle = np.cumsum(gyro[:, 1] - np.mean(gyro[:, 1])) * dt
    if len(raw_angle) > 30:
        sos_hp = signal.butter(2, 0.30 / (0.5 * fs_hz), btype="highpass", output="sos")
        try:
            coronal_angle = signal.sosfiltfilt(sos_hp, raw_angle)
        except Exception:
            coronal_angle = raw_angle - np.mean(raw_angle)
    else:
        coronal_angle = raw_angle - np.mean(raw_angle)
    coronal_rom = float(np.percentile(coronal_angle, 95) - np.percentile(coronal_angle, 5))

    # IMU-derived step asymmetry (available on ALL Track A cohorts!)
    imu_step_si = compute_imu_step_asymmetry(acc[:, 0], fs_hz=fs_hz, f_step_hz=f_step)
    n_clean_strides = int(np.floor((T / fs_hz) * f0))

    # Compact 10-harmonic + gyro + spectral + biomechanical vector
    vec = np.array(
        harm_feats
        + phase_v_ap
        + phase_v_ml
        + gyro_harm
        + band_ratios
        + [
            hrs["HR_V"],
            hrs["HR_AP"],
            hrs["HR_ML"],
            coronal_rom,
            fea_autoy,
            freeze_idx,
            imu_step_si,
            f0,
            f_step,
        ],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "feature_vector": vec,
        "stride_freq_hz": f0,
        "step_freq_hz": f_step,
        "n_clean_strides": n_clean_strides,
        "HR_V": hrs["HR_V"],
        "HR_AP": hrs["HR_AP"],
        "HR_ML": hrs["HR_ML"],
        "coronal_rom_rad": coronal_rom,
        "fea_autoy": fea_autoy,
        "freeze_index": freeze_idx,
        "imu_step_si_pct": imu_step_si,
    }


def l1_trend_gravity_removal(sig: np.ndarray, lam: float = 50.0, n_iter: int = 12) -> np.ndarray:
    """Iteratively reweighted least squares (IRLS) l1-trend filter for PADS gravity removal."""
    y = np.asarray(sig, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
        squeeze = True
    else:
        squeeze = False
    n = y.shape[0]
    if n < 5:
        return (y[:, 0] if squeeze else y) - np.mean(y, axis=0)

    diags = [np.ones(n - 2), -2.0 * np.ones(n - 2), np.ones(n - 2)]
    D = sparse.diags(diags, [0, 1, 2], shape=(n - 2, n), format="csc")
    I_n = sparse.eye(n, format="csc")

    out = np.empty_like(y)
    for col in range(y.shape[1]):
        yc = y[:, col]
        w = np.ones(n - 2, dtype=np.float64)
        trend = yc.copy()
        for _ in range(n_iter):
            W = sparse.diags(w, 0, format="csc")
            A = I_n + (2.0 * lam) * (D.T @ W @ D)
            trend = spsolve(A, yc)
            d2 = D @ trend
            w = 1.0 / (2.0 * np.maximum(np.abs(d2), 1e-4))
        out[:, col] = yc - trend
    return out[:, 0] if squeeze else out


def preprocess_pads_smartwatch(
    acc: np.ndarray,
    gyro: np.ndarray,
    *,
    fs_hz: float = 100.0,
    trim_sec: float = 0.5,
    l1_lambda: float = 50.0,
    lpf_hz: float = 20.0,
) -> Dict[str, np.ndarray]:
    """v6 Track C (PADS): 0.5 s haptic-cue trim + n_iter=12 l1-trend gravity removal
    + uniform 20 Hz zero-phase Butterworth LPF strictly BEFORE differentiating jerk.
    """
    acc_c, _ = interpolate_nan_gaps(acc)
    gyro_c, _ = interpolate_nan_gaps(gyro)
    trim_n = int(round(trim_sec * fs_hz))
    if len(acc_c) > 2 * trim_n + 10:
        acc_c = acc_c[trim_n:-trim_n]
        gyro_c = gyro_c[trim_n:-trim_n]

    acc_hp = l1_trend_gravity_removal(acc_c, lam=l1_lambda, n_iter=12)

    nyq = 0.5 * fs_hz
    sos = signal.butter(4, min(lpf_hz, nyq - 1.0) / nyq, btype="lowpass", output="sos")
    if len(acc_hp) > 30:
        acc_lpf = signal.sosfiltfilt(sos, acc_hp, axis=0)
        gyro_lpf = signal.sosfiltfilt(sos, gyro_c, axis=0)
    else:
        acc_lpf, gyro_lpf = acc_hp, gyro_c

    jerk_lpf = np.gradient(acc_lpf, 1.0 / fs_hz, axis=0)
    return {"acc": acc_lpf, "gyro": gyro_lpf, "jerk": jerk_lpf}
