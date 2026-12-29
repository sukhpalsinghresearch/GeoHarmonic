"""Paper #1 (v5): Physics-Guided Harmonic Invariance & Trimmed Bures-Wasserstein OT for PD Gait."""

from .bures_gait_ot import (
    BuresGaitOT,
    build_block_normalized_spd,
    bures_log_map,
    bures_monge_map,
    bures_wasserstein_distance,
    trimmed_huber_bures_barycenter,
)
from .data_audit import (
    PAPER1_DATASETS,
    DatasetManifestRow,
    assert_zero_subject_overlap,
    convert_dynaport_units,
    download_file_with_progress,
    download_tier1_cohorts,
    enforce_raw_lb_only,
    sha256_file,
)
from .physics_preprocessing import (
    extract_fourier_stride_harmonics,
    harmonize_imu_signal,
    l1_trend_gravity_removal,
    preprocess_pads_smartwatch,
    segment_yaw_gated_straight_bouts,
    static_phase_so3_gravity_align,
    van_hees_unit_sphere_calibrate,
)

__all__ = [
    "PAPER1_DATASETS",
    "DatasetManifestRow",
    "assert_zero_subject_overlap",
    "convert_dynaport_units",
    "download_file_with_progress",
    "download_tier1_cohorts",
    "enforce_raw_lb_only",
    "sha256_file",
    "extract_fourier_stride_harmonics",
    "harmonize_imu_signal",
    "l1_trend_gravity_removal",
    "preprocess_pads_smartwatch",
    "segment_yaw_gated_straight_bouts",
    "static_phase_so3_gravity_align",
    "van_hees_unit_sphere_calibrate",
    "BuresGaitOT",
    "build_block_normalized_spd",
    "bures_log_map",
    "bures_monge_map",
    "bures_wasserstein_distance",
    "trimmed_huber_bures_barycenter",
]

try:
    from .baselines import (
        FMFoGTransformer,
        GMASATCN,
        MSPANet1D,
        MSTCN,
        build_pads_boss_classifier,
        train_tabular_baseline,
    )
    from .slip_harmonic_net import (
        SLIPHarmonicNet,
        train_slip_harmonic_net,
        unbiased_hsic_u,
        within_stratum_u_hsic_loss,
    )

    __all__.extend(
        [
            "SLIPHarmonicNet",
            "train_slip_harmonic_net",
            "unbiased_hsic_u",
            "within_stratum_u_hsic_loss",
            "FMFoGTransformer",
            "GMASATCN",
            "MSPANet1D",
            "MSTCN",
            "build_pads_boss_classifier",
            "train_tabular_baseline",
        ]
    )
except ImportError:  # Allow CPU-only / non-PyTorch imports for NB01/NB02/Bures-GaitOT
    pass
