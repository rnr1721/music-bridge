"""Global loudness facts — measured, computed from decoded samples."""
from __future__ import annotations

from typing import Dict, List

import numpy as np


def global_features(samples: np.ndarray, frame_rms: List[float]) -> Dict:
    """Global RMS level and dynamic range of the recording.

    rms_dbfs: 20*log10 of the global RMS (full scale = 1.0).
    dynamic_range_db: spread between the 95th and 10th percentile of
    per-frame RMS expressed in dB — a coarse, honest measure of how much
    the recording breathes.
    """
    x = np.asarray(samples, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_dbfs = float(20.0 * np.log10(rms + 1e-12))

    frame_db = 20.0 * np.log10(np.asarray(frame_rms, dtype=np.float64) + 1e-9)
    dynamic_range_db = float(np.percentile(frame_db, 95) - np.percentile(frame_db, 10))

    return {
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "dynamic_range_db": dynamic_range_db,
    }
