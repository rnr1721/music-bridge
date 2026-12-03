"""Global loudness facts — measured, computed from decoded samples."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

# Below this level a frame carries no music — only padding or the dither floor.
# Digital silence in a decoded file sits near -180 dB; counted as music it
# stretches the dynamic range to a number that describes the file, not the
# recording. -80 dBFS is far below anything audible and far above true zero.
SILENCE_FLOOR_DB = -80.0


def global_features(samples: np.ndarray, frame_rms: List[float]) -> Dict:
    """Global RMS level and dynamic range of the recording.

    rms_dbfs: 20*log10 of the global RMS (full scale = 1.0).
    dynamic_range_db: spread between the 95th and 10th percentile of
    per-frame RMS expressed in dB — a coarse, honest measure of how much
    the recording breathes. Frames below SILENCE_FLOOR_DB are excluded:
    a silent tail must not be read as music that is 40 dB quieter.
    """
    x = np.asarray(samples, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_dbfs = float(20.0 * np.log10(rms + 1e-12))

    frame_db = 20.0 * np.log10(np.asarray(frame_rms, dtype=np.float64) + 1e-9)
    active = frame_db > SILENCE_FLOOR_DB
    gated = frame_db[active]
    if gated.size:
        dynamic_range_db = float(
            np.percentile(gated, 95) - np.percentile(gated, 10))
    else:
        dynamic_range_db = 0.0

    return {
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "dynamic_range_db": dynamic_range_db,
        "silent_frames": int(frame_db.size - gated.size),
        "frame_count": int(frame_db.size),
    }
