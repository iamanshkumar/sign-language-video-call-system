"""Training-only spatial augmentation of a stored clip's active interval (E4: signer/viewpoint variation).

Applied, like the temporal augmentation (asl.sequences.augment), to the stored arrays of the active interval
before the unchanged resampling and feature assembly; never to validation, test or live inputs. The stored
coordinates are already shoulder-normalized per frame ((p - shoulder centre) / 2D shoulder width), so a global
translation or a global scale of the image is removed before the model sees it and is NOT augmented here:
it would move the shoulders off the origin / off unit width, which no real input can do. What survives the
normalization and varies between signers and cameras is simulated, with ONE parameter set per clip (the same
for every frame and every landmark group, so movement paths, speed and direction are unchanged):

- rotate: in-plane rotation by theta ~ U(-rot_deg, +rot_deg) about the shoulder centre (the origin) of x, y of
  every group (pose, hands, face if stored). Rigid: handshapes, distances, shoulder width and the shoulder
  centre are preserved. Models camera roll / body lean; training clips' shoulder-line angle spans about
  -4.5..+6.0 deg (5th-95th percentile), so +-5 deg stays inside the observed range.
- hand_scale: both hands scaled by the same s ~ U(1 - hand_scale, 1 + hand_scale) about their own wrist
  (hand landmark 0; pose finger points 17/19/21 about pose wrist 15 and 18/20/22 about 16), x, y and z. A
  similarity transform, so every handshape (angles, proportions) is unchanged; models the anatomical ratio of
  hand size to shoulder width. Training clips' wrist->middle-knuckle length / shoulder width has an IQR of
  about +-13 % around its median, so +-10 % is inside it.

Only frames where a group is PRESENT are changed (non-present coordinates stay exactly 0); flags and pose
visibility are never changed. With probability `p` both transforms are applied (each parameter drawn
independently); otherwise the clip is unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from asl.landmarks.layout import GROUP_INDEX, PRESENT

HANDS = ("left_hand", "right_hand")
# MediaPipe pose: wrist -> (pinky, index, thumb) of the same side
POSE_HAND_POINTS = {15: (17, 19, 21), 16: (18, 20, 22)}


@dataclass(frozen=True)
class SpatialAugmentConfig:
    p: float = 0.5
    rot_deg: float = 5.0
    hand_scale: float = 0.10

    def to_dict(self) -> dict:
        return asdict(self)


def _present(a: dict, g: str) -> np.ndarray:
    return (a["flags"][:, GROUP_INDEX[g]] & PRESENT) != 0


def apply_spatial(a: dict, theta_rad: float, scale: float) -> dict:
    """Interval arrays -> new arrays with the hand scale (about each wrist) then the rotation (about the
    origin) applied to every PRESENT frame. Pure: the input arrays are not modified."""
    out = dict(a)
    for g in HANDS:
        if g in a:
            v = np.array(a[g], copy=True)
            pres = _present(a, g)
            h = v[pres].astype(np.float64)
            v[pres] = (h[:, :1, :] + scale * (h - h[:, :1, :])).astype(v.dtype)
            out[g] = v
    if "pose" in a:
        v = np.array(a["pose"], copy=True)
        pres = _present(a, "pose")
        for w, pts in POSE_HAND_POINTS.items():
            wrist = v[pres, w:w + 1, :].astype(np.float64)
            v[np.ix_(pres, pts)] = (wrist + scale * (v[np.ix_(pres, pts)].astype(np.float64) - wrist)).astype(v.dtype)
        out["pose"] = v
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    rot = np.array([[c, -s], [s, c]])
    for g in ("pose", "face", *HANDS):
        if g in out:
            v = out[g] if out[g] is not a.get(g) else np.array(a[g], copy=True)
            pres = _present(a, g)
            v[pres, :, :2] = (v[pres, :, :2].astype(np.float64) @ rot.T).astype(v.dtype)
            out[g] = v
    return out


class SpatialAugment:
    """Callable (interval arrays) -> (augmented interval arrays); own RNG, so composing it after the temporal
    augmentation leaves the temporal draws identical to a temporal-only run with the same seed."""

    def __init__(self, cfg: SpatialAugmentConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        self.rng = np.random.default_rng([seed, 0x5A71A1])
        self.counts = {"spatial": 0, "none": 0}
        self.thetas: list[float] = []
        self.scales: list[float] = []

    def describe(self) -> dict:
        return {"type": "spatial", "seed_entropy": [self.seed, 0x5A71A1], **self.cfg.to_dict()}

    def __call__(self, a: dict) -> dict:
        if self.rng.random() >= self.cfg.p:
            self.counts["none"] += 1
            return a
        theta = float(np.deg2rad(self.rng.uniform(-self.cfg.rot_deg, self.cfg.rot_deg)))
        scale = float(self.rng.uniform(1 - self.cfg.hand_scale, 1 + self.cfg.hand_scale))
        self.counts["spatial"] += 1
        self.thetas.append(theta)
        self.scales.append(scale)
        return apply_spatial(a, theta, scale)


class ComposedAugment:
    """Temporal augmentation (unchanged, its own RNG) followed by spatial augmentation."""

    def __init__(self, temporal, spatial: SpatialAugment):
        self.temporal, self.spatial = temporal, spatial

    def describe(self) -> dict:
        return {"type": "temporal+spatial", "temporal": self.temporal.describe(), "spatial": self.spatial.describe()}

    @property
    def counts(self) -> dict:
        th, sc = np.rad2deg(np.array(self.spatial.thetas)), np.array(self.spatial.scales)
        summary = {"theta_deg_min": float(th.min()), "theta_deg_max": float(th.max()),
                   "scale_min": float(sc.min()), "scale_max": float(sc.max())} if len(th) else {}
        return {"temporal": dict(self.temporal.counts), "spatial": dict(self.spatial.counts), **summary}

    def __call__(self, a: dict) -> dict:
        return self.spatial(self.temporal(a))
