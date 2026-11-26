"""E4 spatial augmentation: geometric invariants, presence handling, determinism and composition."""
import numpy as np
import pytest

from asl.landmarks.layout import GROUP_INDEX, PRESENT
from asl.sequences.augment import TemporalAugment, TemporalAugmentConfig
from asl.sequences.spatial_augment import (ComposedAugment, SpatialAugment, SpatialAugmentConfig, apply_spatial)


def clip(n=12, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    pose = rng.normal(0, 0.5, (n, 33, 3)).astype(dtype)
    pose[:, 11, :2], pose[:, 12, :2] = (0.5, 0.0), (-0.5, 0.0)   # normalized shoulders
    a = {"pose": pose, "left_hand": rng.normal(0, 0.3, (n, 21, 3)).astype(dtype),
         "right_hand": rng.normal(0, 0.3, (n, 21, 3)).astype(dtype),
         "pose_vis": rng.uniform(0, 1, (n, 33)).astype(dtype),
         "flags": np.full((n, 4), PRESENT | 1, np.uint8)}
    absent = slice(0, 3)                                           # left hand missing in the first frames
    a["left_hand"][absent] = 0.0
    a["flags"][absent, GROUP_INDEX["left_hand"]] = 0
    return a


def pairwise(h):
    return np.linalg.norm(h[:, :, None, :] - h[:, None, :, :], axis=-1)


def test_identity():
    a = clip()
    b = apply_spatial(a, 0.0, 1.0)
    for k in a:
        np.testing.assert_allclose(b[k], a[k], atol=1e-6)


def test_invariants():
    a = clip()
    b = apply_spatial(a, np.deg2rad(5.0), 1.1)
    # shoulders: centre stays at the origin, 2D width stays 1 (consistent with the per-frame normalization)
    sh = b["pose"][:, [11, 12], :2].astype(np.float64)
    np.testing.assert_allclose(sh.mean(axis=1), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1), 1.0, atol=1e-6)
    # handshape: all pairwise distances scale by exactly s (similarity transform) in present frames
    pres = slice(3, None)
    for g in ("left_hand", "right_hand"):
        np.testing.assert_allclose(pairwise(b[g][pres]), 1.1 * pairwise(a[g][pres]), rtol=1e-4, atol=1e-5)
    # absent frames stay exactly 0; flags and visibility untouched; input not mutated
    assert (b["left_hand"][:3] == 0).all()
    assert (b["flags"] == a["flags"]).all() and (b["pose_vis"] == a["pose_vis"]).all()
    assert not np.shares_memory(b["pose"], a["pose"])
    np.testing.assert_array_equal(a["pose"][:, 11, :2], np.tile([0.5, 0.0], (len(a["flags"]), 1)))


def test_rotation_preserves_motion_direction():
    a = clip()
    b = apply_spatial(a, np.deg2rad(5.0), 1.0)
    va = np.diff(a["right_hand"][:, 0, :2], axis=0)
    vb = np.diff(b["right_hand"][:, 0, :2], axis=0)
    cos = (va * vb).sum(1) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1))
    assert (cos > np.cos(np.deg2rad(5.01))).all()      # every step turned by 5 deg, none reversed
    np.testing.assert_allclose(b["right_hand"][..., 2], a["right_hand"][..., 2], atol=1e-6)  # z unchanged


def test_pose_finger_points_follow_hand_scale():
    a = clip()
    b = apply_spatial(a, 0.0, 0.9)
    for w, pts in ((15, (17, 19, 21)), (16, (18, 20, 22))):
        d_a = a["pose"][:, list(pts)] - a["pose"][:, w:w + 1]
        d_b = b["pose"][:, list(pts)] - b["pose"][:, w:w + 1]
        np.testing.assert_allclose(d_b, 0.9 * d_a, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(b["pose"][:, :15], a["pose"][:, :15], atol=1e-6)


def test_ranges_and_determinism():
    cfg = SpatialAugmentConfig(p=1.0)
    x, y = SpatialAugment(cfg, 1), SpatialAugment(cfg, 1)
    for _ in range(200):
        a = clip()
        np.testing.assert_array_equal(x(a)["pose"], y(a)["pose"])
    th = np.rad2deg(x.thetas)
    assert th.min() >= -5.0 and th.max() <= 5.0 and min(x.scales) >= 0.9 and max(x.scales) <= 1.1


def test_composition_keeps_temporal_draws():
    t_only = TemporalAugment(TemporalAugmentConfig(), seed=3)
    comp = ComposedAugment(TemporalAugment(TemporalAugmentConfig(), seed=3), SpatialAugment(SpatialAugmentConfig(), 3))
    for i in range(100):
        a = clip(seed=i)
        assert len(t_only(a)["flags"]) == len(comp(a)["flags"])
    assert t_only.counts == comp.counts["temporal"]


@pytest.mark.parametrize("p", [0.0])
def test_p_zero_is_identity(p):
    aug = SpatialAugment(SpatialAugmentConfig(p=p), 0)
    a = clip()
    assert aug(a) is a
