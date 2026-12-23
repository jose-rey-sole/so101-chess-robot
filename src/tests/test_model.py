"""Pruebas de humo del paquete:  python -m pytest -q tests"""
import sys
from pathlib import Path
import numpy as np
import mujoco
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "control"))
from so101_kin import SO101Kin, load_config  # noqa: E402


@pytest.fixture(scope="module")
def kin():
    return SO101Kin()


def test_fk_zero_matches_fusion(kin):
    p, R = kin.fk(np.zeros(5))
    assert np.allclose(p * 1000, [-7.06, 229.1, 150.51], atol=0.2)   # TCP en la pose cero de Fusion (mm)
    assert np.allclose(R[:, 2], [0, 1, 0], atol=0.02)                # aproxima hacia +Y


def test_joint_limits_match_fusion(kin):
    assert np.allclose(kin.lo, [-1.91986, -0.19413, -3.26667, -1.63397, -2.74715], atol=1e-4)
    assert np.allclose(kin.hi, [1.91986, 3.29653, 0.11333, 1.68215, 2.83791], atol=1e-4)


def test_ik_roundtrip(kin):
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(10):
        q = rng.uniform(kin.lo + 0.3, kin.hi - 0.3)
        p, R = kin.fk(q)
        q2, info = kin.ik_multi(p, R[:, 2], tries=6)
        if info["ok"]:
            ok += 1
            assert np.linalg.norm(kin.fk(q2)[0] - p) < 1e-3
    assert ok >= 8


def test_scene_stable_and_mass():
    cfg = load_config()
    m = mujoco.MjModel.from_xml_path(str(ROOT / "control" / cfg["model"]["scene_xml"]))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("ready").id)
    d.ctrl[:] = m.key("ready").ctrl
    for _ in range(1000):
        mujoco.mj_step(m, d)
    assert np.all(np.isfinite(d.qpos)) and abs(d.qvel[:6]).max() < 1e-2
    assert 0.5 < m.body_subtreemass[m.body("base").id] < 1.5      # kg, plausible para SO-101 + gripper + camara


def test_pick_and_place_closed_loop():
    sys.path.insert(0, str(ROOT / "control"))
    import argparse
    import sim_demo
    a = argparse.Namespace(mode="closed_loop", src="e2", dst="e4", miscal_deg=0.0, vision_noise_mm=0.5, seed=0,
                           debug=False, keep_others=False, viewer=False)
    ok, err = sim_demo.run(a)
    assert ok and err < 0.006
