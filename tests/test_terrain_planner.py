"""Kinematic dry run of the terrain-aware gait (no physics)."""
import math

import pytest

from params import TerrainGaitConfig
from rough_gait import dry_run


@pytest.mark.parametrize("rough", [0.0, 1.0])
def test_dry_run_feet_follow_the_terrain(rough):
    g = TerrainGaitConfig(n_steps=8)
    r = dry_run(rough, gait=g)
    assert r["ik_err"] < 1e-3
    assert r["penetration"] < 2e-3
    assert r["at_limit"] == 0
    assert r["dcm_corr"] == 0.0
    assert math.degrees(r["joint_jump"]) < 5
    assert r["distance"] > 0.15
