import math
import pytest
from core.observation import DepthPoseSync


def test_source_time_interpolation_uses_short_yaw_path():
    sync = DepthPoseSync()
    sync.add(1_000_000_000, 0, 0, math.radians(179), 1.0)
    sync.add(1_100_000_000, 1, 2, math.radians(-179), 1.1)
    match = sync.match(1_050_000_000, now=1.1, maximum_age_s=.5)
    assert (match.x, match.y) == pytest.approx((.5, 1))
    assert abs(match.yaw) == pytest.approx(math.pi)
    assert (match.before_ns, match.after_ns) == (1_000_000_000, 1_100_000_000)


def test_no_extrapolation_stale_data_or_wide_gap():
    sync = DepthPoseSync()
    sync.add(1_000_000_000, 0, 0, 0, 1)
    assert sync.match(1_050_000_000, now=1.1, maximum_age_s=.5) is None
    assert sync.match(950_000_000, now=1.1, maximum_age_s=.5) is None
    sync.add(1_400_000_000, 1, 1, 0, 1.4)
    assert sync.match(1_200_000_000, now=1.4, maximum_age_s=.5) is None
    assert sync.match(1_000_000_000, now=2, maximum_age_s=.5) is None


def test_clock_reset_and_scene_reset_clear_previous_poses():
    sync = DepthPoseSync()
    sync.add(2_000_000_000, 4, 4, 0, 1)
    sync.add(1_000_000_000, 0, 0, 0, 1.1)
    assert sync.match(1_500_000_000, now=1.2, maximum_age_s=.5) is None
    sync.clear()
    assert sync.match(1_000_000_000, now=1.2, maximum_age_s=.5) is None


def test_duplicate_and_invalid_samples_do_not_produce_false_motion():
    sync = DepthPoseSync()
    sync.add(1_000_000_000, 0, 0, 0, 1)
    sync.add(1_000_000_000, 99, 99, 0, 1.1)
    assert sync.match(1_000_000_000, now=1.1, maximum_age_s=.5).x == 0
    with pytest.raises(ValueError):
        sync.add(1_100_000_000, float('nan'), 0, 0, 1.1)


def test_live_depth_viewer_decodes_padded_millimetres_and_ignores_bad_frames():
    import threading
    from types import SimpleNamespace
    import numpy as np
    from depth_diagnostic import Viewer

    viewer = SimpleNamespace(lock=threading.Lock(), latest=None, frames=0)
    image = SimpleNamespace(encoding='16UC1', is_bigendian=True, width=2, height=1,
                            step=6, data=b'\x03\xe8\x00\x00\x00\x00')
    Viewer.receive(viewer, image)
    assert viewer.frames == 1
    assert viewer.latest[0, 0] == pytest.approx(1.0)
    assert np.isnan(viewer.latest[0, 1])
    image.step = 2
    Viewer.receive(viewer, image)
    assert viewer.frames == 1
