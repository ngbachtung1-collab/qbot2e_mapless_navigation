"""Bounded source-time association of camera frames and Gazebo poses."""
from collections import deque
from dataclasses import dataclass
import math
import threading


@dataclass(frozen=True)
class PoseMatch:
    x: float
    y: float
    yaw: float
    before_ns: int
    after_ns: int


class DepthPoseSync:
    def __init__(self, *, maximum_gap_ns=200_000_000, capacity=256):
        if maximum_gap_ns <= 0 or capacity < 2:
            raise ValueError("invalid pose association limits")
        self.maximum_gap_ns = maximum_gap_ns
        self._poses = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def clear(self):
        with self._lock:
            self._poses.clear()

    def add(self, stamp_ns, x, y, yaw, receipt):
        if stamp_ns <= 0 or not all(math.isfinite(v) for v in (x, y, yaw, receipt)):
            raise ValueError("invalid timestamped Gazebo pose")
        with self._lock:
            if self._poses and stamp_ns < self._poses[-1][0]:
                self._poses.clear()  # Simulation clock changed epoch.
            if self._poses and stamp_ns == self._poses[-1][0]:
                return
            self._poses.append((stamp_ns, x, y, yaw, receipt))

    def match(self, stamp_ns, *, now, maximum_age_s):
        with self._lock:
            poses = tuple(self._poses)
        before = None
        for after in poses:
            if now - after[4] > maximum_age_s:
                continue
            if after[0] == stamp_ns:
                return PoseMatch(*after[1:4], stamp_ns, stamp_ns)
            if after[0] < stamp_ns:
                before = after
                continue
            if before is None or after[0] - before[0] > self.maximum_gap_ns:
                return None
            fraction = (stamp_ns - before[0]) / (after[0] - before[0])
            yaw_delta = math.atan2(math.sin(after[3] - before[3]), math.cos(after[3] - before[3]))
            return PoseMatch(before[1] + fraction * (after[1] - before[1]),
                             before[2] + fraction * (after[2] - before[2]),
                             before[3] + fraction * yaw_delta, before[0], after[0])
        return None  # Never extrapolate from a later or earlier lone pose.
