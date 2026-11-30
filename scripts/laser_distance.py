"""Validate and associate reward-only laser scans using simulation timestamps."""
from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LaserMinimum:
    stamp_ns: int
    valid: bool
    minimum_range_m: float | None
    status: str


def extract_laser_minimum(scan) -> LaserMinimum:
    stamp = 0
    try:
        stamp = int(scan.header.stamp.sec) * 1_000_000_000 + int(scan.header.stamp.nanosec)
        low, high = float(scan.range_min), float(scan.range_max)
        ranges = list(scan.ranges)
        angle_min = float(scan.angle_min)
        angle_max = float(scan.angle_max)
        angle_increment = float(scan.angle_increment)
        if (stamp <= 0 or not (math.isfinite(low) and math.isfinite(high) and 0 < low < high)
                or len(ranges) != 360 or not math.isclose(angle_min, -math.pi / 2, abs_tol=1e-3)
                or not math.isclose(angle_max, math.pi / 2, abs_tol=1e-3)
                or not math.isclose(angle_increment * (len(ranges) - 1), math.pi, abs_tol=1e-3)):
            raise ValueError('invalid metadata')
        hits = []
        no_hit = 0
        invalid = 0
        for sample in ranges:
            value = float(sample)
            if math.isinf(value) and value > 0:
                no_hit += 1
            elif math.isfinite(value) and 0 < value and low <= value <= high:
                hits.append(value)
            else:
                invalid += 1
        if hits:
            return LaserMinimum(stamp, True, min(hits), 'hit')
        if no_hit == len(ranges):
            return LaserMinimum(stamp, True, high, 'no_hit')
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return LaserMinimum(stamp, False, None, 'invalid')


class LaserBuffer:
    def __init__(self, tolerance_s=0.15):
        if not math.isfinite(tolerance_s) or tolerance_s <= 0:
            raise ValueError('laser tolerance must be finite and positive')
        self.tolerance_ns = int(tolerance_s * 1e9)
        self._scans = deque(maxlen=64)
        self._minimum_stamp_ns = 0

    def reset(self, minimum_stamp_ns=0):
        self._scans.clear()
        self._minimum_stamp_ns = int(minimum_stamp_ns)

    def add(self, scan):
        result = extract_laser_minimum(scan)
        if result.stamp_ns > self._minimum_stamp_ns:
            if self._scans and result.stamp_ns < self._scans[-1].stamp_ns:
                self._scans.clear()
            self._scans.append(result)
        return result

    def diagnostic(self, stamp_ns):
        """Summarize timestamp evidence without changing synchronization policy."""
        return {"observation_stamp_ns": int(stamp_ns), "tolerance_ns": self.tolerance_ns,
                "minimum_stamp_ns": self._minimum_stamp_ns,
                "recent_scans": [{"stamp_ns": scan.stamp_ns, "status": scan.status,
                                  "valid": scan.valid} for scan in list(self._scans)[-8:]]}

    def match(self, stamp_ns):
        # Only use scans at or before the observation. This avoids a future
        # measurement changing the reward for a completed action.
        eligible = [s for s in self._scans if 0 <= stamp_ns - s.stamp_ns <= self.tolerance_ns]
        result = max(eligible, key=lambda s: s.stamp_ns) if eligible else None
        return result if result is not None and result.valid else None
