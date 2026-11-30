"""Give each harness launch its own Gazebo partition and ROS domain."""

import atexit
import fcntl
import os
from pathlib import Path
import uuid


def _occupied_udp_ports():
    """Avoid domains still occupied by orphaned local DDS processes."""
    ports = set()
    for name in ("udp", "udp6"):
        path = Path(f"/proc/net/{name}")
        if path.exists():
            for line in path.read_text().splitlines()[1:]:
                ports.add(int(line.split()[1].rsplit(":", 1)[1], 16))
    return ports


class RuntimeIsolation:
    """Hold a per-user domain lease until the launch and its children stop.

    File locks coordinate concurrent harness launches. A process exit releases
    the lease even after a crash. Ordinary production runs keep their domain.
    """

    def __init__(self):
        self.run_id = uuid.uuid4().hex
        self.partition = f"qbot2e-real-test-{self.run_id}"
        self._lease = None
        directory = Path(f"/tmp/qbot2e-real-test-domains-{os.getuid()}")
        directory.mkdir(mode=0o700, exist_ok=True)
        # Stay within the Linux DDS domain range, away from the default domain.
        start = int(self.run_id[:8], 16) % 100
        occupied = _occupied_udp_ports()
        for offset in range(100):
            domain = 101 + (start + offset) % 100
            if str(domain) == os.environ.get("ROS_DOMAIN_ID", "0"):
                continue
            port_base = 7400 + 250 * domain
            if any(port_base <= port < port_base + 250 for port in occupied):
                continue
            lease = (directory / f"{domain}.lock").open("a+")
            try:
                fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lease.close()
                continue
            self._lease = lease
            self.domain_id = domain
            atexit.register(self.release)
            return
        raise RuntimeError("No free real_test ROS domain; close a previous harness launch")

    def release(self):
        if self._lease is not None:
            self._lease.close()
            self._lease = None

    def environment(self):
        return {
            "GZ_PARTITION": self.partition,
            # Older Gazebo components may still consult this alias.
            "IGN_PARTITION": self.partition,
            "ROS_DOMAIN_ID": str(self.domain_id),
        }
