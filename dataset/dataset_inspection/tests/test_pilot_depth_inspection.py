import hashlib
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot_depth_inspection import decode_frame

class PilotDepthInspectionTests(unittest.TestCase):
    def test_decodes_32fc1_with_explicit_endianness_and_stride(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "depth.bin"
            payload = np.asarray([[1.0, 2.0]], dtype="<f4").tobytes() + b"pad!"
            path.write_bytes(payload)
            record = {"encoding": "32FC1", "is_bigendian": 0, "height": 1,
                      "width": 2, "step_bytes": 12, "payload_path": str(path),
                      "payload_sha256": hashlib.sha256(payload).hexdigest()}
            np.testing.assert_allclose(decode_frame(record), [[1.0, 2.0]])

    def test_missing_endianness_blocks_instead_of_guessing(self):
        with self.assertRaisesRegex(ValueError, "BLOCKED_DEPTH_ENDIANNESS"):
            decode_frame({"encoding": "32FC1"})

    def test_decodes_losslessly_compressed_payload(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "depth.bin.zlib"
            payload = np.asarray([[1.5, 2.5]], dtype="<f4").tobytes()
            stored = zlib.compress(payload, 1)
            path.write_bytes(stored)
            record = {"encoding": "32FC1", "is_bigendian": 0, "height": 1,
                      "width": 2, "step_bytes": 8, "payload_path": str(path),
                      "payload_sha256": hashlib.sha256(payload).hexdigest(),
                      "payload_compression": "ZLIB",
                      "payload_uncompressed_bytes": len(payload),
                      "stored_payload_sha256": hashlib.sha256(stored).hexdigest()}
            np.testing.assert_allclose(decode_frame(record), [[1.5, 2.5]])

if __name__ == "__main__": unittest.main()
