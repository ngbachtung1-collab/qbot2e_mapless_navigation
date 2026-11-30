#!/usr/bin/env python3
"""Evaluation ROS entry point and legacy module identity."""
import sys
import evaluate as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
