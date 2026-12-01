
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from app.fusion import fuse_mean, fuse_weighted, FusionBuffer
from app.quality import MIN_QUALITY


print("=" * 50)
print("PHASE 12 - FUSION TESTING")
print("=" * 50)

print("\nMIN_QUALITY:", MIN_QUALITY)

# Similar embeddings representing the same person
e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
e2 = np.array([0.99, 0.1, 0.0], dtype=np.float32)
e3 = np.array([0.98, 0.0, 0.1], dtype=np.float32)


# TEST 1: Empty input
print("\nTEST 1: Empty input")

assert fuse_mean([]) is None
assert fuse_weighted([], []) is None

print("TEST 1 PASSED")


# TEST 2: Mean fusion
print("\nTEST 2: Mean fusion")

mean_result = fuse_mean([e1, e2])

print("Result:", mean_result)
print("Norm:", np.linalg.norm(mean_result))

assert mean_result is not None
assert np.isclose(np.linalg.norm(mean_result), 1.0)

print("TEST 2 PASSED")


# TEST 3: Quality-weighted fusion
print("\nTEST 3: Weighted fusion")

qualities = [0.1, 0.9, 0.8]

weighted_result = fuse_weighted(
    [e1, e2, e3],
    qualities,
    min_quality=0.5
)

# Manually calculate expected weighted result
expected_raw = (0.9 * e2) + (0.8 * e3)
expected_result = expected_raw / np.linalg.norm(expected_raw)

print("Actual:", weighted_result)
print("Expected:", expected_result)
print("Norm:", np.linalg.norm(weighted_result))

assert weighted_result is not None
assert np.allclose(weighted_result, expected_result)
assert np.isclose(np.linalg.norm(weighted_result), 1.0)

print("TEST 3 PASSED")


# TEST 4: FusionBuffer
print("\nTEST 4: FusionBuffer")

buffer = FusionBuffer()

buffer.add(e1, 0.9)
buffer.add(e2, 0.8)
buffer.add(e3, 0.9)

print("Good frames:", buffer.n_good())
print("Ready:", buffer.ready())
print("Fused:", buffer.fused())

assert buffer.n_good() == 3
assert buffer.ready()
assert buffer.fused() is not None

print("TEST 4 PASSED")


# TEST 5: Buffer reset
print("\nTEST 5: Buffer reset")

buffer.reset()

print("Good frames after reset:", buffer.n_good())
print("Ready after reset:", buffer.ready())

assert buffer.n_good() == 0
assert not buffer.ready()

print("TEST 5 PASSED")


print("\n" + "=" * 50)
print("ALL FUSION TESTS PASSED SUCCESSFULLY!")
print("=" * 50)
