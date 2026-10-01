"""The host and the device place a point on the chart with one closed form.

The tolerance on a residual assumes that both engines map the three squared
distances to a chart position and a residual with the same float64 operations,
so that only their inputs differ.  The device multiplies by inverse matrices it
computes once per chart.  The host must do the same, and then the two agree bit
for bit on the same squared distances.

The device's operations are written out here in the order its kernel performs
them, rather than imported, so that this test runs without a device.
"""
from __future__ import annotations

import math

import numpy as np

from hifuku.anchor_triangle import AnchorTriangle, barycentric_from_squared


def _device_closed_form(s1_sq, s2_sq, s3_sq, triangle):
    """The operations of ``gpu_walk._barycentric_device``, in its order."""
    P1, P2, P3 = triangle.P1, triangle.P2, triangle.P3
    A_inv = np.linalg.inv(2.0 * np.array([P2 - P1, P3 - P1])).ravel()
    rhs_off = np.array([float(np.dot(P2, P2) - np.dot(P1, P1)),
                        float(np.dot(P3, P3) - np.dot(P1, P1))])
    Mbary_inv = np.linalg.inv(np.column_stack([P1 - P3, P2 - P3])).ravel()
    rhs0 = rhs_off[0] - (s2_sq - s1_sq)
    rhs1 = rhs_off[1] - (s3_sq - s1_sq)
    Xu = A_inv[0] * rhs0 + A_inv[1] * rhs1
    Xv = A_inv[2] * rhs0 + A_inv[3] * rhs1
    dXu = Xu - P3[0]
    dXv = Xv - P3[1]
    lam1 = Mbary_inv[0] * dXu + Mbary_inv[1] * dXv
    lam2 = Mbary_inv[2] * dXu + Mbary_inv[3] * dXv
    c = Xu * Xu + Xv * Xv - s1_sq
    neg_c = -c
    z = math.sqrt(neg_c if neg_c > 0.0 else 0.0)
    return float(lam1), float(lam2), z


def _triangle():
    """An anchor triangle with the first anchor at the origin, as charts build."""
    tri = AnchorTriangle.__new__(AnchorTriangle)
    tri.P1 = np.array([0.0, 0.0])
    tri.P2 = np.array([0.8137, 0.0])
    tri.P3 = np.array([0.3291, 0.6874])
    return tri


def test_the_host_and_the_device_closed_forms_agree_bit_for_bit():
    tri = _triangle()
    rng = np.random.default_rng(11)
    for _ in range(200):
        s1_sq, s2_sq, s3_sq = (float(x) for x in rng.uniform(0.0, 1.5, size=3))
        lam1, lam2, z = _device_closed_form(s1_sq, s2_sq, s3_sq, tri)
        lambdas, z_host = barycentric_from_squared(s1_sq, s2_sq, s3_sq, tri)
        assert (float(lambdas[0]), float(lambdas[1])) == (lam1, lam2)
        assert z_host == z
