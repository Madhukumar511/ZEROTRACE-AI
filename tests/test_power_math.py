"""Unit tests for energy, power conversion, trapezoid integral, and spike maths."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.power import (
    compute_counter_energy_j,
    compute_discrepancy_pct,
    compute_net_energy_j,
    integrate_trapezoid,
    is_counter_plausible,
    is_power_spike,
    mj_to_joules,
    mw_to_watts,
)


def test_mw_to_watts_and_mj_to_joules():
    assert math.isclose(mw_to_watts(80000), 80.0, rel_tol=1e-9)
    assert math.isclose(mw_to_watts(12345), 12.345, rel_tol=1e-9)
    assert math.isclose(mj_to_joules(2500), 2.5, rel_tol=1e-9)


def test_trapezoid_constant_100w_for_10s():
    ts = [0.0, 2.5, 5.0, 7.5, 10.0]
    pw = [100.0] * len(ts)
    energy = integrate_trapezoid(ts, pw)
    assert energy is not None
    assert math.isclose(energy, 1000.0, rel_tol=1e-9)


def test_trapezoid_linear_ramp_analytic_area():
    # Ramp from 20 W at t=0 to 80 W at t=6 -> analytic area = 0.5*(20+80)*6 = 300 J
    ts = [0.0, 1.0, 3.5, 6.0]
    pw = [20.0 + 10.0 * t for t in ts]
    energy = integrate_trapezoid(ts, pw)
    assert energy is not None
    assert math.isclose(energy, 300.0, rel_tol=1e-9)


def test_trapezoid_non_uniform_timestamps():
    # Segment 1: [0, 1] avg 20 W -> 20 J
    # Segment 2: [1, 4] avg (30 + 50)/2 = 40 W * 3 s = 120 J
    # Total = 140 J
    ts = [0.0, 1.0, 4.0]
    pw = [10.0, 30.0, 50.0]
    energy = integrate_trapezoid(ts, pw)
    assert energy is not None
    assert math.isclose(energy, 140.0, rel_tol=1e-9)


def test_trapezoid_empty_and_single_sample_return_unavailable():
    assert integrate_trapezoid([], []) is None
    assert integrate_trapezoid([0.0], [50.0]) is None
    assert integrate_trapezoid([1.0, 1.0], [50.0, 50.0]) is None
    assert integrate_trapezoid([0.0, 1.0], [50.0]) is None


def test_counter_net_and_discrepancy_maths():
    assert math.isclose(compute_counter_energy_j(10000, 35500), 25.5, rel_tol=1e-9)
    assert compute_counter_energy_j(None, 5000) is None
    assert compute_counter_energy_j(5000, 4000) is None

    net = compute_net_energy_j(gross_j=500.0, idle_power_w=10.0, duration_s=20.0)
    assert net is not None and math.isclose(net, 300.0, rel_tol=1e-9)
    assert compute_net_energy_j(None, 10.0, 20.0) is None

    disc = compute_discrepancy_pct(counter_j=100.0, integrated_j=110.0)
    assert disc is not None and math.isclose(disc, 10.0, rel_tol=1e-9)
    assert compute_discrepancy_pct(0.0, 10.0) is None


def test_power_spike_filter():
    # Cold D3 wake-up glitch observed on RTX 4050 (~590 W on an 80 W GPU)
    assert is_power_spike(590.0, enforced_power_limit_w=80.0) is True
    assert is_power_spike(79.5, enforced_power_limit_w=80.0) is False


def test_counter_plausibility_guard():
    # Normal 50 W average within 80 W TDP passes
    ok, reason = is_counter_plausible(
        counter_j=2000.0,
        duration_s=40.0,
        enforced_power_limit_w=80.0,
        idle_counter_implied_w=12.0,
    )
    assert ok is True and reason == ""

    # Benchmark counter > 1.05 * 80 W (101 W observed on RTX 4050) fails
    ok_bench, reason_bench = is_counter_plausible(
        counter_j=4040.0,
        duration_s=40.0,
        enforced_power_limit_w=80.0,
        idle_counter_implied_w=12.0,
    )
    assert ok_bench is False and "101.0 W" in reason_bench

    # Idle counter > 1.05 * 80 W (250 W observed on RTX 4050) fails even if benchmark looks lower
    ok_idle, reason_idle = is_counter_plausible(
        counter_j=3000.0,
        duration_s=40.0,
        enforced_power_limit_w=80.0,
        idle_counter_implied_w=250.0,
    )
    assert ok_idle is False and "250.0 W" in reason_idle

    # Cross-check divergence > 25% vs 100ms trapezoid fails even when counter <= 1.05 * TDP
    # (catches the ~4500 J vs ~1833 J bug observed in earlier runs)
    ok_div, reason_div = is_counter_plausible(
        counter_j=4500.0,
        duration_s=55.0,
        enforced_power_limit_w=80.0,
        idle_counter_implied_w=10.0,
        integrated_j=1833.0,
    )
    assert ok_div is False and "crosscheck divergence" in reason_div

    # Within 25% cross-check and <= 1.05 * TDP passes
    ok_match, reason_match = is_counter_plausible(
        counter_j=2000.0,
        duration_s=40.0,
        enforced_power_limit_w=80.0,
        idle_counter_implied_w=10.0,
        integrated_j=1850.0,
    )
    assert ok_match is True and reason_match == ""
