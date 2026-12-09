import numpy as np
import pytest

from solar_inspector.analytics import (CRITICAL, OK, WARNING, health_score, loss_summary, overlap_fraction,
                                       severity, warp_boxes)
from solar_inspector.config import load_config
from solar_inspector.report import maintenance_list
from solar_inspector.tracking import ClassVote, ModeVote


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_kw_lost_uses_module_rating(cfg):
    t = cfg["defect_types"]
    assert t["bypass_diode"].kw_lost(550) == pytest.approx(0.33 * 0.55)
    # a string fault takes every module in the string down
    assert t["string_fault"].kw_lost(550) == pytest.approx(26 * 0.55)


def test_loss_summary_energy_and_money():
    econ = {"peak_sun_hours": 5.0, "performance_ratio": 0.8, "tariff_per_kwh": 0.10, "repair_days": 30}
    s = loss_summary(2.0, econ)
    assert s["daily_kwh"] == pytest.approx(8.0)
    assert s["annual_kwh"] == pytest.approx(2920.0)
    assert s["annual_money"] == pytest.approx(292.0)
    assert s["until_repair_money"] == pytest.approx(24.0)


def test_health_and_severity_thresholds():
    assert health_score([]) == 100
    assert health_score([60, 70]) == 0          # floored, never negative
    assert severity(100, 45, 85) == OK
    assert severity(80, 45, 85) == WARNING
    assert severity(40, 45, 85) == CRITICAL


def test_overlap_fraction_inside_partial_outside():
    panel = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)
    assert overlap_fraction(np.array([10, 10, 30, 30]), panel) == pytest.approx(1.0, abs=0.05)
    assert overlap_fraction(np.array([90, 10, 110, 30]), panel) == pytest.approx(0.5, abs=0.08)
    assert overlap_fraction(np.array([200, 200, 220, 220]), panel) == 0.0


def test_warp_boxes_translation():
    H = np.array([[1, 0, 5], [0, 1, -3], [0, 0, 1]], float)
    np.testing.assert_allclose(warp_boxes(np.array([[0, 0, 10, 10]]), H), [[5, -3, 15, 7]])


def test_class_vote_resists_single_frame_flip():
    v = ClassVote(3, decay=0.96)
    for _ in range(10):
        v.update(0, 0.8)
    assert v.update(2, 0.9) == 0
    m = ModeVote()
    for k in ("a", "a", "b", None):
        m.update(k)
    assert m.best == "a"


def test_maintenance_list_orders_critical_first():
    panels = [
        {"segment": "s", "panel_id": "P-001", "health": 90, "severity": OK, "defects": "", "n_defects": 0,
         "kw_lost": 0.0, "annual_loss": 0, "first_seen_s": 0},
        {"segment": "s", "panel_id": "P-002", "health": 70, "severity": WARNING, "defects": "soiling",
         "n_defects": 1, "kw_lost": 0.08, "annual_loss": 10, "first_seen_s": 1},
        {"segment": "s", "panel_id": "P-003", "health": 10, "severity": CRITICAL, "defects": "string_fault",
         "n_defects": 1, "kw_lost": 14.3, "annual_loss": 2000, "first_seen_s": 2},
    ]
    defects = [{"segment": "s", "panel_id": "P-002", "type": "soiling", "defect_id": "D-1", "kw_lost": 0.08,
                "annual_loss": 10, "first_seen_s": 1},
               {"segment": "s", "panel_id": "P-003", "type": "string_fault", "defect_id": "D-2", "kw_lost": 14.3,
                "annual_loss": 2000, "first_seen_s": 2}]
    rows = maintenance_list(panels, defects)
    assert [r["panel_id"] for r in rows] == ["P-003", "P-002"]
    assert rows[0]["priority"] == 1 and "string" in rows[0]["action"].lower()
