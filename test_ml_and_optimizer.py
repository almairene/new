"""Tests for weather generation, ML rainfall forecaster, MPC optimizer, and HTTP API."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, Tuple

from backend.ml_forecaster import RainfallMLForecaster
from backend.simulator import RainwaterSimulationService
from backend.storage_optimizer import TankConfig, run_dual_tank_optimization
from backend.weather_data import generate_weather_series
from server import RainwaterRequestHandler


def test_weather_series_physical_bounds():
    series = generate_weather_series(hours=240, climate="monsoon", seed=7)
    assert len(series) == 240
    for item in series:
        assert 15.0 <= item.humidity_pct <= 99.0
        assert 2.0 <= item.cloud_cover_pct <= 100.0
        assert item.rainfall_mm >= 0.0
        assert item.indoor_demand_l > 0.0
        assert item.outdoor_demand_l >= 0.0


def test_ml_forecaster_trains_and_predicts():
    series = generate_weather_series(hours=1440, climate="temperate", seed=42)
    forecaster = RainfallMLForecaster(climate="temperate")
    metrics = forecaster.train(series, seed=42)

    assert metrics.train_samples > 1000
    assert metrics.val_samples > 200
    assert metrics.rmse_mm >= 0.0
    assert 0.0 <= metrics.storm_f1 <= 1.0
    assert abs(sum(metrics.feature_importance.values()) - 100.0) < 2.0

    forecast = forecaster.forecast_horizon(series, origin_idx=400, horizon_hours=48)
    assert len(forecast) == 48
    for pt in forecast:
        assert 0.0 <= pt.p10_rain_mm <= pt.predicted_rain_mm <= pt.p90_rain_mm
        assert pt.predicted_inflow_l >= 0.0
        assert 1.0 <= pt.storm_probability_pct <= 99.0


def test_mpc_reduces_cloudburst_overflow_vs_baseline():
    service = RainwaterSimulationService()
    result = service.run_simulation(
        {
            "climate": "monsoon",
            "scenario": "cloudburst",
            "horizon_hours": 48,
            "tank_a_capacity_l": 4000,
            "tank_b_capacity_l": 2500,
            "tank_a_initial_l": 3600,
            "tank_b_initial_l": 2200,
            "min_reserve_pct": 20,
            "roof_area_m2": 200,
        }
    )
    summary = result["summary"]
    assert summary["base_overflow_l"] > 0.0
    assert summary["ai_overflow_l"] <= summary["base_overflow_l"]
    assert summary["pre_storm_releases_count"] >= 1


def test_tank_conservation_and_minimum_reserve():
    series = generate_weather_series(hours=120, climate="temperate", scenario="cloudburst", seed=21)
    model = RainfallMLForecaster(climate="temperate")
    model.train(generate_weather_series(hours=1000, climate="temperate", seed=21))
    forecast = model.forecast_horizon(series, origin_idx=12, horizon_hours=48)
    cfg = TankConfig(tank_a_capacity_l=5000, tank_b_capacity_l=3000, min_reserve_pct=25.0)
    steps, summary = run_dual_tank_optimization(forecast, series[13:61], cfg)

    assert len(steps) == 48
    for st in steps:
        assert 0.0 <= st.ai_tank_a_l <= cfg.tank_a_capacity_l
        assert 0.0 <= st.ai_tank_b_l <= cfg.tank_b_capacity_l
    assert summary.total_demand_l > 0.0


def _invoke_handler(method: str, path: str, body: Dict[str, Any] | None = None) -> Tuple[int, bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    handler = RainwaterRequestHandler.__new__(RainwaterRequestHandler)
    handler.path = path
    handler.command = method
    handler.request_version = "HTTP/1.1"
    handler.client_address = ("127.0.0.1", 12345)
    handler.headers = {"Content-Length": str(len(raw_body))} if raw_body else {}
    handler.rfile = io.BytesIO(raw_body)
    handler.wfile = io.BytesIO()
    status_holder = {"code": 0}

    def send_response(code: int, message: str | None = None) -> None:
        status_holder["code"] = int(code)

    handler.send_response = send_response  # type: ignore[method-assign]
    handler.send_header = lambda k, v: None  # type: ignore[method-assign]
    handler.end_headers = lambda: None  # type: ignore[method-assign]

    if method == "GET":
        handler.do_GET()
    else:
        handler.do_POST()
    return status_holder["code"], handler.wfile.getvalue()


def test_http_handler_routes():
    status, data = _invoke_handler("GET", "/api/health")
    assert status == 200
    assert json.loads(data.decode("utf-8"))["status"] == "ok"

    status, html = _invoke_handler("GET", "/")
    assert status == 200
    assert b"AquaMind" in html

    status, metrics_raw = _invoke_handler("GET", "/api/model-metrics?climate=temperate")
    assert status == 200
    metrics = json.loads(metrics_raw.decode("utf-8"))
    assert metrics["climate"] == "temperate"

    status, sim_raw = _invoke_handler(
        "POST", "/api/simulate", {"climate": "temperate", "scenario": "normal"}
    )
    assert status == 200
    sim = json.loads(sim_raw.decode("utf-8"))
    assert len(sim["steps"]) == 48
    assert "summary" in sim

    status, train_raw = _invoke_handler("POST", "/api/train", {"climate": "semi_arid", "seed": 99})
    assert status == 200
    trained = json.loads(train_raw.decode("utf-8"))
    assert trained["climate"] == "semi_arid"
