"""End-to-end simulation orchestrator connecting weather, ML forecasting, and MPC."""

from __future__ import annotations

from typing import Dict, Optional

from .ml_forecaster import ModelMetrics, RainfallMLForecaster
from .storage_optimizer import TankConfig, run_dual_tank_optimization
from .weather_data import CLIMATE_PROFILES, generate_weather_series


class RainwaterSimulationService:
    """Manages trained ML models per climate and executes interactive simulations."""

    def __init__(self) -> None:
        self._models: Dict[str, RainfallMLForecaster] = {}

    def get_or_train_model(
        self,
        climate: str = "temperate",
        force_retrain: bool = False,
        seed: int = 42,
    ) -> RainfallMLForecaster:
        if climate not in CLIMATE_PROFILES:
            raise ValueError(f"Unsupported climate: {climate}")
        if force_retrain or climate not in self._models:
            model = RainfallMLForecaster(climate=climate)
            train_series = generate_weather_series(hours=2160, climate=climate, seed=seed)
            model.train(train_series, seed=seed)
            self._models[climate] = model
        return self._models[climate]

    def get_metrics(self, climate: str = "temperate") -> ModelMetrics:
        model = self.get_or_train_model(climate=climate)
        assert model.metrics is not None
        return model.metrics

    def run_simulation(self, payload: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        params = payload or {}
        climate = str(params.get("climate", "temperate"))
        scenario = str(params.get("scenario", "normal"))
        horizon_hours = int(params.get("horizon_hours", 48))
        horizon_hours = max(24, min(72, horizon_hours))
        seed = int(params.get("seed", 107))
        residents = max(1, min(12, int(params.get("residents", 4))))
        garden_area_m2 = max(0.0, min(500.0, float(params.get("garden_area_m2", 80.0))))

        tank_cfg = TankConfig(
            roof_area_m2=max(20.0, min(1000.0, float(params.get("roof_area_m2", 160.0)))),
            runoff_coeff=max(0.4, min(0.98, float(params.get("runoff_coeff", 0.85)))),
            first_flush_mm=max(0.0, min(5.0, float(params.get("first_flush_mm", 1.2)))),
            tank_a_capacity_l=max(500.0, min(25000.0, float(params.get("tank_a_capacity_l", 5000.0)))),
            tank_b_capacity_l=max(500.0, min(25000.0, float(params.get("tank_b_capacity_l", 3000.0)))),
            tank_a_initial_l=max(0.0, float(params.get("tank_a_initial_l", 3400.0))),
            tank_b_initial_l=max(0.0, float(params.get("tank_b_initial_l", 2100.0))),
            min_reserve_pct=max(5.0, min(60.0, float(params.get("min_reserve_pct", 20.0)))),
            max_pre_release_rate_lph=max(50.0, min(1500.0, float(params.get("max_pre_release_rate_lph", 320.0)))),
            mains_cost_per_1000l=max(0.5, min(15.0, float(params.get("mains_cost_per_1000l", 2.80)))),
        )

        model = self.get_or_train_model(climate=climate)
        sim_hours = 240
        series = generate_weather_series(
            hours=sim_hours,
            climate=climate,
            seed=seed,
            residents=residents,
            garden_area_m2=garden_area_m2,
            scenario=scenario,
        )

        # Pick an origin right ahead of meaningful weather activity
        if scenario == "cloudburst":
            origin_idx = 14
        elif scenario == "drought":
            origin_idx = 24
        else:
            origin_idx = 24
            best_rain = -1.0
            for candidate in range(18, sim_hours - horizon_hours - 2):
                window_rain = sum(
                    series[candidate + k].rainfall_mm for k in range(1, min(36, horizon_hours))
                )
                if window_rain > best_rain and window_rain >= 6.0:
                    best_rain = window_rain
                    origin_idx = candidate
                    break

        forecast_points = model.forecast_horizon(
            series=series,
            origin_idx=origin_idx,
            horizon_hours=horizon_hours,
            roof_area_m2=tank_cfg.roof_area_m2,
            runoff_coeff=tank_cfg.runoff_coeff,
            first_flush_mm=tank_cfg.first_flush_mm,
        )

        weather_slice = series[origin_idx + 1 : origin_idx + 1 + len(forecast_points)]
        steps, summary = run_dual_tank_optimization(
            forecast_points=forecast_points,
            weather_slice=weather_slice,
            config=tank_cfg,
        )

        origin_weather = series[origin_idx].to_dict()
        assert model.metrics is not None

        return {
            "climate": climate,
            "scenario": scenario,
            "horizon_hours": horizon_hours,
            "seed": seed,
            "residents": residents,
            "garden_area_m2": garden_area_m2,
            "config": tank_cfg.to_dict(),
            "origin_weather": origin_weather,
            "model_metrics": model.metrics.to_dict(),
            "summary": summary.to_dict(),
            "forecast": [fp.to_dict() for fp in forecast_points],
            "steps": [st.to_dict() for st in steps],
        }
