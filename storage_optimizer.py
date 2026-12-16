"""AI Model Predictive Control (MPC) Dual-Tank Storage Optimizer.

Controls a smart residential dual-tank rainwater harvesting setup:
- Tank A (Primary Filtered Cistern): Indoor non-potable/filtered supply
  (toilets, laundry, filtered household utility). Highest water quality priority.
- Tank B (Secondary Utility & Surge Buffer Tank): Garden irrigation, exterior
  wash, and proactive stormwater detention buffer.

Uses the rolling ML rainfall & inflow forecast (including P90 storm surge risk)
to schedule proactive pre-storm controlled releases and smart demand routing,
comparing directly against a conventional rule-based tank controller.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple

from .ml_forecaster import ForecastPoint
from .weather_data import WeatherHour


@dataclass
class TankConfig:
    roof_area_m2: float = 160.0
    runoff_coeff: float = 0.85
    first_flush_mm: float = 1.2
    tank_a_capacity_l: float = 5000.0
    tank_b_capacity_l: float = 3000.0
    tank_a_initial_l: float = 3200.0
    tank_b_initial_l: float = 1800.0
    min_reserve_pct: float = 20.0
    max_pre_release_rate_lph: float = 320.0
    mains_cost_per_1000l: float = 2.80

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class SimulationStep:
    lead_hour: int
    hour_of_day: int
    predicted_rain_mm: float
    p90_rain_mm: float
    actual_rain_mm: float
    storm_probability_pct: float
    inflow_l: float
    first_flush_diverted_l: float
    indoor_demand_l: float
    outdoor_demand_l: float
    # AI MPC state
    ai_tank_a_l: float
    ai_tank_b_l: float
    ai_pre_release_l: float
    ai_overflow_l: float
    ai_mains_backup_l: float
    ai_action: str
    ai_reason: str
    # Baseline state
    base_tank_a_l: float
    base_tank_b_l: float
    base_overflow_l: float
    base_mains_backup_l: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class OptimizationSummary:
    total_rain_mm: float
    total_inflow_l: float
    total_first_flush_l: float
    total_demand_l: float
    ai_rain_utilized_l: float
    base_rain_utilized_l: float
    ai_overflow_l: float
    base_overflow_l: float
    overflow_reduction_pct: float
    ai_mains_backup_l: float
    base_mains_backup_l: float
    mains_saved_l: float
    cost_saved_usd: float
    ai_self_sufficiency_pct: float
    base_self_sufficiency_pct: float
    pre_storm_releases_count: int
    peak_ai_utilization_pct: float

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def _route_inflow_and_demand(
    tank_a: float,
    tank_b: float,
    inflow: float,
    indoor_demand: float,
    outdoor_demand: float,
    cap_a: float,
    cap_b: float,
    pre_release: float,
) -> Tuple[float, float, float, float]:
    """Advance dual-tank mass balance for one hour.

    Returns (new_tank_a, new_tank_b, uncontrolled_overflow_l, mains_backup_l).
    """
    # 1. Apply proactive controlled pre-release from Tank B (detention buffer)
    tank_b = max(0.0, tank_b - pre_release)

    # 2. Fill Tank A first (clean filtered rainwater), cascade excess to Tank B
    tank_a += inflow
    if tank_a > cap_a:
        cascade = tank_a - cap_a
        tank_a = cap_a
        tank_b += cascade

    overflow = 0.0
    if tank_b > cap_b:
        overflow = tank_b - cap_b
        tank_b = cap_b

    # 3. Serve indoor demand from Tank A, falling back to mains if empty
    mains_backup = 0.0
    if tank_a >= indoor_demand:
        tank_a -= indoor_demand
    else:
        shortfall = indoor_demand - tank_a
        tank_a = 0.0
        mains_backup += shortfall

    # 4. Serve outdoor/irrigation demand from Tank B, then Tank A surplus, then mains
    if tank_b >= outdoor_demand:
        tank_b -= outdoor_demand
    else:
        rem_out = outdoor_demand - tank_b
        tank_b = 0.0
        reserve_floor = 0.15 * cap_a
        if tank_a - reserve_floor >= rem_out:
            tank_a -= rem_out
        else:
            avail = max(0.0, tank_a - reserve_floor)
            tank_a -= avail
            mains_backup += rem_out - avail

    return tank_a, tank_b, overflow, mains_backup


def run_dual_tank_optimization(
    forecast_points: Sequence[ForecastPoint],
    weather_slice: Sequence[WeatherHour],
    config: TankConfig,
) -> Tuple[List[SimulationStep], OptimizationSummary]:
    """Simulate AI MPC dual-tank control alongside a naive baseline controller."""
    ai_a = min(config.tank_a_capacity_l, max(0.0, config.tank_a_initial_l))
    ai_b = min(config.tank_b_capacity_l, max(0.0, config.tank_b_initial_l))
    base_a = ai_a
    base_b = ai_b

    total_cap = config.tank_a_capacity_l + config.tank_b_capacity_l
    min_reserve_total = (config.min_reserve_pct / 100.0) * total_cap

    steps: List[SimulationStep] = []

    tot_rain = 0.0
    tot_inflow = 0.0
    tot_ff = 0.0
    tot_demand = 0.0
    ai_overflow_sum = 0.0
    base_overflow_sum = 0.0
    ai_mains_sum = 0.0
    base_mains_sum = 0.0
    pre_release_count = 0
    peak_ai_pct = 0.0

    n = min(len(forecast_points), len(weather_slice))
    for i in range(n):
        fp = forecast_points[i]
        wh = weather_slice[i]
        inflow = fp.actual_inflow_l
        indoor_d = wh.indoor_demand_l
        outdoor_d = wh.outdoor_demand_l
        demand = indoor_d + outdoor_d

        # --- AI Model Predictive Control Lookahead (next 12 hours) ---
        lookahead = forecast_points[i : min(n, i + 12)]
        look_weather = weather_slice[i : min(n, i + 12)]

        # Use risk-weighted forecast (65% P50 + 35% P90) for flood/overflow prevention
        expected_inflow_12h = sum(
            0.65 * p.predicted_inflow_l + 0.35 * p.p90_inflow_l for p in lookahead
        )
        expected_demand_12h = sum(w.indoor_demand_l + w.outdoor_demand_l for w in look_weather)
        max_storm_prob = max((p.storm_probability_pct for p in lookahead), default=0.0)

        current_total = ai_a + ai_b
        projected_net = current_total + expected_inflow_12h - expected_demand_12h
        projected_excess = max(0.0, projected_net - total_cap)

        # Keep minimum drought reserve across Tank A + Tank B
        releasable_from_b = max(0.0, ai_b - max(0.0, min_reserve_total - ai_a))

        pre_release = 0.0
        action = "HARVEST_NORMAL"
        reason = "Balanced storage; capturing roof runoff into Tank A."

        if fp.first_flush_diverted_l > 5.0 and inflow < 5.0:
            action = "FIRST_FLUSH_DIVERT"
            reason = f"Diverting {fp.first_flush_diverted_l:.0f} L contaminated first-flush runoff."
        elif projected_excess > 120.0 and releasable_from_b > 40.0 and max_storm_prob >= 45.0:
            # Spread controlled pre-storm release over remaining lead hours before storm peak
            pre_release = min(
                config.max_pre_release_rate_lph,
                releasable_from_b,
                projected_excess / 4.0,
            )
            if pre_release >= 15.0:
                pre_release_count += 1
                action = "PRE_STORM_RELEASE"
                reason = (
                    f"AI predicts +{expected_inflow_12h:.0f} L inflow ({max_storm_prob:.0f}% storm prob); "
                    f"releasing {pre_release:.0f} L from Tank B to bioswale to create surge buffer."
                )
        elif inflow > 20.0 and ai_a + inflow > config.tank_a_capacity_l:
            action = "CASCADE_TO_B"
            reason = "Tank A near full; cascading clean overflow to Utility Tank B."
        elif ai_a < indoor_d and ai_b < outdoor_d:
            action = "MAINS_BACKUP"
            reason = "Cistern reserve depleted; supplementing demand from municipal mains."
        elif outdoor_d > 5.0 and ai_b >= outdoor_d:
            action = "SMART_IRRIGATION"
            reason = "Serving garden irrigation from Tank B while preserving Tank A potable reserve."

        ai_a, ai_b, ai_ov, ai_mains = _route_inflow_and_demand(
            ai_a,
            ai_b,
            inflow,
            indoor_d,
            outdoor_d,
            config.tank_a_capacity_l,
            config.tank_b_capacity_l,
            pre_release,
        )

        # --- Baseline Naive Controller (no forecast, no pre-storm release) ---
        base_a, base_b, base_ov, base_mains = _route_inflow_and_demand(
            base_a,
            base_b,
            inflow,
            indoor_d,
            outdoor_d,
            config.tank_a_capacity_l,
            config.tank_b_capacity_l,
            0.0,
        )

        tot_rain += fp.actual_rain_mm
        tot_inflow += inflow
        tot_ff += fp.first_flush_diverted_l
        tot_demand += demand
        ai_overflow_sum += ai_ov
        base_overflow_sum += base_ov
        ai_mains_sum += ai_mains
        base_mains_sum += base_mains
        peak_ai_pct = max(peak_ai_pct, 100.0 * (ai_a + ai_b) / max(1.0, total_cap))

        steps.append(
            SimulationStep(
                lead_hour=fp.lead_hour,
                hour_of_day=wh.hour_of_day,
                predicted_rain_mm=fp.predicted_rain_mm,
                p90_rain_mm=fp.p90_rain_mm,
                actual_rain_mm=fp.actual_rain_mm,
                storm_probability_pct=fp.storm_probability_pct,
                inflow_l=round(inflow, 1),
                first_flush_diverted_l=round(fp.first_flush_diverted_l, 1),
                indoor_demand_l=round(indoor_d, 1),
                outdoor_demand_l=round(outdoor_d, 1),
                ai_tank_a_l=round(ai_a, 1),
                ai_tank_b_l=round(ai_b, 1),
                ai_pre_release_l=round(pre_release, 1),
                ai_overflow_l=round(ai_ov, 1),
                ai_mains_backup_l=round(ai_mains, 1),
                ai_action=action,
                ai_reason=reason,
                base_tank_a_l=round(base_a, 1),
                base_tank_b_l=round(base_b, 1),
                base_overflow_l=round(base_ov, 1),
                base_mains_backup_l=round(base_mains, 1),
            )
        )

    ai_utilized = max(0.0, tot_demand - ai_mains_sum)
    base_utilized = max(0.0, tot_demand - base_mains_sum)
    overflow_red_pct = (
        100.0 * (base_overflow_sum - ai_overflow_sum) / base_overflow_sum
        if base_overflow_sum > 1.0
        else (100.0 if ai_overflow_sum == 0.0 else 0.0)
    )
    mains_saved = max(0.0, base_mains_sum - ai_mains_sum)
    cost_saved = (ai_utilized / 1000.0) * config.mains_cost_per_1000l

    summary = OptimizationSummary(
        total_rain_mm=round(tot_rain, 2),
        total_inflow_l=round(tot_inflow, 1),
        total_first_flush_l=round(tot_ff, 1),
        total_demand_l=round(tot_demand, 1),
        ai_rain_utilized_l=round(ai_utilized, 1),
        base_rain_utilized_l=round(base_utilized, 1),
        ai_overflow_l=round(ai_overflow_sum, 1),
        base_overflow_l=round(base_overflow_sum, 1),
        overflow_reduction_pct=round(overflow_red_pct, 1),
        ai_mains_backup_l=round(ai_mains_sum, 1),
        base_mains_backup_l=round(base_mains_sum, 1),
        mains_saved_l=round(mains_saved, 1),
        cost_saved_usd=round(cost_saved, 2),
        ai_self_sufficiency_pct=round(100.0 * ai_utilized / max(1.0, tot_demand), 1),
        base_self_sufficiency_pct=round(100.0 * base_utilized / max(1.0, tot_demand), 1),
        pre_storm_releases_count=pre_release_count,
        peak_ai_utilization_pct=round(peak_ai_pct, 1),
    )
    return steps, summary
