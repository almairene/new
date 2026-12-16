"""Synthetic meteorological, catchment, and residential demand data generator.

Produces physically consistent hourly weather sequences (rainfall, atmospheric
pressure, pressure tendency, humidity, temperature, cloud cover, wind speed)
and residential water demand profiles across multiple climate regimes for
training and evaluating the ML rainfall & inflow forecaster.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, asdict
from typing import Dict, List


CLIMATE_PROFILES: Dict[str, Dict[str, float]] = {
    "temperate": {
        "base_temp_c": 16.0,
        "temp_amp_c": 8.0,
        "base_humidity": 68.0,
        "storm_prob": 0.14,
        "storm_intensity_mean": 4.5,
        "storm_duration_mean": 5.5,
        "base_pressure_hpa": 1014.0,
    },
    "monsoon": {
        "base_temp_c": 27.5,
        "temp_amp_c": 4.5,
        "base_humidity": 80.0,
        "storm_prob": 0.22,
        "storm_intensity_mean": 11.5,
        "storm_duration_mean": 6.5,
        "base_pressure_hpa": 1007.0,
    },
    "semi_arid": {
        "base_temp_c": 24.0,
        "temp_amp_c": 11.0,
        "base_humidity": 42.0,
        "storm_prob": 0.045,
        "storm_intensity_mean": 6.8,
        "storm_duration_mean": 3.5,
        "base_pressure_hpa": 1017.0,
    },
}


@dataclass
class WeatherHour:
    hour_index: int
    hour_of_day: int
    day_of_year: int
    temperature_c: float
    humidity_pct: float
    pressure_hpa: float
    pressure_delta_3h: float
    cloud_cover_pct: float
    wind_speed_kmh: float
    dew_point_spread_c: float
    rainfall_mm: float
    indoor_demand_l: float
    outdoor_demand_l: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _dew_point_c(temp_c: float, humidity_pct: float) -> float:
    rh = _clamp(humidity_pct, 5.0, 100.0)
    a, b = 17.27, 237.7
    gamma = (a * temp_c) / (b + temp_c) + math.log(rh / 100.0)
    return (b * gamma) / (a - gamma)


def generate_weather_series(
    hours: int = 2160,
    climate: str = "temperate",
    seed: int = 42,
    residents: int = 4,
    garden_area_m2: float = 80.0,
    scenario: str = "normal",
) -> List[WeatherHour]:
    """Generate an hourly meteorological and residential demand series.

    Atmospheric pressure drops and rising humidity/cloud cover precede storm
    cells by 3-8 hours so the ML model can learn genuine physical precursors.
    """
    if climate not in CLIMATE_PROFILES:
        raise ValueError(f"Unknown climate profile: {climate}")

    profile = CLIMATE_PROFILES[climate]
    rng = random.Random(seed)

    # Pre-build storm fronts so precursor pressure/humidity drops appear ahead of rain
    rain_schedule = [0.0] * hours
    front_intensity = [0.0] * hours

    t = 6
    while t < hours:
        storm_prob = profile["storm_prob"] / 6.0
        if scenario == "cloudburst" and 18 <= t <= 36:
            storm_prob = 1.0
        elif scenario == "drought" and 0 <= t <= hours:
            storm_prob *= 0.15

        if rng.random() < storm_prob:
            if scenario == "cloudburst" and 18 <= t <= 36:
                dur = rng.randint(5, 8)
                peak = profile["storm_intensity_mean"] * 2.8
            else:
                dur = max(2, int(rng.expovariate(1.0 / profile["storm_duration_mean"])))
                peak = max(1.0, rng.gammavariate(2.2, profile["storm_intensity_mean"] / 2.2))

            for k in range(dur):
                idx = t + k
                if idx >= hours:
                    break
                # Bell-shaped storm envelope + convective jitter
                phase = (k + 0.5) / dur
                envelope = math.sin(math.pi * phase) ** 1.3
                rain_val = max(0.2, peak * envelope * rng.uniform(0.75, 1.35))
                rain_schedule[idx] += rain_val

            # Propagate frontal precursor signal 1..18 hours before storm onset
            for lead in range(1, 19):
                p_idx = t - lead
                if 0 <= p_idx < hours:
                    weight = ((19 - lead) / 18.0) ** 1.15
                    front_intensity[p_idx] = max(front_intensity[p_idx], min(1.6, peak / 9.0) * weight)
            for k in range(dur):
                if t + k < hours:
                    front_intensity[t + k] = max(front_intensity[t + k], min(1.6, peak / 9.0))

            t += dur + rng.randint(6, 24)
        else:
            t += 1

    # Smooth pressure wave + weather state
    records: List[WeatherHour] = []
    pressure_history: List[float] = []
    dry_streak_hours = 24

    for h in range(hours):
        hour_of_day = h % 24
        day_of_year = (h // 24) % 365

        seasonal = math.sin(2.0 * math.pi * (day_of_year - 30) / 365.0)
        diurnal = math.sin(2.0 * math.pi * (hour_of_day - 9) / 24.0)

        front = front_intensity[h]
        rain_mm = round(rain_schedule[h], 2)
        if rain_mm > 0.1:
            dry_streak_hours = 0
        else:
            dry_streak_hours += 1

        temp_c = (
            profile["base_temp_c"]
            + profile["temp_amp_c"] * seasonal * 0.65
            + 3.6 * diurnal
            - 3.2 * min(1.0, front)
            + rng.gauss(0.0, 0.7)
        )
        humidity_pct = _clamp(
            profile["base_humidity"]
            - 11.0 * diurnal
            + 26.0 * min(1.1, front)
            + (10.0 if rain_mm > 0.2 else 0.0)
            + rng.gauss(0.0, 3.0),
            15.0,
            99.0,
        )
        pressure_hpa = (
            profile["base_pressure_hpa"]
            + 3.5 * math.sin(2.0 * math.pi * h / 168.0)
            - 11.5 * front
            + rng.gauss(0.0, 0.5)
        )
        pressure_history.append(pressure_hpa)
        pressure_delta_3h = pressure_hpa - pressure_history[h - 3] if h >= 3 else 0.0

        cloud_cover_pct = _clamp(
            22.0 + 62.0 * min(1.15, front) + (0.45 * (humidity_pct - 50.0)) + rng.gauss(0.0, 6.0),
            2.0,
            100.0,
        )
        wind_speed_kmh = _clamp(
            8.0 + 18.0 * front + 3.0 * abs(diurnal) + rng.gauss(0.0, 2.2),
            1.0,
            75.0,
        )
        dew_point = _dew_point_c(temp_c, humidity_pct)
        dew_spread = max(0.0, temp_c - dew_point)

        # Residential indoor non-potable / filtered demand (toilets, laundry, cleaning)
        morning_peak = math.exp(-((hour_of_day - 7.5) ** 2) / 4.5)
        evening_peak = math.exp(-((hour_of_day - 19.5) ** 2) / 6.0)
        base_indoor = residents * 38.0 / 24.0
        indoor_demand_l = max(
            1.5,
            base_indoor * (0.45 + 1.45 * morning_peak + 1.25 * evening_peak) * rng.uniform(0.88, 1.12),
        )

        # Residential outdoor irrigation demand (morning/dusk, suppressed during rain)
        irrigation_window = 1.0 if hour_of_day in (6, 7, 17, 18) else 0.0
        heat_factor = _clamp((temp_c - 12.0) / 18.0, 0.3, 1.6)
        dry_factor = _clamp(dry_streak_hours / 36.0, 0.4, 1.4)
        rain_suppression = 0.0 if rain_mm > 0.5 else 1.0
        outdoor_demand_l = (
            irrigation_window
            * (garden_area_m2 * 1.15)
            * heat_factor
            * dry_factor
            * rain_suppression
            * rng.uniform(0.85, 1.15)
        )

        records.append(
            WeatherHour(
                hour_index=h,
                hour_of_day=hour_of_day,
                day_of_year=day_of_year,
                temperature_c=round(temp_c, 2),
                humidity_pct=round(humidity_pct, 2),
                pressure_hpa=round(pressure_hpa, 2),
                pressure_delta_3h=round(pressure_delta_3h, 2),
                cloud_cover_pct=round(cloud_cover_pct, 2),
                wind_speed_kmh=round(wind_speed_kmh, 2),
                dew_point_spread_c=round(dew_spread, 2),
                rainfall_mm=rain_mm,
                indoor_demand_l=round(indoor_demand_l, 2),
                outdoor_demand_l=round(outdoor_demand_l, 2),
            )
        )

    return records
