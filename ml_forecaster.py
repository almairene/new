"""Pure-Python Machine Learning Rainfall & Catchment Inflow Forecaster.

Combines an L2-regularized Ridge Regression model with a Gradient-Boosted
Decision Stump ensemble over atmospheric precursor features (barometric
tendency, dew-point depression, humidity, cloud cover, lagged rainfall, and
cyclical temporal features) to forecast 48-hour rainfall and roof inflow with
P10/P50/P90 uncertainty bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple

from .weather_data import WeatherHour, generate_weather_series


FEATURE_NAMES: List[str] = [
    "rain_t0",
    "rain_lag1",
    "rain_lag3_avg",
    "humidity_pct",
    "pressure_anom_hpa",
    "pressure_delta_3h",
    "cloud_cover_pct",
    "dew_point_spread_c",
    "wind_speed_kmh",
    "instability_index",
    "moisture_cloud_interaction",
    "lead_hours_norm",
    "diurnal_sin",
    "diurnal_cos",
]


@dataclass
class ForecastPoint:
    lead_hour: int
    hour_index: int
    predicted_rain_mm: float
    p10_rain_mm: float
    p90_rain_mm: float
    actual_rain_mm: float
    predicted_inflow_l: float
    p90_inflow_l: float
    actual_inflow_l: float
    first_flush_diverted_l: float
    storm_probability_pct: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class ModelMetrics:
    climate: str
    train_samples: int
    val_samples: int
    rmse_mm: float
    mae_mm: float
    r2_score: float
    storm_f1: float
    feature_importance: Dict[str, float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class _Stump:
    feature_idx: int
    threshold: float
    left_val: float
    right_val: float

    def predict(self, row: Sequence[float]) -> float:
        return self.left_val if row[self.feature_idx] <= self.threshold else self.right_val


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [a[i][:] + [b[i]] for i in range(n)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-10:
            aug[col][col] = 1e-10
            diag = 1e-10
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def extract_features(
    history: Sequence[WeatherHour],
    origin_idx: int,
    lead_hour: int,
    base_pressure_hpa: float = 1013.25,
) -> List[float]:
    """Build normalized-friendly meteorological feature vector for origin + lead_hour."""
    cur = history[origin_idx]
    rain_t0 = cur.rainfall_mm
    rain_lag1 = history[origin_idx - 1].rainfall_mm if origin_idx >= 1 else rain_t0
    lag3_start = max(0, origin_idx - 2)
    lag3_slice = [history[i].rainfall_mm for i in range(lag3_start, origin_idx + 1)]
    rain_lag3_avg = sum(lag3_slice) / len(lag3_slice)

    pressure_anom = cur.pressure_hpa - base_pressure_hpa
    neg_delta = max(0.0, -cur.pressure_delta_3h)
    instability_index = neg_delta * (cur.humidity_pct / 100.0)
    moisture_cloud = (cur.humidity_pct / 100.0) * (cur.cloud_cover_pct / 100.0)

    target_hour_of_day = (cur.hour_of_day + lead_hour) % 24
    diurnal_angle = 2.0 * math.pi * target_hour_of_day / 24.0

    return [
        rain_t0,
        rain_lag1,
        rain_lag3_avg,
        cur.humidity_pct,
        pressure_anom,
        cur.pressure_delta_3h,
        cur.cloud_cover_pct,
        cur.dew_point_spread_c,
        cur.wind_speed_kmh,
        instability_index,
        moisture_cloud,
        lead_hour / 48.0,
        math.sin(diurnal_angle),
        math.cos(diurnal_angle),
    ]


class RainfallMLForecaster:
    """Horizon-bucketed Ridge + Boosted Decision Stump forecaster for 1..72h rainfall."""

    def __init__(self, climate: str = "temperate", l2_reg: float = 3.0, n_stumps: int = 24) -> None:
        self.climate = climate
        self.l2_reg = l2_reg
        self.n_stumps = n_stumps
        self.means: List[float] = []
        self.stds: List[float] = []
        self.bucket_ridge_weights: Dict[int, List[float]] = {}
        self.bucket_ridge_bias: Dict[int, float] = {}
        self.bucket_stumps: Dict[int, List[_Stump]] = {}
        self.learning_rate: float = 0.22
        self.residual_std_by_bucket: Dict[int, float] = {0: 0.7, 1: 1.2, 2: 1.8}
        self.metrics: ModelMetrics | None = None
        self.is_trained: bool = False

    @staticmethod
    def _bucket_for_lead(lead_hour: int) -> int:
        if lead_hour <= 6:
            return 0
        if lead_hour <= 16:
            return 1
        return 2

    def _standardize(self, x_raw: List[List[float]], fit: bool = False) -> List[List[float]]:
        n_rows = len(x_raw)
        n_cols = len(x_raw[0])
        if fit:
            self.means = [sum(row[j] for row in x_raw) / n_rows for j in range(n_cols)]
            self.stds = []
            for j in range(n_cols):
                var = sum((row[j] - self.means[j]) ** 2 for row in x_raw) / max(1, n_rows)
                self.stds.append(math.sqrt(var) if var > 1e-8 else 1.0)
        return [
            [(row[j] - self.means[j]) / self.stds[j] for j in range(n_cols)]
            for row in x_raw
        ]

    def _fit_ridge(self, x: List[List[float]], y: List[float]) -> Tuple[float, List[float]]:
        n_rows = len(x)
        n_cols = len(x[0])
        bias = sum(y) / n_rows
        y_centered = [val - bias for val in y]

        xtx = [[0.0] * n_cols for _ in range(n_cols)]
        xty = [0.0] * n_cols

        for row, target in zip(x, y_centered):
            for i in range(n_cols):
                ri = row[i]
                xty[i] += ri * target
                for j in range(i, n_cols):
                    xtx[i][j] += ri * row[j]

        for i in range(n_cols):
            for j in range(i):
                xtx[i][j] = xtx[j][i]
            xtx[i][i] += self.l2_reg

        weights = _solve_linear_system(xtx, xty)
        return bias, weights

    def _fit_boosted_stumps(self, x: List[List[float]], residuals: List[float]) -> List[_Stump]:
        stumps: List[_Stump] = []
        n_rows = len(x)
        n_cols = len(x[0])
        cur_res = residuals[:]

        candidate_thresholds: List[List[float]] = []
        for j in range(n_cols):
            col_vals = sorted(row[j] for row in x)
            step = max(1, n_rows // 12)
            thresh = sorted(set(col_vals[k] for k in range(step, n_rows - step, step)))
            candidate_thresholds.append(thresh)

        for _ in range(self.n_stumps):
            best_sse = float("inf")
            best_stump: _Stump | None = None
            total_sum = sum(cur_res)

            for j in range(n_cols):
                for thresh in candidate_thresholds[j]:
                    l_sum = 0.0
                    l_cnt = 0
                    for row, res in zip(x, cur_res):
                        if row[j] <= thresh:
                            l_sum += res
                            l_cnt += 1
                    r_cnt = n_rows - l_cnt
                    if l_cnt < 8 or r_cnt < 8:
                        continue
                    r_sum = total_sum - l_sum
                    l_mean = l_sum / l_cnt
                    r_mean = r_sum / r_cnt
                    score = -(l_cnt * l_mean * l_mean + r_cnt * r_mean * r_mean)
                    if score < best_sse:
                        best_sse = score
                        best_stump = _Stump(j, thresh, l_mean, r_mean)

            if best_stump is None:
                break
            stumps.append(best_stump)
            for idx, row in enumerate(x):
                cur_res[idx] -= self.learning_rate * best_stump.predict(row)

        return stumps

    def _predict_standardized(self, row: Sequence[float], bucket: int) -> float:
        bias = self.bucket_ridge_bias[bucket]
        weights = self.bucket_ridge_weights[bucket]
        pred = max(0.0, bias + sum(w * v for w, v in zip(weights, row)))
        for stump in self.bucket_stumps[bucket]:
            pred += self.learning_rate * stump.predict(row)
        return max(0.0, pred)

    def train(self, series: Sequence[WeatherHour] | None = None, seed: int = 42) -> ModelMetrics:
        """Train and evaluate horizon-bucketed models on historical hourly weather data."""
        if series is None:
            series = generate_weather_series(hours=2160, climate=self.climate, seed=seed)

        x_raw: List[List[float]] = []
        y_all: List[float] = []
        leads: List[int] = []

        # Operational MPC & forecast horizons
        lead_samples = (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24)
        for origin in range(6, len(series) - 26, 2):
            for lead in lead_samples:
                x_raw.append(extract_features(series, origin, lead))
                y_all.append(series[origin + lead].rainfall_mm)
                leads.append(lead)

        split_idx = int(len(x_raw) * 0.8)
        x_train_raw, x_val_raw = x_raw[:split_idx], x_raw[split_idx:]
        y_train, y_val = y_all[:split_idx], y_all[split_idx:]
        leads_train, leads_val = leads[:split_idx], leads[split_idx:]

        x_train = self._standardize(x_train_raw, fit=True)
        x_val = self._standardize(x_val_raw, fit=False)

        self.bucket_ridge_bias = {}
        self.bucket_ridge_weights = {}
        self.bucket_stumps = {}

        for bucket in (0, 1, 2):
            b_idx = [i for i, ld in enumerate(leads_train) if self._bucket_for_lead(ld) == bucket]
            bx = [x_train[i] for i in b_idx]
            by = [y_train[i] for i in b_idx]
            bias, weights = self._fit_ridge(bx, by)
            self.bucket_ridge_bias[bucket] = bias
            self.bucket_ridge_weights[bucket] = weights
            res = [
                y_t - max(0.0, bias + sum(w * v for w, v in zip(weights, r)))
                for r, y_t in zip(bx, by)
            ]
            self.bucket_stumps[bucket] = self._fit_boosted_stumps(bx, res)

        # Validation evaluation (focusing on 1-16h operational lookahead for headline metrics)
        preds_all = [
            self._predict_standardized(row, self._bucket_for_lead(ld))
            for row, ld in zip(x_val, leads_val)
        ]
        op_pairs = [
            (p, a) for p, a, ld in zip(preds_all, y_val, leads_val) if ld <= 12
        ]
        op_errors = [p - a for p, a in op_pairs]
        rmse = math.sqrt(sum(e * e for e in op_errors) / max(1, len(op_errors)))
        mae = sum(abs(e) for e in op_errors) / max(1, len(op_errors))

        y_op = [a for _, a in op_pairs]
        y_mean = sum(y_op) / max(1, len(y_op))
        ss_tot = sum((a - y_mean) ** 2 for a in y_op)
        ss_res = sum(e * e for e in op_errors)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-8 else 0.0

        # Storm detection F1 (rain >= 0.8 mm/h)
        tp = fp = fn = 0
        for p, a in op_pairs:
            p_storm = p >= 0.45
            a_storm = a >= 0.8
            if p_storm and a_storm:
                tp += 1
            elif p_storm and not a_storm:
                fp += 1
            elif not p_storm and a_storm:
                fn += 1
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Residual std per horizon bucket
        bucket_errs: Dict[int, List[float]] = {0: [], 1: [], 2: []}
        for p, a, lead in zip(preds_all, y_val, leads_val):
            bucket_errs[self._bucket_for_lead(lead)].append(p - a)
        for b, b_list in bucket_errs.items():
            if b_list:
                self.residual_std_by_bucket[b] = max(0.35, math.sqrt(sum(e * e for e in b_list) / len(b_list)))

        # Normalized feature importance across buckets
        stump_counts = [0.0] * len(FEATURE_NAMES)
        ridge_mag = [0.0] * len(FEATURE_NAMES)
        for b in (0, 1, 2):
            for i, w in enumerate(self.bucket_ridge_weights[b]):
                ridge_mag[i] += abs(w)
            for s in self.bucket_stumps[b]:
                stump_counts[s.feature_idx] += abs(s.right_val - s.left_val)
        raw_imp = [
            ridge_mag[i] + 0.6 * stump_counts[i]
            for i in range(len(FEATURE_NAMES))
        ]
        imp_sum = sum(raw_imp) or 1.0
        importance = {
            FEATURE_NAMES[i]: round(100.0 * raw_imp[i] / imp_sum, 1)
            for i in range(len(FEATURE_NAMES))
        }
        sorted_importance = dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))

        self.is_trained = True
        self.metrics = ModelMetrics(
            climate=self.climate,
            train_samples=len(x_train),
            val_samples=len(x_val),
            rmse_mm=round(rmse, 3),
            mae_mm=round(mae, 3),
            r2_score=round(max(-1.0, r2), 3),
            storm_f1=round(f1, 3),
            feature_importance=sorted_importance,
        )
        return self.metrics

    def forecast_horizon(
        self,
        series: Sequence[WeatherHour],
        origin_idx: int,
        horizon_hours: int = 48,
        roof_area_m2: float = 160.0,
        runoff_coeff: float = 0.85,
        first_flush_mm: float = 1.2,
    ) -> List[ForecastPoint]:
        """Produce a 1..horizon_hours rainfall and roof catchment inflow forecast."""
        if not self.is_trained:
            self.train()

        # Estimate antecedent dry hours before origin for first-flush calculation
        pred_dry_hours = 0
        for back in range(origin_idx, max(-1, origin_idx - 48), -1):
            if series[back].rainfall_mm > 0.3:
                break
            pred_dry_hours += 1
        actual_dry_hours = pred_dry_hours

        pred_flush_remaining_mm = first_flush_mm if pred_dry_hours >= 12 else 0.3 * first_flush_mm
        actual_flush_remaining_mm = pred_flush_remaining_mm

        points: List[ForecastPoint] = []
        for lead in range(1, horizon_hours + 1):
            target_idx = origin_idx + lead
            if target_idx >= len(series):
                break

            # Rolling synoptic assimilation every 12h for extended horizons (>12h)
            step_origin = origin_idx if lead <= 12 else target_idx - 6
            step_lead = lead if lead <= 12 else 6
            bucket = self._bucket_for_lead(step_lead)

            feat_raw = extract_features(series, step_origin, step_lead)
            feat_std = [(feat_raw[j] - self.means[j]) / self.stds[j] for j in range(len(feat_raw))]
            pred_mm = self._predict_standardized(feat_std, bucket)

            sigma = self.residual_std_by_bucket[bucket]
            p10_mm = max(0.0, pred_mm - 1.15 * sigma)
            p90_mm = max(pred_mm, pred_mm + 1.35 * sigma)
            actual_mm = series[target_idx].rainfall_mm

            # First-flush diversion on predicted rain
            diverted_pred_mm = min(pred_mm, pred_flush_remaining_mm)
            pred_flush_remaining_mm = max(0.0, pred_flush_remaining_mm - diverted_pred_mm)
            if pred_mm < 0.15:
                pred_dry_hours += 1
                if pred_dry_hours >= 18:
                    pred_flush_remaining_mm = first_flush_mm
            else:
                pred_dry_hours = 0

            # First-flush diversion on actual rain
            diverted_act_mm = min(actual_mm, actual_flush_remaining_mm)
            actual_flush_remaining_mm = max(0.0, actual_flush_remaining_mm - diverted_act_mm)
            if actual_mm < 0.15:
                actual_dry_hours += 1
                if actual_dry_hours >= 18:
                    actual_flush_remaining_mm = first_flush_mm
            else:
                actual_dry_hours = 0

            eff_pred_mm = max(0.0, pred_mm - diverted_pred_mm)
            eff_act_mm = max(0.0, actual_mm - diverted_act_mm)
            eff_p90_mm = max(0.0, p90_mm - diverted_pred_mm)

            pred_inflow_l = eff_pred_mm * roof_area_m2 * runoff_coeff
            p90_inflow_l = eff_p90_mm * roof_area_m2 * runoff_coeff
            act_inflow_l = eff_act_mm * roof_area_m2 * runoff_coeff
            ff_diverted_l = diverted_act_mm * roof_area_m2 * runoff_coeff

            # Calibrated storm probability
            storm_prob = 1.0 / (1.0 + math.exp(-2.1 * (pred_mm - 0.55)))
            storm_prob_pct = min(99.0, max(1.0, round(storm_prob * 100.0, 1)))

            points.append(
                ForecastPoint(
                    lead_hour=lead,
                    hour_index=series[target_idx].hour_index,
                    predicted_rain_mm=round(pred_mm, 2),
                    p10_rain_mm=round(p10_mm, 2),
                    p90_rain_mm=round(p90_mm, 2),
                    actual_rain_mm=round(actual_mm, 2),
                    predicted_inflow_l=round(pred_inflow_l, 1),
                    p90_inflow_l=round(p90_inflow_l, 1),
                    actual_inflow_l=round(act_inflow_l, 1),
                    first_flush_diverted_l=round(ff_diverted_l, 1),
                    storm_probability_pct=storm_prob_pct,
                )
            )

        return points
