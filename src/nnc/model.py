"""ML expected-return, uncertainty, regime, and explainability models for NNC."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except (ImportError, OSError):
    HAS_LIGHTGBM = False

from .features import FEATURE_COLUMNS


@dataclass
class AssetPrediction:
    """Quantitative prediction and attribution for a single asset."""

    ticker: str
    expected_excess_return: float
    q10: float
    q50: float
    q90: float
    uncertainty: float
    ridge_pred: float
    gbm_pred: float
    top_drivers: List[Dict[str, float]]


def _make_gbm(objective: str = "regression", alpha: float = 0.5, random_state: int = 42):
    if HAS_LIGHTGBM:
        params = dict(
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=random_state,
            verbose=-1,
        )
        if objective == "quantile":
            params["objective"] = "quantile"
            params["alpha"] = alpha
        else:
            params["objective"] = "regression"
        return lgb.LGBMRegressor(**params)

    loss = "quantile" if objective == "quantile" else "squared_error"
    kwargs = {"loss": loss, "max_iter": 150, "learning_rate": 0.04, "max_leaf_nodes": 15, "random_state": random_state}
    if objective == "quantile":
        kwargs["quantile"] = alpha
    return HistGradientBoostingRegressor(**kwargs)


class NNCAlphaModel:
    """Ensemble of LightGBM Quantile/Mean + Ridge for excess return & uncertainty."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model_name = "LGBM_Quantile_Ridge_Ensemble" if HAS_LIGHTGBM else "HGBR_Quantile_Ridge_Ensemble"
        self.imputer = SimpleImputer(strategy="median")
        self.ridge = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=50.0, random_state=random_state)),
            ]
        )
        self.gbm_mean = _make_gbm("regression", random_state=random_state)
        self.gbm_q10 = _make_gbm("quantile", alpha=0.10, random_state=random_state)
        self.gbm_q90 = _make_gbm("quantile", alpha=0.90, random_state=random_state)
        self.feature_names_: List[str] = list(FEATURE_COLUMNS)
        self.is_fitted_: bool = False
        self.train_rows_: int = 0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NNCAlphaModel":
        """Fit ensemble on historical (date, ticker) samples with valid targets."""
        valid = y.notna() & X.notna().any(axis=1)
        X_clean = X.loc[valid, self.feature_names_]
        y_clean = y.loc[valid].clip(-0.35, 0.35)  # Winsorize extreme tail targets during training

        X_imp = self.imputer.fit_transform(X_clean)
        self.ridge.fit(X_imp, y_clean)
        self.gbm_mean.fit(X_imp, y_clean)
        self.gbm_q10.fit(X_imp, y_clean)
        self.gbm_q90.fit(X_imp, y_clean)

        self.is_fitted_ = True
        self.train_rows_ = int(len(y_clean))
        return self

    def predict_cross_section(self, X_date: pd.DataFrame) -> Dict[str, AssetPrediction]:
        """Predict expected excess return, 80% interval, and SHAP/feature drivers for one date."""
        if not self.is_fitted_:
            raise RuntimeError("NNCAlphaModel must be fitted before calling predict_cross_section.")

        X_sub = X_date[self.feature_names_]
        X_imp = self.imputer.transform(X_sub)

        ridge_preds = self.ridge.predict(X_imp)
        gbm_preds = self.gbm_mean.predict(X_imp)
        q10_preds = self.gbm_q10.predict(X_imp)
        q90_preds = self.gbm_q90.predict(X_imp)

        # Blend 70% GBM + 30% Ridge for stability
        blended = 0.70 * gbm_preds + 0.30 * ridge_preds

        # Compute per-asset feature contributions
        if HAS_LIGHTGBM:
            contribs = self.gbm_mean.predict(X_imp, pred_contrib=True)[:, :-1]
        else:
            coefs = self.ridge.named_steps["reg"].coef_
            scaled = self.ridge.named_steps["scaler"].transform(X_imp)
            contribs = scaled * coefs

        results: Dict[str, AssetPrediction] = {}
        for i, ticker in enumerate(X_sub.index):
            q10 = float(min(q10_preds[i], blended[i]))
            q90 = float(max(q90_preds[i], blended[i]))
            uncertainty = max(float((q90 - q10) / 2.0), 1e-4)

            row_contrib = contribs[i]
            top_idx = np.argsort(np.abs(row_contrib))[::-1][:3]
            top_drivers = [
                {
                    "feature": self.feature_names_[j],
                    "contribution": round(float(row_contrib[j]), 6),
                    "value": round(float(X_imp[i, j]), 4),
                }
                for j in top_idx
            ]

            results[str(ticker)] = AssetPrediction(
                ticker=str(ticker),
                expected_excess_return=float(blended[i]),
                q10=q10,
                q50=float(blended[i]),
                q90=q90,
                uncertainty=uncertainty,
                ridge_pred=float(ridge_preds[i]),
                gbm_pred=float(gbm_preds[i]),
                top_drivers=top_drivers,
            )

        return results

    def global_feature_importance(self) -> List[Dict[str, float]]:
        """Return normalized feature importances from the GBM component."""
        if not self.is_fitted_:
            return []
        if hasattr(self.gbm_mean, "feature_importances_"):
            raw = np.asarray(self.gbm_mean.feature_importances_, dtype=float)
            total = raw.sum() or 1.0
            norm = raw / total
            pairs = sorted(zip(self.feature_names_, norm), key=lambda x: x[1], reverse=True)
            return [{"feature": f, "importance": round(float(v), 4)} for f, v in pairs[:10]]
        return []


def detect_market_regime(X_date: pd.DataFrame) -> Dict[str, object]:
    """Classify current macro/market regime from date-level features."""
    row = X_date.iloc[0]
    vix = float(row.get("vix_level", 20.0))
    bench_vol = float(row.get("bench_vol_21d", 0.15))
    dist_200 = float(row.get("bench_dist_sma200", 0.0))
    credit = float(row.get("credit_spread_21d", 0.0))
    yield_curve = float(row.get("yield_curve_10y_3m", 0.0))

    if vix >= 28.0 or (dist_200 < -0.04 and credit < -0.015):
        regime = "high_vol_stress"
    elif dist_200 > 0.02 and vix < 20.0 and credit >= -0.005:
        regime = "risk_on_expansion"
    else:
        regime = "neutral_transitional"

    return {
        "regime": regime,
        "vix_level": round(vix, 2),
        "bench_vol_21d": round(bench_vol, 4),
        "bench_dist_sma200": round(dist_200, 4),
        "credit_spread_21d": round(credit, 4),
        "yield_curve_10y_3m": round(yield_curve, 4),
    }
