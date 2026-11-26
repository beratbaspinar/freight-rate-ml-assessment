"""Point predictions of posted_rate.

The structural stage is a Huber regression of log(rate) on a few explicit
terms, including a time trend. The tree stage is a LightGBM model of the
in-sample residual of that regression. The prediction is

    exp(structural(x) + tree(z))

This is a point prediction. It is the conditional median of rate only if the
log-residual is symmetric around zero and the fitted function is the
conditional mean of log(rate). Huber regression is neither least squares nor
least absolute deviation, so that condition is not claimed.

The tree is fit to residuals of the same rows the structural model was fit on.
Those residuals are slightly smaller than out-of-fold residuals. The structural
model has fewer than ten coefficients and tens of thousands of rows, so the
difference is small. It is not cross-fitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from . import config
from .features import TREE_CATEGORICAL, structural_features, tree_features


def _log_target(frame: pd.DataFrame) -> pd.Series:
    return np.log(frame[config.TARGET])


class RateModel:
    name = "base"

    def fit(self, frame: pd.DataFrame) -> "RateModel":
        raise NotImplementedError

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(frame))


class RatePerMileBaseline(RateModel):
    """Median rate per mile by equipment and distance decile, times distance."""

    name = "Baseline: median $/mile by equipment x distance band"

    def fit(self, frame: pd.DataFrame) -> "RatePerMileBaseline":
        self.edges_ = np.unique(np.quantile(frame["distance"], np.linspace(0, 1, 11)))
        self.edges_[0], self.edges_[-1] = -np.inf, np.inf
        bands = self._bands(frame)
        rate_per_mile = frame[config.TARGET] / frame["distance"]
        self.table_ = rate_per_mile.groupby([frame["equipment"], bands]).median()
        self.fallback_ = float(rate_per_mile.median())
        return self

    def _bands(self, frame: pd.DataFrame) -> pd.Series:
        return pd.cut(frame["distance"], self.edges_, labels=False)

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([frame["equipment"], self._bands(frame)])
        rate_per_mile = self.table_.reindex(keys).fillna(self.fallback_).to_numpy()
        return np.log(rate_per_mile * frame["distance"].to_numpy())


class StructuralModel(RateModel):
    """Huber regression of log(rate). `trend` is 'linear' or 'quarterly'."""

    def __init__(self, trend: str = "quarterly", use_quote_signal: bool = False):
        self.trend = trend
        self.use_quote_signal = use_quote_signal

    @property
    def name(self) -> str:
        quote = "on" if self.use_quote_signal else "off"
        return f"Structural ({self.trend}, quote_signal {quote})"

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        return structural_features(
            frame, self.quote_signal_center_, self.trend, self.use_quote_signal
        )

    def fit(self, frame: pd.DataFrame) -> "StructuralModel":
        self.quote_signal_center_ = float(frame["quote_signal"].median())
        X = self._features(frame)
        self.scaler_ = StandardScaler().fit(X)
        self.regressor_ = HuberRegressor(epsilon=1.35, alpha=1e-6, max_iter=5000)
        self.regressor_.fit(self.scaler_.transform(X), _log_target(frame))
        self.feature_names_ = list(X.columns)
        return self

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        return self.regressor_.predict(self.scaler_.transform(self._features(frame)))

    def coefficients(self) -> pd.Series:
        """Coefficients in the original feature units, plus an intercept."""
        scale = self.scaler_.scale_
        center = self.scaler_.mean_
        raw = self.regressor_.coef_ / scale
        intercept = float(self.regressor_.intercept_ - np.sum(self.regressor_.coef_ * center / scale))
        terms = pd.Series(raw, index=self.feature_names_)
        terms.loc["intercept"] = intercept
        return terms

    def huber_diagnostic(self) -> dict[str, float]:
        """How many training rows fall in Huber's linear-loss region.

        A row is in that region when |log residual| > epsilon * scale_.
        `scale_` is estimated with the coefficients. Comparing residuals with
        epsilon alone is the wrong threshold.
        """
        epsilon = float(self.regressor_.epsilon)
        scale = float(self.regressor_.scale_)
        n_linear = int(np.sum(self.regressor_.outliers_))
        n = int(self.regressor_.outliers_.shape[0])
        return {
            "epsilon": epsilon,
            "scale": scale,
            "linear_region_threshold": epsilon * scale,
            "n_in_linear_region": n_linear,
            "n_training_rows": n,
            "share_in_linear_region": n_linear / n,
        }


# Tree size is chosen by `python -m freight_rate select` and stored in
# artifacts/model_selection.json. These values are the fallback used by tests
# and by a backtest run before selection has been executed.
DEFAULT_LGBM_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    n_estimators=400,
    num_leaves=15,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=config.SEED,
    verbose=-1,
)


@dataclass
class TreeOnlyModel(RateModel):
    """LightGBM of log(rate), with or without absolute calendar fields."""

    calendar: str = "cyclical"
    use_quote_signal: bool = False
    params: dict = field(default_factory=lambda: dict(DEFAULT_LGBM_PARAMS))

    @property
    def name(self) -> str:
        clock = "month + day-of-year" if self.calendar == "absolute" else "no absolute time"
        return f"LightGBM only ({clock})"

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = tree_features(frame, self.use_quote_signal)
        if self.calendar == "absolute":
            X = X.assign(month=frame["date"].dt.month, day_of_year=frame["date"].dt.dayofyear)
        return X

    def fit(self, frame: pd.DataFrame) -> "TreeOnlyModel":
        self.booster_ = lgb.LGBMRegressor(**self.params)
        self.booster_.fit(
            self._features(frame), _log_target(frame), categorical_feature=TREE_CATEGORICAL
        )
        return self

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(self._features(frame))


@dataclass
class HybridModel(RateModel):
    """Structural log-rate model plus a LightGBM model of its residual."""

    trend: str = "quarterly"
    use_quote_signal: bool = False
    params: dict = field(default_factory=lambda: dict(DEFAULT_LGBM_PARAMS))

    @property
    def name(self) -> str:
        quote = "on" if self.use_quote_signal else "off"
        return f"Hybrid ({self.trend}, quote_signal {quote})"

    def fit(self, frame: pd.DataFrame) -> "HybridModel":
        self.structural_ = StructuralModel(self.trend, self.use_quote_signal).fit(frame)
        residual = _log_target(frame).to_numpy() - self.structural_.predict_log(frame)
        self.booster_ = lgb.LGBMRegressor(**self.params)
        self.booster_.fit(
            tree_features(frame, self.use_quote_signal),
            residual,
            categorical_feature=TREE_CATEGORICAL,
        )
        return self

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        features = tree_features(frame, self.use_quote_signal)
        return self.structural_.predict_log(frame) + self.booster_.predict(features)

    def feature_importance(self) -> pd.Series:
        gain = self.booster_.booster_.feature_importance(importance_type="gain")
        names = self.booster_.booster_.feature_name()
        total = float(gain.sum()) or 1.0
        return pd.Series(gain, index=names).sort_values(ascending=False) / total


def flag_training_outliers(frame: pd.DataFrame, use_quote_signal: bool = False) -> pd.Series:
    """Rows whose label is far from a structural fit on `frame` itself.

    Two passes, so the second fit is not pulled by the far rows. The threshold
    sits in the gap between ordinary residuals and a separate cluster several
    times larger. Call this on a training window only. Do not use the result
    to drop rows from a score.
    """
    keep = pd.Series(True, index=frame.index)
    for _ in range(2):
        model = StructuralModel(use_quote_signal=use_quote_signal).fit(frame[keep])
        log_ratio = _log_target(frame) - model.predict_log(frame)
        keep = log_ratio.abs() <= config.LABEL_GAP_LOG_THRESHOLD
    return ~keep


def comparison_models(choice: dict) -> list[RateModel]:
    """Models reported on every fold. The tree size is the one selection locked."""
    params = {**DEFAULT_LGBM_PARAMS, **choice["params"]}
    quote = bool(choice["use_quote_signal"])
    return [
        RatePerMileBaseline(),
        StructuralModel(trend="linear", use_quote_signal=quote),
        StructuralModel(trend="quarterly", use_quote_signal=quote),
        TreeOnlyModel(calendar="absolute", use_quote_signal=quote, params=params),
        TreeOnlyModel(calendar="cyclical", use_quote_signal=quote, params=params),
        HybridModel(trend="linear", use_quote_signal=True, params=params),
        HybridModel(trend="linear", use_quote_signal=False, params=params),
        HybridModel(trend="quarterly", use_quote_signal=True, params=params),
        HybridModel(trend="quarterly", use_quote_signal=False, params=params),
    ]


def locked_model(choice: dict) -> HybridModel:
    params = {**DEFAULT_LGBM_PARAMS, **choice["params"]}
    return HybridModel(
        trend=choice["trend"],
        use_quote_signal=bool(choice["use_quote_signal"]),
        params=params,
    )
