//! Linear return forecast.
//!
//! The forecast is `sum_i coef_i * clip(x_i / scale_i)`, in basis points. Scaling it by
//! current volatility was tested and rejected: the edge does not grow with volatility, and
//! doing so roughly doubled the forecasts in busy markets. There is no intercept, because a
//! constant drift is not a signal; that also keeps buying and selling symmetric.

use crate::features::{FEATURE_NAMES, N_FEATURES, Snapshot};
use serde::{Deserialize, Serialize};

/// Fitted model as written by the research pipeline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AlphaModel {
    pub symbol: String,
    pub horizon_ms: i64,
    pub features: Vec<String>,
    pub scale: Vec<f64>,
    /// Basis points per unit of standardized feature.
    pub coef: Vec<f64>,
    /// Standardized features are limited to this magnitude.
    pub clip: f64,
}

/// Validated model, laid out for evaluation.
#[derive(Clone, Debug)]
pub struct Alpha {
    weight: [f64; N_FEATURES],
    limit: [f64; N_FEATURES],
    pub horizon_ms: i64,
}

impl AlphaModel {
    /// Check the model against the features this build computes. A model fitted on another
    /// feature set must not run: the numbers would be plausible and meaningless.
    pub fn compile(&self) -> Result<Alpha, String> {
        if self.features != FEATURE_NAMES {
            return Err(format!(
                "model expects features {:?}, engine has {FEATURE_NAMES:?}",
                self.features
            ));
        }
        if self.scale.len() != N_FEATURES || self.coef.len() != N_FEATURES {
            return Err("scale and coef must have one entry per feature".into());
        }
        if !self.scale.iter().all(|s| s.is_finite() && *s > 0.0)
            || !self.coef.iter().all(|c| c.is_finite())
        {
            return Err("scales must be positive and coefficients finite".into());
        }
        if !(1..=86_400_000).contains(&self.horizon_ms) || self.clip.is_nan() || self.clip <= 0.0 {
            return Err("the horizon must be within a day and clip must be positive".into());
        }
        let mut a = Alpha {
            weight: [0.0; N_FEATURES],
            limit: [0.0; N_FEATURES],
            horizon_ms: self.horizon_ms,
        };
        for i in 0..N_FEATURES {
            a.weight[i] = self.coef[i] / self.scale[i];
            a.limit[i] = self.clip * self.scale[i];
        }
        Ok(a)
    }
}

impl Alpha {
    /// Expected mid move over the horizon, in basis points.
    pub fn forecast_bps(&self, s: &Snapshot) -> f64 {
        (0..N_FEATURES).map(|i| self.weight[i] * s.x[i].clamp(-self.limit[i], self.limit[i])).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Quote;

    fn model() -> AlphaModel {
        AlphaModel {
            symbol: "X".into(),
            horizon_ms: 4000,
            features: FEATURE_NAMES.map(String::from).to_vec(),
            scale: vec![2.0; N_FEATURES],
            coef: vec![0.1; N_FEATURES],
            clip: 3.0,
        }
    }

    fn snap(x: f64) -> Snapshot {
        let quote = Quote { bid_px: 1, bid_qty: 1, ask_px: 2, ask_qty: 1 };
        Snapshot { ts: 0, x: [x; N_FEATURES], quote, sigma_bps: 0.5 }
    }

    #[test]
    fn forecast_is_linear_symmetric_and_clipped() {
        let a = model().compile().unwrap();
        // 13 features * 0.1 bps * (1 / 2)
        assert!((a.forecast_bps(&snap(1.0)) - 0.65).abs() < 1e-12);
        assert_eq!(a.forecast_bps(&snap(1e9)), a.forecast_bps(&snap(6.0)));
        assert_eq!(a.forecast_bps(&snap(-1.0)), -a.forecast_bps(&snap(1.0)));
    }

    #[test]
    fn incompatible_models_are_refused() {
        let mut m = model();
        m.features.swap(1, 2);
        assert!(m.compile().is_err());
        let mut m = model();
        m.scale[0] = 0.0;
        assert!(m.compile().is_err());
        let mut m = model();
        m.coef.pop();
        assert!(m.compile().is_err());
    }
}
