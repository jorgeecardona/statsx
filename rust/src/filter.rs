//! Kalman filter of the local level and the local linear trend model, for ``anomaly_scores``.
//!
//! Durbin & Koopman (2012), "Time Series Analysis by State Space Methods", 2nd ed., chapters 2
//! and 4 for the recursions, chapter 5 for the exact diffuse start. Decision D-87.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Standardised one-step errors of the local level model, NaN for the first observation and for
/// a missing one. The first value fixes the level (exact diffuse start).
fn level_errors(y: &[f64], noise: &[f64], level: f64) -> Vec<f64> {
    let mut errors = vec![f64::NAN; y.len()];
    let (mut mean, mut var) = (y[0], noise[0] + level);
    for t in 1..y.len() {
        if y[t].is_nan() {
            var += level;
            continue;
        }
        let forecast_var = var + noise[t];
        let v = y[t] - mean;
        errors[t] = v / forecast_var.sqrt();
        let gain = var / forecast_var;
        mean += gain * v;
        var = var * (1.0 - gain) + level;
    }
    errors
}

/// Standardised one-step errors of the local linear trend, NaN for the first two observations
/// and for a missing one. Two values fix the level and the slope (exact diffuse start).
fn trend_errors(y: &[f64], noise: &[f64], level: f64, slope: f64) -> Vec<f64> {
    let mut errors = vec![f64::NAN; y.len()];
    let (mut m0, mut m1) = (y[1], y[1] - y[0]);
    let (mut p00, mut p01, mut p11) = (noise[1], noise[1], noise[0] + noise[1] + level + slope);
    for t in 2..y.len() {
        m0 += m1;
        let next = (p00 + 2.0 * p01 + p11 + level, p01 + p11, p11 + slope);
        (p00, p01, p11) = next;
        if y[t].is_nan() {
            continue;
        }
        let forecast_var = p00 + noise[t];
        let v = y[t] - m0;
        errors[t] = v / forecast_var.sqrt();
        let (k0, k1) = (p00 / forecast_var, p01 / forecast_var);
        m0 += k0 * v;
        m1 += k1 * v;
        let next = (p00 - k0 * p00, p01 - k0 * p01, p11 - k1 * p01);
        (p00, p01, p11) = next;
    }
    errors
}

/// Standardised one-step errors of the local level model, or of the local linear trend when
/// `slope` is given. `noise` is the observation variance at each step, as long as `y`. `y` has at
/// least 1 (level) or 2 (trend) values and NaN for a missing one.
#[pyfunction]
#[pyo3(signature = (y, noise, level, slope=None))]
pub fn filter_errors<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    noise: PyReadonlyArray1<'py, f64>,
    level: f64,
    slope: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let y = y.as_slice()?;
    let noise = noise.as_slice()?;
    if noise.len() != y.len() {
        return Err(PyValueError::new_err("noise needs one variance for each value of y"));
    }
    let need = if slope.is_some() { 2 } else { 1 };
    if y.len() < need {
        return Err(PyValueError::new_err(format!("need at least {need} values")));
    }
    let errors = match slope {
        None => level_errors(y, noise, level),
        Some(s) => trend_errors(y, noise, level, s),
    };
    Ok(errors.into_pyarray_bound(py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_series_has_zero_errors() {
        let e = level_errors(&[3.0; 10], &[1.0; 10], 0.5);
        assert!(e[0].is_nan());
        assert!(e[1..].iter().all(|v| *v == 0.0));
        let e = trend_errors(&[3.0; 10], &[1.0; 10], 0.5, 0.1);
        assert!(e[..2].iter().all(|v| v.is_nan()));
        assert!(e[2..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn the_first_error_of_the_level_model_is_the_step_over_its_sd() {
        // forecast variance after one value: (noise + level) + noise
        let e = level_errors(&[0.0, 2.0], &[1.0; 2], 0.5);
        assert!((e[1] - 2.0 / 2.5f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn a_missing_value_gives_nan_and_widens_the_next_forecast() {
        let e = level_errors(&[0.0, f64::NAN, 1.0], &[1.0; 3], 0.5);
        assert!(e[1].is_nan());
        // variance after a gap: noise + level + level, then + noise
        assert!((e[2] - 1.0 / 3.0f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn a_noise_that_changes_by_step_is_used_at_its_step() {
        // the second value has noise 4: forecast variance (1 + 0.5) + 4
        let e = level_errors(&[0.0, 2.0], &[1.0, 4.0], 0.5);
        assert!((e[1] - 2.0 / 5.5f64.sqrt()).abs() < 1e-15);
        // a larger noise at the first value widens the first forecast
        let e = level_errors(&[0.0, 2.0], &[3.0, 1.0], 0.5);
        assert!((e[1] - 2.0 / 4.5f64.sqrt()).abs() < 1e-15);
    }
}
