//! Kalman filter of the local level and the local linear trend model, for ``anomaly_scores``.
//!
//! Durbin & Koopman (2012), "Time Series Analysis by State Space Methods", 2nd ed., chapters 2
//! and 4 for the recursions, chapter 5 for the exact diffuse start. Decisions D-87 and D-95.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Which errors stay out of the state, and for how many in a row (decision D-95).
///
/// An error below `low` or above `high` is not used to update the state: it is skipped like a
/// missing value. When more than `max_run` are skipped in a row, the next one is used (a shift of
/// the level is not an outlier) and its index is reported.
#[derive(Clone, Copy)]
struct Policy {
    low: f64,
    high: f64,
    max_run: usize,
}

impl Policy {
    const NONE: Policy = Policy { low: f64::NEG_INFINITY, high: f64::INFINITY, max_run: usize::MAX };

    /// True when the error at hand is skipped; `run` counts the skipped ones in a row.
    fn skips(&self, e: f64, run: &mut usize, broke: &mut Option<usize>, t: usize) -> bool {
        if e >= self.low && e <= self.high {
            *run = 0;
            return false;
        }
        *run += 1;
        if *run > self.max_run {
            if broke.is_none() {
                *broke = Some(t);
            }
            *run = 0;
            return false;
        }
        true
    }
}

/// Standardised one-step errors of the local level model, NaN for the first observation and for
/// a missing one. The first value fixes the level (exact diffuse start).
#[cfg(test)]
fn level_errors(y: &[f64], noise: &[f64], level: f64) -> Vec<f64> {
    level_pass(y, noise, level, Policy::NONE).0
}

fn level_pass(y: &[f64], noise: &[f64], level: f64, policy: Policy) -> (Vec<f64>, Option<usize>) {
    let (mut run, mut broke) = (0usize, None);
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
        if policy.skips(errors[t], &mut run, &mut broke, t) {
            var += level;
            continue;
        }
        let gain = var / forecast_var;
        mean += gain * v;
        var = var * (1.0 - gain) + level;
    }
    (errors, broke)
}

/// Standardised one-step errors of the local linear trend, NaN for the first two observations
/// and for a missing one. Two values fix the level and the slope (exact diffuse start).
#[cfg(test)]
fn trend_errors(y: &[f64], noise: &[f64], level: f64, slope: f64) -> Vec<f64> {
    trend_pass(y, noise, level, slope, Policy::NONE).0
}

fn trend_pass(
    y: &[f64],
    noise: &[f64],
    level: f64,
    slope: f64,
    policy: Policy,
) -> (Vec<f64>, Option<usize>) {
    let (mut run, mut broke) = (0usize, None);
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
        if policy.skips(errors[t], &mut run, &mut broke, t) {
            continue;
        }
        let (k0, k1) = (p00 / forecast_var, p01 / forecast_var);
        m0 += k0 * v;
        m1 += k1 * v;
        let next = (p00 - k0 * p00, p01 - k0 * p01, p11 - k1 * p01);
        (p00, p01, p11) = next;
    }
    (errors, broke)
}

fn run_pass(
    y: &[f64],
    noise: &[f64],
    level: f64,
    slope: Option<f64>,
    policy: Policy,
) -> PyResult<(Vec<f64>, Option<usize>)> {
    if noise.len() != y.len() {
        return Err(PyValueError::new_err("noise needs one variance for each value of y"));
    }
    let need = if slope.is_some() { 2 } else { 1 };
    if y.len() < need {
        return Err(PyValueError::new_err(format!("need at least {need} values")));
    }
    Ok(match slope {
        None => level_pass(y, noise, level, policy),
        Some(s) => trend_pass(y, noise, level, s, policy),
    })
}

/// Exponentially weighted mean: `m_0 = y_0`, `m_t = m_(t-1) + weight (y_t - m_(t-1))`.
#[pyfunction]
pub fn ewma<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    weight: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let y = y.as_slice()?;
    if y.is_empty() {
        return Err(PyValueError::new_err("need at least 1 value"));
    }
    let mut out = Vec::with_capacity(y.len());
    let mut m = y[0];
    for v in y {
        m += weight * (v - m);
        out.push(m);
    }
    Ok(out.into_pyarray_bound(py))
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
    let (errors, _) = run_pass(y.as_slice()?, noise.as_slice()?, level, slope, Policy::NONE)?;
    Ok(errors.into_pyarray_bound(py))
}

/// As `filter_errors`, but an error below `low` or above `high` is not used to update the state,
/// and the first value after more than `max_run` skipped in a row is used. Returns the errors and
/// the index of that value, or -1 when there is none.
#[pyfunction]
#[pyo3(signature = (y, noise, level, low, high, max_run, slope=None))]
#[allow(clippy::too_many_arguments)]
pub fn filter_errors_robust<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    noise: PyReadonlyArray1<'py, f64>,
    level: f64,
    low: f64,
    high: f64,
    max_run: usize,
    slope: Option<f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, i64)> {
    let policy = Policy { low, high, max_run };
    let (errors, broke) = run_pass(y.as_slice()?, noise.as_slice()?, level, slope, policy)?;
    Ok((errors.into_pyarray_bound(py), broke.map_or(-1, |t| t as i64)))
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

    #[test]
    fn a_flagged_value_stays_out_of_the_state_and_a_long_run_is_a_shift() {
        let mut y = vec![0.0; 30];
        y[10] = 20.0;
        let policy = Policy { low: -3.0, high: 3.0, max_run: 2 };
        let (e, broke) = level_pass(&y, &[1.0; 30], 0.01, policy);
        assert!(broke.is_none());
        // the next value is not disturbed by the skipped one
        assert!(e[11].abs() < 0.2);
        let (plain, _) = level_pass(&y, &[1.0; 30], 0.01, Policy::NONE);
        assert!(plain[11].abs() > 1.0);
        // a lasting shift: more than 2 flagged in a row breaks at the third
        let shifted: Vec<f64> = (0..30).map(|t| if t >= 15 { 20.0 } else { 0.0 }).collect();
        let (_, broke) = level_pass(&shifted, &[1.0; 30], 0.01, policy);
        assert_eq!(broke, Some(17));
    }
}
