//! Likelihood ratio of the split check of an experiment (``statsx.experiment.split_check``).
//!
//! A Dirichlet mixture centred on the stated shares, over the multinomial of those shares. The ratio
//! is a martingale when the split is right (Lindon & Malek 2020, arXiv 2011.03567). Decision D-92.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::special::lgamma;

/// Log of the mixture likelihood ratio for the cumulative counts of one look.
fn log_ratio(counts: &[f64], shares: &[f64], strength: f64) -> f64 {
    let n: f64 = counts.iter().sum();
    let mut value = lgamma(strength) - lgamma(strength + n);
    for (c, s) in counts.iter().zip(shares) {
        let alpha = strength * s;
        value += lgamma(alpha + c) - lgamma(alpha) - c * s.ln();
    }
    value
}

/// Log of the mixture likelihood ratio at each look: one row of `counts` per look, one column per arm.
#[pyfunction]
pub fn split_log_ratio<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray2<'py, f64>,
    shares: PyReadonlyArray1<'py, f64>,
    strength: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let counts = counts.as_array();
    let shares = shares.as_slice()?;
    if counts.ncols() != shares.len() {
        return Err(PyValueError::new_err("counts and shares need the same number of arms"));
    }
    let out: Vec<f64> = counts
        .rows()
        .into_iter()
        .map(|row| log_ratio(&row.to_vec(), shares, strength))
        .collect();
    Ok(out.into_pyarray_bound(py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_units_give_a_ratio_of_one() {
        assert!(log_ratio(&[0.0, 0.0], &[0.5, 0.5], 10.0).abs() < 1e-12);
    }

    #[test]
    fn a_split_on_the_shares_has_a_ratio_below_one_and_a_broken_one_above() {
        assert!(log_ratio(&[500.0, 500.0], &[0.5, 0.5], 1000.0) < 0.0);
        assert!(log_ratio(&[600.0, 400.0], &[0.5, 0.5], 1000.0) > 0.0);
    }

    #[test]
    fn the_ratio_of_two_arms_is_a_beta_binomial_over_a_binomial() {
        // scipy: betabinom.logpmf(530, 1000, 5, 5) - binom.logpmf(530, 1000, 0.5)
        let got = log_ratio(&[530.0, 470.0], &[0.5, 0.5], 10.0);
        assert!((got + 0.5472747923073147).abs() < 1e-9);
    }
}
