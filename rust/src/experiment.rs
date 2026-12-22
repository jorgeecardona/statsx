//! Likelihood ratio of the split check of an experiment (``statsx.experiment.split_check``).
//!
//! A Dirichlet mixture centred on the stated shares, over the multinomial of those shares. The ratio
//! is a martingale when the split is right (Lindon & Malek 2020, arXiv 2011.03567). Decision D-92.
//!
//! Also the sums by unit of a ratio metric (`unit_totals`), one pass over the rows.

use std::collections::HashMap;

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

/// Sums of `y` and `x` by unit (one pass), the number of treated rows and of rows of each unit,
/// and the raw moments of the rows of each arm: `[n, sum x, sum y, sum xx, sum xy, sum yy]` for the
/// treated rows, then for the control rows. Units come in the order of their first row.
/// `codes` are integer labels of the unit; a dense range is indexed directly, else hashed.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn unit_totals<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, i64>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    treated: PyReadonlyArray1<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let (codes, y, x, treated) = (codes.as_slice()?, y.as_slice()?, x.as_slice()?, treated.as_slice()?);
    let n = codes.len();
    if y.len() != n || x.len() != n || treated.len() != n {
        return Err(PyValueError::new_err("codes, y, x and treated need one value per row"));
    }
    let (lo, hi) = codes.iter().fold((i64::MAX, i64::MIN), |(a, b), c| (a.min(*c), b.max(*c)));
    let span = if n == 0 { 0 } else { (hi as i128 - lo as i128 + 1) as usize };
    let dense = n > 0 && span <= 8 * n;
    let mut table = if dense { vec![usize::MAX; span] } else { Vec::new() };
    let mut map: HashMap<i64, usize> = HashMap::new();
    let (mut uy, mut ux, mut ut, mut rows) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut moments = [0.0f64; 12];
    for i in 0..n {
        let slot = if dense {
            &mut table[(codes[i] - lo) as usize]
        } else {
            map.entry(codes[i]).or_insert(usize::MAX)
        };
        if *slot == usize::MAX {
            *slot = uy.len();
            uy.push(0.0);
            ux.push(0.0);
            ut.push(0.0);
            rows.push(0.0);
        }
        let u = *slot;
        uy[u] += y[i];
        ux[u] += x[i];
        ut[u] += treated[i];
        rows[u] += 1.0;
        let m = &mut moments[if treated[i] > 0.5 { 0 } else { 6 }..];
        m[0] += 1.0;
        m[1] += x[i];
        m[2] += y[i];
        m[3] += x[i] * x[i];
        m[4] += x[i] * y[i];
        m[5] += y[i] * y[i];
    }
    Ok((
        uy.into_pyarray_bound(py),
        ux.into_pyarray_bound(py),
        ut.into_pyarray_bound(py),
        rows.into_pyarray_bound(py),
        moments.to_vec().into_pyarray_bound(py),
    ))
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
