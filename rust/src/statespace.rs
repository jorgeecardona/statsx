//! Kalman filter and fixed-interval smoother of a linear Gaussian state-space model with one
//! observation per step (``statsx.statespace``).
//!
//! The model is `y_t = Z a_t + e_t`, `a_{t+1} = T a_t + w_t`, with `e_t ~ N(0, H_t)` and
//! `w_t ~ N(0, Q)`. The covariance update is the Joseph form `P = (I - KZ) P (I - KZ)' + H K K'`,
//! symmetrised, which stays symmetric and positive semi-definite where `P = (I - KZ) P` does not.
//! Durbin & Koopman (2012), "Time Series Analysis by State Space Methods", 2nd ed., chapter 4
//! (filter and smoother), Bucy & Joseph (1968) for the Joseph form. Harvey & Koopman (1992) for
//! the auxiliary residuals. Decision D-94.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The system matrices: `t` is m x m, `z` has m entries, `q` is m x m, all row-major.
struct Model<'a> {
    m: usize,
    t: &'a [f64],
    z: &'a [f64],
    q: &'a [f64],
}

fn mat_mul(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for i in 0..m {
        for k in 0..m {
            let aik = a[i * m + k];
            if aik != 0.0 {
                for j in 0..m {
                    out[i * m + j] += aik * b[k * m + j];
                }
            }
        }
    }
    out
}

fn transpose(a: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            out[j * m + i] = a[i * m + j];
        }
    }
    out
}

fn mat_vec(a: &[f64], x: &[f64], m: usize) -> Vec<f64> {
    (0..m).map(|i| (0..m).map(|j| a[i * m + j] * x[j]).sum()).collect()
}

/// `T P T' + Q`.
fn predict_cov(model: &Model, p: &[f64]) -> Vec<f64> {
    let m = model.m;
    let tp = mat_mul(model.t, p, m);
    let mut out = mat_mul(&tp, &transpose(model.t, m), m);
    for (o, q) in out.iter_mut().zip(model.q) {
        *o += q;
    }
    out
}

/// Everything one filter step produces.
struct Step {
    mean: Vec<f64>,
    cov: Vec<f64>,
    v: f64,
    f: f64,
}

/// Update the predicted state `(a, p)` with `y` of noise variance `h`.
fn update(model: &Model, a: &[f64], p: &[f64], y: f64, h: f64) -> Step {
    let m = model.m;
    let pz = mat_vec(p, model.z, m);
    let f = model.z.iter().zip(&pz).map(|(z, v)| z * v).sum::<f64>() + h;
    let v = y - model.z.iter().zip(a).map(|(z, v)| z * v).sum::<f64>();
    let gain: Vec<f64> = pz.iter().map(|x| x / f).collect();
    let mean: Vec<f64> = a.iter().zip(&gain).map(|(x, k)| x + k * v).collect();
    // I - K Z
    let mut ikz = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            ikz[i * m + j] = f64::from(u8::from(i == j)) - gain[i] * model.z[j];
        }
    }
    let left = mat_mul(&ikz, p, m);
    let mut cov = mat_mul(&left, &transpose(&ikz, m), m);
    for i in 0..m {
        for j in 0..m {
            cov[i * m + j] += h * gain[i] * gain[j];
        }
    }
    for i in 0..m {
        for j in (i + 1)..m {
            let avg = 0.5 * (cov[i * m + j] + cov[j * m + i]);
            cov[i * m + j] = avg;
            cov[j * m + i] = avg;
        }
    }
    Step { mean, cov, v, f }
}

fn check_model(model: &Model, y: &[f64], noise: &[f64], a0: &[f64], p0: &[f64]) -> PyResult<()> {
    let m = model.m;
    if model.t.len() != m * m || model.q.len() != m * m || p0.len() != m * m {
        return Err(PyValueError::new_err("matrices must be m x m"));
    }
    if model.z.len() != m || a0.len() != m {
        return Err(PyValueError::new_err("vectors must have m entries"));
    }
    if noise.len() != y.len() {
        return Err(PyValueError::new_err("noise needs one variance for each value of y"));
    }
    Ok(())
}

/// Output of a filter run over `y`.
struct Run {
    /// Predicted mean and covariance at each step (before seeing `y_t`).
    pred_mean: Vec<Vec<f64>>,
    pred_cov: Vec<Vec<f64>>,
    /// Innovation, its variance and the gain; `None` where `y_t` is missing.
    steps: Vec<Option<Step>>,
    /// State after the last step.
    last_mean: Vec<f64>,
    last_cov: Vec<f64>,
}

fn run_filter(model: &Model, y: &[f64], noise: &[f64], a0: &[f64], p0: &[f64]) -> Run {
    let (mut a, mut p) = (a0.to_vec(), p0.to_vec());
    let mut run = Run {
        pred_mean: Vec::with_capacity(y.len()),
        pred_cov: Vec::with_capacity(y.len()),
        steps: Vec::with_capacity(y.len()),
        last_mean: Vec::new(),
        last_cov: Vec::new(),
    };
    for t in 0..y.len() {
        a = mat_vec(model.t, &a, model.m);
        p = predict_cov(model, &p);
        run.pred_mean.push(a.clone());
        run.pred_cov.push(p.clone());
        if y[t].is_nan() {
            run.steps.push(None);
        } else {
            let step = update(model, &a, &p, y[t], noise[t]);
            a = step.mean.clone();
            p = step.cov.clone();
            run.steps.push(Some(step));
        }
    }
    run.last_mean = a;
    run.last_cov = p;
    run
}

fn to_array2<'py>(py: Python<'py>, rows: Vec<f64>, n: usize, m: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
    rows.into_pyarray_bound(py).reshape([n, m])
}

fn model_of<'a>(
    t: &'a PyReadonlyArray2<'_, f64>,
    z: &'a PyReadonlyArray1<'_, f64>,
    q: &'a PyReadonlyArray2<'_, f64>,
) -> PyResult<Model<'a>> {
    Ok(Model { m: z.len()?, t: t.as_slice()?, z: z.as_slice()?, q: q.as_slice()? })
}

/// Filter `y` from the state `(mean, cov)` (the state before the first value is predicted).
/// Returns the filtered mean and variance of each state, the standardised one-step error of each
/// value (NaN where missing), the mean and variance of the next-step forecast of `y` after each
/// value (with noise `noise_next`), and the final mean and covariance.
#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn kalman_run<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    noise: PyReadonlyArray1<'py, f64>,
    noise_next: f64,
    transition: PyReadonlyArray2<'py, f64>,
    observation: PyReadonlyArray1<'py, f64>,
    state_noise: PyReadonlyArray2<'py, f64>,
    mean: PyReadonlyArray1<'py, f64>,
    cov: PyReadonlyArray2<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let model = model_of(&transition, &observation, &state_noise)?;
    let (y, noise) = (y.as_slice()?, noise.as_slice()?);
    let (a0, p0) = (mean.as_slice()?, cov.as_slice()?);
    check_model(&model, y, noise, a0, p0)?;
    let m = model.m;
    let run = run_filter(&model, y, noise, a0, p0);
    let n = y.len();
    let mut means = Vec::with_capacity(n * m);
    let mut vars = Vec::with_capacity(n * m);
    let mut errors = Vec::with_capacity(n);
    let mut fmean = Vec::with_capacity(n);
    let mut fvar = Vec::with_capacity(n);
    let (mut a, mut p) = (a0.to_vec(), p0.to_vec());
    for (t, step) in run.steps.iter().enumerate() {
        let (am, pm) = match step {
            Some(s) => {
                errors.push(s.v / s.f.sqrt());
                (s.mean.clone(), s.cov.clone())
            }
            None => {
                errors.push(f64::NAN);
                (run.pred_mean[t].clone(), run.pred_cov[t].clone())
            }
        };
        a = am;
        p = pm;
        means.extend_from_slice(&a);
        vars.extend((0..m).map(|i| p[i * m + i]));
        let next_a = mat_vec(model.t, &a, m);
        let next_p = predict_cov(&model, &p);
        let h = if t + 1 < n { noise[t + 1] } else { noise_next };
        fmean.push(model.z.iter().zip(&next_a).map(|(z, v)| z * v).sum());
        fvar.push(model.z.iter().zip(&mat_vec(&next_p, model.z, m)).map(|(z, v)| z * v).sum::<f64>() + h);
    }
    let _ = (a, p);
    Ok((
        to_array2(py, means, n, m)?,
        to_array2(py, vars, n, m)?,
        errors.into_pyarray_bound(py),
        fmean.into_pyarray_bound(py),
        fvar.into_pyarray_bound(py),
        run.last_mean.clone().into_pyarray_bound(py),
        run.last_cov.clone().into_pyarray_bound(py).reshape([m, m])?,
    ))
}

/// Fixed-interval smoother (Durbin & Koopman 2012, section 4.4) with the auxiliary residuals of
/// Harvey & Koopman (1992). Returns the smoothed mean and variance of each state, the standardised
/// observation residual of each step (NaN where missing) and the standardised state residual of
/// each component at each step.
#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn kalman_smooth<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    noise: PyReadonlyArray1<'py, f64>,
    transition: PyReadonlyArray2<'py, f64>,
    observation: PyReadonlyArray1<'py, f64>,
    state_noise: PyReadonlyArray2<'py, f64>,
    mean: PyReadonlyArray1<'py, f64>,
    cov: PyReadonlyArray2<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let model = model_of(&transition, &observation, &state_noise)?;
    let (y, noise) = (y.as_slice()?, noise.as_slice()?);
    let (a0, p0) = (mean.as_slice()?, cov.as_slice()?);
    check_model(&model, y, noise, a0, p0)?;
    let (m, n) = (model.m, y.len());
    let run = run_filter(&model, y, noise, a0, p0);
    let tt = transpose(model.t, m);
    let mut r = vec![0.0; m];
    let mut big_n: Vec<f64> = vec![0.0; m * m];
    let mut smoothed = vec![0.0; n * m];
    let mut smoothed_var = vec![0.0; n * m];
    let mut obs_resid = vec![f64::NAN; n];
    let mut state_resid = vec![f64::NAN; n * m];
    for t in (0..n).rev() {
        // r and N here are r_t and N_t (after the value at t): the state-disturbance residuals.
        for i in 0..m {
            let nii = big_n[i * m + i];
            state_resid[t * m + i] = if nii > 0.0 { r[i] / nii.sqrt() } else { f64::NAN };
        }
        let (pm, pc) = (&run.pred_mean[t], &run.pred_cov[t]);
        let (r_prev, n_prev) = match &run.steps[t] {
            Some(s) => {
                // L = T - K Z with K = T P Z' / F, i.e. T (I - P Z' Z / F).
                let pz = mat_vec(pc, model.z, m);
                let mut l = vec![0.0; m * m];
                for i in 0..m {
                    for j in 0..m {
                        l[i * m + j] = model.t[i * m + j];
                    }
                }
                let tk = mat_vec(model.t, &pz, m);
                for i in 0..m {
                    for j in 0..m {
                        l[i * m + j] -= tk[i] / s.f * model.z[j];
                    }
                }
                let lt = transpose(&l, m);
                let lr = mat_vec(&lt, &r, m);
                let r_prev: Vec<f64> =
                    (0..m).map(|i| model.z[i] * s.v / s.f + lr[i]).collect();
                let mut nm = mat_mul(&mat_mul(&lt, &big_n, m), &l, m);
                for i in 0..m {
                    for j in 0..m {
                        nm[i * m + j] += model.z[i] * model.z[j] / s.f;
                    }
                }
                // Observation residual: u = v/F - K'r, D = 1/F + K' N K, with K = T P Z' / F.
                let k: Vec<f64> = tk.iter().map(|x| x / s.f).collect();
                let kr: f64 = k.iter().zip(&r).map(|(a, b)| a * b).sum();
                let nk = mat_vec(&big_n, &k, m);
                let d = 1.0 / s.f + k.iter().zip(&nk).map(|(a, b)| a * b).sum::<f64>();
                let u = s.v / s.f - kr;
                obs_resid[t] = if d > 0.0 { u / d.sqrt() } else { f64::NAN };
                (r_prev, nm)
            }
            None => {
                let r_prev = mat_vec(&tt, &r, m);
                let nm = mat_mul(&mat_mul(&tt, &big_n, m), model.t, m);
                (r_prev, nm)
            }
        };
        r = r_prev;
        big_n = n_prev;
        // Smoothed state at t: a_t + P_t r_{t-1}; variance P_t - P_t N_{t-1} P_t.
        let pr = mat_vec(pc, &r, m);
        let pnp = mat_mul(&mat_mul(pc, &big_n, m), pc, m);
        for i in 0..m {
            smoothed[t * m + i] = pm[i] + pr[i];
            smoothed_var[t * m + i] = pc[i * m + i] - pnp[i * m + i];
        }
    }
    Ok((
        to_array2(py, smoothed, n, m)?,
        to_array2(py, smoothed_var, n, m)?,
        obs_resid.into_pyarray_bound(py),
        to_array2(py, state_resid, n, m)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local_level(q: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (vec![1.0], vec![1.0], vec![q])
    }

    #[test]
    fn the_joseph_form_keeps_the_covariance_symmetric_and_non_negative() {
        let t = [1.0, 1.0, 0.0, 1.0];
        let z = [1.0, 0.0];
        let q = [0.0; 4];
        let model = Model { m: 2, t: &t, z: &z, q: &q };
        let (mut a, mut p) = (vec![0.0; 2], vec![1e16, 0.0, 0.0, 1e16]);
        for k in 0..2000 {
            a = mat_vec(model.t, &a, 2);
            p = predict_cov(&model, &p);
            let step = update(&model, &a, &p, (k as f64).sin(), 1.0);
            a = step.mean;
            p = step.cov;
            assert!((p[1] - p[2]).abs() <= 1e-9 * p[0].abs().max(1.0));
            assert!(p[0] >= -1e-9 && p[3] >= -1e-9);
            assert!(p[0] * p[3] - p[1] * p[2] >= -1e-6 * p[0].abs().max(1.0) * p[3].abs().max(1.0));
        }
    }

    #[test]
    fn the_local_level_filter_follows_the_scalar_recursion() {
        let (t, z, q) = local_level(0.5);
        let model = Model { m: 1, t: &t, z: &z, q: &q };
        let run = run_filter(&model, &[0.0, 2.0], &[1.0, 1.0], &[0.0], &[1e8]);
        // After the first value the level is ~0 with variance ~ H; the second error is
        // 2 / sqrt(forecast variance) with forecast variance (H + level) + H.
        let s = run.steps[1].as_ref().unwrap();
        assert!((s.f - 2.5).abs() < 1e-6);
        assert!((s.v - 2.0).abs() < 1e-6);
    }

    #[test]
    fn a_missing_value_leaves_the_prediction() {
        let (t, z, q) = local_level(0.5);
        let model = Model { m: 1, t: &t, z: &z, q: &q };
        let run = run_filter(&model, &[0.0, f64::NAN, 1.0], &[1.0; 3], &[0.0], &[1e8]);
        assert!(run.steps[1].is_none());
        // no update at the gap: the variance grows by the state noise only
        assert!((run.pred_cov[2][0] - run.pred_cov[1][0] - 0.5).abs() < 1e-6);
    }
}
