//! No-pivot LDLᵀ for real symmetric positive definite tridiagonals.
//! Both factorization and a solve take linear time and storage.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorError {
    Shape,
    NonFinite,
    /// Nonpositive or numerically unresolved Schur complement.
    Pivot(usize),
    Range(usize),
}

#[derive(Debug, Clone)]
pub struct Ldlt {
    diagonal: Vec<f64>,
    lower: Vec<f64>,
}

// A zero addend cannot cancel a nonzero exact product. Detect that
// underflow as well as nonzero subnormal substitution results.
fn substitute(l: f64, known: f64, rhs: f64, index: usize) -> Result<f64, FactorError> {
    let v = (-l).mul_add(known, rhs);
    if !v.is_finite() || v.is_subnormal() || (v == 0. && rhs == 0. && l != 0. && known != 0.) {
        return Err(FactorError::Range(index));
    }
    Ok(v)
}

impl Ldlt {
    /// off[i] is A[i,i+1] = A[i+1,i]. No damping or pivot replacement.
    pub fn factor(diag: &[f64], off: &[f64]) -> Result<Self, FactorError> {
        if diag.is_empty() || off.len() != diag.len() - 1 {
            return Err(FactorError::Shape);
        }
        if diag.iter().chain(off).any(|v| !v.is_finite()) {
            return Err(FactorError::NonFinite);
        }
        let mut diagonal = diag.to_vec();
        let mut lower = Vec::with_capacity(off.len());
        // Inductively bound the exact Schur pivot from below. Divide
        // before multiplying to avoid forming e² outside float64 range.
        let mut pivot_floor = diag[0];
        for i in 0..diag.len() {
            if i > 0 {
                let e = off[i - 1];
                let l = e / diagonal[i - 1];
                if !l.is_finite() || (e != 0. && !l.is_normal()) {
                    return Err(FactorError::Range(i - 1));
                }
                pivot_floor = if e == 0. {
                    diag[i] // independent block
                } else {
                    let ratio_ceiling = (e.abs() / pivot_floor).next_up();
                    (-ratio_ceiling).mul_add(e.abs(), diag[i]).next_down()
                };
                lower.push(l);
                diagonal[i] = (-l).mul_add(e, diag[i]);
            }
            let d = diagonal[i];
            // Local cancellation guard relative to the input diagonal.
            // Do not conflate a small global scale with a bad pivot.
            if !pivot_floor.is_finite()
                || pivot_floor <= 8. * f64::EPSILON * diag[i].abs()
                || !d.is_normal()
                || d <= 0.
            {
                return Err(FactorError::Pivot(i));
            }
        }
        Ok(Self { diagonal, lower })
    }

    pub(crate) fn multipliers(&self) -> &[f64] {
        &self.lower
    }

    pub fn pivots(&self) -> &[f64] {
        &self.diagonal
    }

    /// Solve for another RHS without modifying the factors or the input.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, FactorError> {
        if rhs.len() != self.diagonal.len() {
            return Err(FactorError::Shape);
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(FactorError::NonFinite);
        }
        let mut x = rhs.to_vec();
        for (i, &l) in self.lower.iter().enumerate() {
            x[i + 1] = substitute(l, x[i], x[i + 1], i + 1)?;
        }
        for (i, (v, d)) in x.iter_mut().zip(&self.diagonal).enumerate() {
            let nonzero = *v != 0.;
            *v /= d;
            if !v.is_finite() || (nonzero && !v.is_normal()) {
                return Err(FactorError::Range(i));
            }
        }
        for (i, &l) in self.lower.iter().enumerate().rev() {
            x[i] = substitute(l, x[i + 1], x[i], i)?;
        }
        Ok(x)
    }
}
