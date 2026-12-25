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
        for i in 0..diag.len() {
            if i > 0 {
                let e = off[i - 1];
                let l = e / diagonal[i - 1];
                if !l.is_finite() || (e != 0. && !l.is_normal()) {
                    return Err(FactorError::Range(i - 1));
                }
                lower.push(l);
                diagonal[i] = (-l).mul_add(e, diag[i]);
            }
            let d = diagonal[i];
            // Local cancellation guard relative to the input diagonal.
            // Do not conflate a small global scale with a bad pivot.
            if !d.is_finite() || d <= 8. * f64::EPSILON * diag[i].abs() || !d.is_normal() {
                return Err(FactorError::Pivot(i));
            }
        }
        Ok(Self { diagonal, lower })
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
            x[i + 1] = (-l).mul_add(x[i], x[i + 1]);
            if !x[i + 1].is_finite() {
                return Err(FactorError::Range(i + 1));
            }
        }
        for (i, (v, d)) in x.iter_mut().zip(&self.diagonal).enumerate() {
            let nonzero = *v != 0.;
            *v /= d;
            if !v.is_finite() || (nonzero && *v == 0.) {
                return Err(FactorError::Range(i));
            }
        }
        for (i, &l) in self.lower.iter().enumerate().rev() {
            x[i] = (-l).mul_add(x[i + 1], x[i]);
            if !x[i].is_finite() {
                return Err(FactorError::Range(i));
            }
        }
        Ok(x)
    }
}
