//! Binary64 precision with a separate exponent for decaying sensitivities.
//! Only finite, normal or zero coefficients enter this private kernel.
use super::{Equilibrated, Error};
use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy, Default)]
pub(super) struct Wide {
    m: f64,
    e: i64,
}

fn power(e: i64) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

impl Wide {
    fn new(m: f64, e: i64) -> Self {
        if m == 0. {
            return Self::default();
        }
        debug_assert!(m.is_normal());
        let shift = ((m.to_bits() >> 52) & 2047) as i64 - 1023;
        Self {
            m: m / power(shift),
            e: e + shift,
        }
    }
    pub(super) fn of(x: f64) -> Self {
        if x.is_subnormal() {
            Self::new(x * power(54), -54)
        } else {
            Self::new(x, 0)
        }
    }
    pub(super) fn loses_bits(self, term: Self, bits: i64) -> bool {
        term.m != 0. && (self.m == 0. || self.e + bits <= term.e)
    }
    pub(super) fn difference_of_products(a: f64, b: f64, c: f64, d: f64) -> Self {
        let product = |x, y| {
            let (x, y) = (Self::of(x), Self::of(y));
            let p = x.m * y.m;
            let e = x.e + y.e;
            (Self::new(p, e), Self::new(x.m.mul_add(y.m, -p), e))
        };
        let (ab, ab_error) = product(a, b);
        let (cd, cd_error) = product(c, d);
        (ab - cd) + (ab_error - cd_error)
    }
    pub(super) fn quotient(numerator: f64, denominator: f64) -> (Self, Self) {
        let n = Self::of(numerator);
        let d = Self::of(denominator);
        let ratio = n.m / d.m;
        let remainder = (-ratio).mul_add(d.m, n.m);
        let e = n.e - d.e;
        (Self::new(ratio, e), Self::new(remainder / d.m, e))
    }
    pub(super) fn add_with_error(self, other: Self) -> (Self, Self) {
        let (big, small) = if self.larger(other) {
            (self, other)
        } else {
            (other, self)
        };
        let sum = big + small;
        (sum, (big - sum) + small)
    }
    fn abs(self) -> Self {
        Self {
            m: self.m.abs(),
            ..self
        }
    }
    pub(super) fn larger(self, b: Self) -> bool {
        self.m != 0. && (b.m == 0. || self.e > b.e || (self.e == b.e && self.m.abs() > b.m.abs()))
    }
    fn round(self) -> Result<f64, Error> {
        if self.e > 1023 {
            return Err(Error::Range);
        }
        if self.e < -1075 {
            return Ok(0.);
        }
        if self.e < -1022 {
            return Ok((self.m * power(self.e + 54)) * power(-54));
        }
        Ok(self.m * power(self.e))
    }
}
impl Add for Wide {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        if self.m == 0. {
            return b;
        }
        if b.m == 0. {
            return self;
        }
        let (big, small) = if self.e >= b.e { (self, b) } else { (b, self) };
        // Below half an ulp even at a power-of-two binade boundary.
        if big.e - small.e > 55 {
            return big;
        }
        Self::new(big.m + small.m * power(small.e - big.e), big.e)
    }
}
impl Sub for Wide {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + Self { m: -b.m, ..b }
    }
}
impl Mul<f64> for Wide {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        let v = Self::of(b);
        Self::new(self.m * v.m, self.e + v.e)
    }
}
impl Div<f64> for Wide {
    type Output = Self;
    fn div(self, b: f64) -> Self {
        let v = Self::of(b);
        Self::new(self.m / v.m, self.e - v.e)
    }
}

/// Each physical output group has its own norm. A tiny entire group
/// cannot be discarded just because a different quantity is large.
pub(super) fn export(v: &[Wide]) -> Result<Vec<f64>, Error> {
    let peak = v
        .iter()
        .copied()
        .fold(Wide::default(), |a, b| if b.larger(a) { b } else { a });
    let mut result = Vec::with_capacity(v.len());
    for &x in v {
        let f = x.round()?;
        if (x - Wide::of(f)).larger(peak * f64::EPSILON) {
            return Err(Error::Range);
        }
        result.push(f);
    }
    Ok(result)
}

impl Equilibrated {
    pub(super) fn sensitivity(&self, b: &[Wide]) -> Result<Vec<Wide>, Error> {
        let rhs: Vec<_> = b.iter().zip(&self.scale).map(|(&v, &s)| v / s).collect();
        let mut z = rhs.clone();
        let lower = self.factor.multipliers();
        for (i, &l) in lower.iter().enumerate() {
            z[i + 1] = z[i + 1] - z[i] * l;
        }
        for (v, &d) in z.iter_mut().zip(self.factor.pivots()) {
            *v = *v / d;
        }
        for (i, &l) in lower.iter().enumerate().rev() {
            z[i] = z[i] - z[i + 1] * l;
        }
        // Componentwise backward error, including the far end of a tail.
        for i in 0..z.len() {
            let mut r = z[i] - rhs[i];
            let mut size = z[i].abs() + rhs[i].abs();
            for j in [i.checked_sub(1), (i + 1 < z.len()).then_some(i + 1)]
                .into_iter()
                .flatten()
            {
                let term = z[j] * self.off[i.min(j)];
                r = r + term;
                size = size + term.abs();
            }
            if r.larger(size * (128. * f64::EPSILON)) {
                return Err(Error::Range);
            }
        }
        for (v, &s) in z.iter_mut().zip(&self.scale) {
            *v = *v / s;
        }
        Ok(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn amplification_after_substitution() {
        // A well-conditioned unit diagonal system with a tail at 2^-1200.
        let e = power(-600);
        let h = Equilibrated {
            scale: vec![1., 1., power(-400)],
            off: vec![e, e],
            factor: crate::ldlt::Ldlt::factor(&[1.; 3], &[e, e]).unwrap(),
            norm: 1.,
            condition: 1.,
        };
        let y = h
            .sensitivity(&[Wide::of(1.), Wide::default(), Wide::default()])
            .unwrap();
        assert_eq!(export(&y).unwrap(), [1., -e, power(-800)]);
        assert_eq!(export(&[y[2] * power(800)]).unwrap(), [1.]);
    }

    #[test]
    fn delayed_rounding_and_group_loss() {
        let tiny = Wide::of(power(-1000)) * power(-200);
        assert_eq!(export(&[tiny]), Err(Error::Range));
        assert_eq!(export(&[tiny, Wide::of(1.)]).unwrap(), [0., 1.]);
        assert_eq!(export(&[tiny * power(1000)]).unwrap(), [power(-200)]);
        assert_eq!(export(&[Wide::of(f64::MAX) * 2.]), Err(Error::Range));
        let min = f64::from_bits(1);
        assert_eq!(export(&[Wide::of(min)]).unwrap(), [min]);
    }
}
