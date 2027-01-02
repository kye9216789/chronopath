const MAX_DEGREE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Error {
    InvalidInput,
    UnsupportedDegree,
    Inconclusive,
}

type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Interval(pub(crate) f64, pub(crate) f64);

impl Interval {
    const ZERO: Self = Self(0., 0.);
    const ONE: Self = Self(1., 1.);

    pub(crate) fn point(x: f64) -> Result<Self> {
        x.is_finite()
            .then_some(Self(x, x))
            .ok_or(Error::InvalidInput)
    }

    fn outward(lo: f64, hi: f64) -> Result<Self> {
        let bounds = Self(lo.next_down(), hi.next_up());
        if bounds.0.is_finite() && bounds.1.is_finite() && bounds.0 <= bounds.1 {
            Ok(bounds)
        } else {
            Err(Error::Inconclusive)
        }
    }

    pub(crate) fn add(self, rhs: Self) -> Result<Self> {
        if self == Self::ZERO {
            return Ok(rhs);
        }
        if rhs == Self::ZERO {
            return Ok(self);
        }
        Self::outward(self.0 + rhs.0, self.1 + rhs.1)
    }

    pub(crate) fn sub(self, rhs: Self) -> Result<Self> {
        if self.0 == self.1 && self == rhs {
            return Ok(Self::ZERO);
        }
        self.add(Self(-rhs.1, -rhs.0))
    }

    pub(crate) fn mul(self, rhs: Self) -> Result<Self> {
        if self == Self::ZERO || rhs == Self::ZERO {
            return Ok(Self::ZERO);
        }
        if self == Self::ONE {
            return Ok(rhs);
        }
        if rhs == Self::ONE {
            return Ok(self);
        }
        let a = self.0 * rhs.0;
        let b = self.0 * rhs.1;
        let c = self.1 * rhs.0;
        let d = self.1 * rhs.1;
        Self::outward(a.min(b).min(c.min(d)), a.max(b).max(c.max(d)))
    }

    pub(crate) fn div_positive(self, rhs: Self) -> Result<Self> {
        if rhs.0 <= 0. {
            return Err(Error::Inconclusive);
        }
        if self == Self::ZERO || rhs == Self::ONE {
            return Ok(self);
        }
        let lo = self.0 / if self.0 < 0. { rhs.0 } else { rhs.1 };
        let hi = self.1 / if self.1 > 0. { rhs.0 } else { rhs.1 };
        Self::outward(lo, hi)
    }
}

fn choose(n: usize, k: usize) -> u64 {
    (0..k.min(n - k)).fold(1, |c, i| c * (n - i) as u64 / (i + 1) as u64)
}

fn product_weight(m: usize, i: usize, n: usize, j: usize) -> Result<Interval> {
    let numerator = choose(m, i) * choose(n, j);
    let denominator = choose(m + n, i + j);
    if numerator == denominator {
        return Ok(Interval::ONE);
    }
    let ratio = numerator as f64 / denominator as f64;
    Interval::outward(ratio, ratio)
}

#[derive(Clone, Debug)]
pub(crate) struct Bernstein {
    span: [f64; 2],
    controls: Vec<Interval>,
}

impl Bernstein {
    fn endpoints([lo, hi]: [f64; 2]) -> Result<[Interval; 2]> {
        if lo >= hi {
            return Err(Error::InvalidInput);
        }
        Ok([Interval::point(lo)?, Interval::point(hi)?])
    }

    pub(crate) fn from_controls(bounds: &[[f64; 2]], span: [f64; 2]) -> Result<Self> {
        Self::endpoints(span)?;
        if bounds.is_empty() {
            return Err(Error::InvalidInput);
        }
        if bounds.len() > MAX_DEGREE + 1 {
            return Err(Error::UnsupportedDegree);
        }
        let mut controls = Vec::with_capacity(bounds.len());
        for &[lo, hi] in bounds {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(Error::InvalidInput);
            }
            controls.push(Interval(lo, hi));
        }
        Ok(Self { span, controls })
    }

    pub(crate) fn from_linear(values: [f64; 2], span: [f64; 2]) -> Result<Self> {
        Self::endpoints(span)?;
        Ok(Self {
            span,
            controls: vec![Interval::point(values[0])?, Interval::point(values[1])?],
        })
    }

    pub(crate) fn from_power(
        coeffs: &[f64],
        origin: f64,
        span: [f64; 2],
        order: usize,
    ) -> Result<Self> {
        if coeffs.is_empty() || !coeffs.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidInput);
        }
        if coeffs.len() > MAX_DEGREE + 1 || order > MAX_DEGREE {
            return Err(Error::UnsupportedDegree);
        }
        let [lo, hi] = Self::endpoints(span)?;
        let origin = Interval::point(origin)?;
        let mut out = Self {
            span,
            controls: vec![Interval::ZERO],
        };
        if order >= coeffs.len() {
            return Ok(out);
        }
        let affine = Self {
            span,
            controls: vec![lo.sub(origin)?, hi.sub(origin)?],
        };
        for (i, &c) in coeffs.iter().enumerate().skip(order).rev() {
            let mut term = Interval::point(c)?;
            for factor in i - order + 1..=i {
                term = term.mul(Interval::point(factor as f64)?)?;
            }
            if i + 1 < coeffs.len() {
                out = out.product(&affine)?;
            }
            for value in &mut out.controls {
                *value = value.add(term)?;
            }
        }
        Ok(out)
    }

    pub(crate) fn derivative(&self) -> Result<Self> {
        let degree = self.controls.len() - 1;
        let mut controls = Vec::with_capacity(degree.max(1));
        if degree == 0 {
            controls.push(Interval::ZERO);
        } else {
            let [lo, hi] = Self::endpoints(self.span)?;
            let width = hi.sub(lo)?;
            for pair in self.controls.windows(2) {
                controls.push(
                    pair[1]
                        .sub(pair[0])?
                        .div_positive(width)?
                        .mul(Interval::point(degree as f64)?)?,
                );
            }
        }
        Ok(Self {
            span: self.span,
            controls,
        })
    }

    pub(crate) fn product(&self, rhs: &Self) -> Result<Self> {
        if self.span != rhs.span {
            return Err(Error::InvalidInput);
        }
        let m = self.controls.len() - 1;
        let n = rhs.controls.len() - 1;
        if m + n > MAX_DEGREE {
            return Err(Error::UnsupportedDegree);
        }
        let mut controls = vec![Interval::ZERO; m + n + 1];
        for (i, &a) in self.controls.iter().enumerate() {
            for (j, &b) in rhs.controls.iter().enumerate() {
                let term = a.mul(b)?.mul(product_weight(m, i, n, j)?)?;
                controls[i + j] = controls[i + j].add(term)?;
            }
        }
        Ok(Self {
            span: self.span,
            controls,
        })
    }

    pub(crate) fn add(&self, rhs: &Self) -> Result<Self> {
        if self.span != rhs.span {
            return Err(Error::InvalidInput);
        }
        let (a, b) = if self.controls.len() <= rhs.controls.len() {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let extra = b.controls.len() - a.controls.len();
        let mut out = if extra == 0 {
            a.clone()
        } else {
            a.product(&Self {
                span: self.span,
                controls: vec![Interval::ONE; extra + 1],
            })?
        };
        for (v, &w) in out.controls.iter_mut().zip(&b.controls) {
            *v = v.add(w)?;
        }
        Ok(out)
    }

    pub(crate) fn split(&self, s: f64) -> Result<(Self, Self)> {
        let [a, b] = self.span;
        if !(a < s && s < b) {
            return Err(Error::InvalidInput);
        }
        let [lo, hi] = Self::endpoints(self.span)?;
        let mid = Interval::point(s)?;
        let width = hi.sub(lo)?;
        let t = mid.sub(lo)?.div_positive(width)?;
        let w = hi.sub(mid)?.div_positive(width)?;
        let mut row = self.controls.clone();
        let mut left = Vec::with_capacity(row.len());
        let mut right = Vec::with_capacity(row.len());
        for n in (1..=row.len()).rev() {
            left.push(row[0]);
            right.push(row[n - 1]);
            for i in 0..n - 1 {
                row[i] = row[i].mul(w)?.add(row[i + 1].mul(t)?)?;
            }
        }
        right.reverse();
        Ok((
            Self {
                span: [a, s],
                controls: left,
            },
            Self {
                span: [s, b],
                controls: right,
            },
        ))
    }

    pub(crate) fn restrict(&self, span: [f64; 2]) -> Result<Self> {
        Self::endpoints(span)?;
        let [a, b] = span;
        if a < self.span[0] || b > self.span[1] {
            return Err(Error::InvalidInput);
        }
        let right = if a == self.span[0] {
            self.clone()
        } else {
            self.split(a)?.1
        };
        if b == self.span[1] {
            Ok(right)
        } else {
            Ok(right.split(b)?.0)
        }
    }

    pub(crate) fn controls(&self) -> impl ExactSizeIterator<Item = [f64; 2]> + '_ {
        self.controls.iter().map(|v| [v.0, v.1])
    }

    pub(crate) fn hull(&self) -> [f64; 2] {
        let mut lo = self.controls[0].0;
        let mut hi = self.controls[0].1;
        for &Interval(a, b) in &self.controls[1..] {
            lo = lo.min(a);
            hi = hi.max(b);
        }
        [lo, hi]
    }
}

#[cfg(test)]
mod tests;
