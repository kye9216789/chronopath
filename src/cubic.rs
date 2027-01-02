use crate::{
    bernstein::{Bernstein, Error as PolynomialError, Interval},
    certificate::supported_arithmetic,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    UnsupportedArithmetic,
    Inconclusive,
}

impl From<PolynomialError> for Error {
    fn from(value: PolynomialError) -> Self {
        match value {
            PolynomialError::InvalidInput | PolynomialError::UnsupportedDegree => {
                Self::InvalidInput
            }
            PolynomialError::Inconclusive => Self::Inconclusive,
        }
    }
}

type Result<T> = std::result::Result<T, Error>;

fn check_arithmetic() -> Result<()> {
    supported_arithmetic()
        .then_some(())
        .ok_or(Error::UnsupportedArithmetic)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
    Interior,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Join(usize);

impl Join {
    pub fn multiplicity(self) -> usize {
        self.0
    }

    pub fn continuous(self, order: usize) -> bool {
        order < 4 - self.0
    }
}

#[derive(Debug)]
pub struct Jets {
    pub(crate) rows: [Bernstein; 3],
}

impl Jets {
    pub fn controls(&self, order: usize) -> Result<impl ExactSizeIterator<Item = [f64; 2]> + '_> {
        Ok(self.rows.get(order).ok_or(Error::InvalidInput)?.controls())
    }
}

#[derive(Debug)]
pub struct Span {
    index: usize,
    bounds: [f64; 2],
    join: Option<Join>,
    axes: Vec<Jets>,
}

impl Span {
    pub fn bounds(&self) -> [f64; 2] {
        self.bounds
    }

    pub fn knot_index(&self) -> usize {
        self.index
    }

    pub fn join_after(&self) -> Option<Join> {
        self.join
    }

    pub fn jets(&self, axis: usize) -> Result<&Jets> {
        self.axes.get(axis).ok_or(Error::InvalidInput)
    }

    pub fn restrict(&self, axis: usize, cell: [f64; 2]) -> Result<Jets> {
        check_arithmetic()?;
        let [q, d, e] = &self.jets(axis)?.rows;
        Ok(Jets {
            rows: [q.restrict(cell)?, d.restrict(cell)?, e.restrict(cell)?],
        })
    }

    pub fn point(&self, axis: usize, s: f64) -> Result<[[f64; 2]; 3]> {
        check_arithmetic()?;
        let [a, b] = self.bounds;
        if !(a <= s && s <= b) {
            return Err(Error::InvalidInput);
        }
        let mut values = [[0.; 2]; 3];
        for (value, row) in values.iter_mut().zip(&self.jets(axis)?.rows) {
            *value = if s == a {
                row.controls().next()
            } else if s == b {
                row.controls().last()
            } else {
                row.split(s)?.1.controls().next()
            }
            .ok_or(Error::Inconclusive)?;
        }
        Ok(values)
    }
}

#[derive(Debug)]
pub struct CubicPath {
    knots: Vec<f64>,
    shape: [usize; 2],
    controls: Vec<f64>,
    spans: Vec<Span>,
}

impl CubicPath {
    pub fn from_row_major_radians(
        knots: &[f64],
        shape: [usize; 2],
        controls: &[f64],
        domain: [f64; 2],
    ) -> Result<Self> {
        check_arithmetic()?;
        let [count, axes] = shape;
        if count < 4
            || axes == 0
            || count.checked_add(4) != Some(knots.len())
            || count.checked_mul(axes) != Some(controls.len())
            || !knots.iter().chain(controls).all(|x| x.is_finite())
            || knots.windows(2).any(|w| w[0] > w[1])
            || knots.windows(5).any(|w| w[0] == w[4])
            || knots[0] != knots[3]
            || knots[count] != knots[count + 3]
            || domain != [knots[3], knots[count]]
        {
            return Err(Error::InvalidInput);
        }
        let mut spans = Vec::new();
        for k in 3..count {
            if knots[k] == knots[k + 1] {
                continue;
            }
            let join = if k + 1 == count {
                None
            } else {
                Some(Join(
                    knots[k + 1..]
                        .iter()
                        .take_while(|&&t| t == knots[k + 1])
                        .count(),
                ))
            };
            let mut rows = Vec::with_capacity(axes);
            for axis in 0..axes {
                let active = std::array::from_fn(|i| controls[(k - 3 + i) * axes + axis]);
                rows.push(extract(&knots[k - 3..=k + 4], active)?);
            }
            spans.push(Span {
                index: k,
                bounds: [knots[k], knots[k + 1]],
                join,
                axes: rows,
            });
        }
        Ok(Self {
            knots: knots.to_vec(),
            shape,
            controls: controls.to_vec(),
            spans,
        })
    }

    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    pub fn controls(&self) -> &[f64] {
        &self.controls
    }

    pub fn axes(&self) -> usize {
        self.shape[1]
    }

    pub fn domain(&self) -> [f64; 2] {
        [self.knots[3], self.knots[self.shape[0]]]
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    pub fn selected(&self, s: f64) -> Result<(&Span, Side)> {
        check_arithmetic()?;
        let [a, b] = self.domain();
        if !(a <= s && s <= b) {
            return Err(Error::InvalidInput);
        }
        if s == b {
            return Ok((&self.spans[self.spans.len() - 1], Side::Left));
        }
        let i = self.spans.partition_point(|span| span.bounds[1] <= s);
        let span = &self.spans[i];
        Ok((
            span,
            if span.bounds[0] == s {
                Side::Right
            } else {
                Side::Interior
            },
        ))
    }

    pub fn span_for(&self, [a, b]: [f64; 2]) -> Result<&Span> {
        let (span, _) = self.selected(a)?;
        if !(a < b && b <= span.bounds[1]) {
            return Err(Error::InvalidInput);
        }
        Ok(span)
    }
}

fn extract(knots: &[f64], active: [f64; 4]) -> Result<Jets> {
    let q = active.map(|x| Interval(x, x));
    let d = differentiate::<3>(knots, &q)?;
    let e = differentiate::<2>(knots, &d)?;
    Ok(Jets {
        rows: [
            blossom(knots, &q)?,
            blossom(knots, &d)?,
            blossom(knots, &e)?,
        ],
    })
}

fn differentiate<const N: usize>(knots: &[f64], polygon: &[Interval]) -> Result<[Interval; N]> {
    let mut derivative = [Interval(0., 0.); N];
    let scale = Interval::point(N as f64)?;
    for (i, value) in derivative.iter_mut().enumerate() {
        let width = Interval::point(knots[i + 4])?.sub(Interval::point(knots[i + 4 - N])?)?;
        *value = polygon[i + 1]
            .sub(polygon[i])?
            .mul(scale)?
            .div_positive(width)?;
    }
    Ok(derivative)
}

fn blossom<const N: usize>(knots: &[f64], polygon: &[Interval; N]) -> Result<Bernstein> {
    let degree = N - 1;
    let order = 3 - degree;
    let mut bounds = [[0.; 2]; N];
    for (m, bound) in bounds.iter_mut().enumerate() {
        let mut work = *polygon;
        for level in 1..=degree {
            let t = knots[3 + usize::from(level > degree - m)];
            for i in (level..=degree).rev() {
                work[i] = blend(
                    work[i - 1],
                    work[i],
                    knots[i + order],
                    t,
                    knots[i + 4 - level],
                )?;
            }
        }
        *bound = [work[degree].0, work[degree].1];
    }
    Ok(Bernstein::from_controls(&bounds, [knots[3], knots[4]])?)
}

fn blend(left: Interval, right: Interval, a: f64, t: f64, b: f64) -> Result<Interval> {
    if t == a || left == right {
        return Ok(left);
    }
    if t == b {
        return Ok(right);
    }
    let [a, t, b] = [a, t, b].map(|x| Interval(x, x));
    let width = b.sub(a)?;
    let w = b.sub(t)?.div_positive(width)?;
    let z = t.sub(a)?.div_positive(width)?;
    Ok(left.mul(w)?.add(right.mul(z)?)?)
}

#[cfg(test)]
mod tests;
