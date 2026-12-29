use chronopath::{
    physical::Bounds,
    validation::{Basis, PiecewisePath, Segment, SegmentAxis, ZERO},
};

pub struct Cubic<'a> {
    pub knots: Vec<f64>,
    pub coeffs: Vec<f64>,
    pub v: &'a [f64],
    pub a: &'a [f64],
}

impl<'a> Cubic<'a> {
    pub fn new(
        knots: Vec<f64>,
        coeffs: Vec<f64>,
        v: &'a [f64],
        a: &'a [f64],
    ) -> Result<Self, String> {
        if knots.len() < 2
            || v.is_empty()
            || a.len() != v.len()
            || v.iter().chain(a).any(|x| !x.is_finite() || *x <= 0.)
            || knots.iter().chain(&coeffs).any(|x| !x.is_finite())
            || knots.windows(2).any(|w| w[0] >= w[1])
            || (knots.len() - 1)
                .checked_mul(v.len())
                .and_then(|n| n.checked_mul(4))
                != Some(coeffs.len())
        {
            return Err("invalid cubic pieces or joint limits".into());
        }
        Ok(Self {
            knots,
            coeffs,
            v,
            a,
        })
    }

    pub fn natural(points: &[f64], v: &'a [f64], a: &'a [f64]) -> Result<Self, String> {
        let d = v.len();
        if d == 0 || points.len() % d != 0 || points.len() / d < 2 {
            return Err("expected waypoint-major positions".into());
        }
        let n = points.len() / d;
        let scale = (n - 1) as f64;
        let knots = (0..n).map(|i| i as f64 / scale).collect();
        let mut coeffs = vec![0.; 4 * (n - 1) * d];
        let mut upper = vec![0.; n];
        let mut m = vec![0.; n];
        for j in 0..d {
            let q = |i: usize| points[i * d + j];
            for i in 1..n - 1 {
                let pivot = 4. - upper[i - 1];
                upper[i] = 1. / pivot;
                m[i] = (6. * scale * scale * (q(i + 1) - 2. * q(i) + q(i - 1)) - m[i - 1]) / pivot;
            }
            for i in (0..n - 1).rev() {
                m[i] -= upper[i] * m[i + 1];
                let k = 4 * (i * d + j);
                coeffs[k..k + 4].copy_from_slice(&[
                    q(i),
                    scale * (q(i + 1) - q(i)) - (2. * m[i] + m[i + 1]) / (6. * scale),
                    m[i] / 2.,
                    (m[i + 1] - m[i]) * scale / 6.,
                ]);
            }
        }
        Self::new(knots, coeffs, v, a)
    }

    pub fn segment(&self, s: f64) -> usize {
        (self.knots.partition_point(|x| *x <= s) - 1).min(self.knots.len() - 2)
    }

    pub fn jets(&self, k: usize, j: usize, s: f64) -> [f64; 3] {
        let i = 4 * (k * self.v.len() + j);
        let [a, b, c, d] = self.coeffs[i..i + 4].try_into().unwrap();
        let z = s - self.knots[k];
        [
            a + z * (b + z * (c + z * d)),
            b + z * (2. * c + z * 3. * d),
            2. * c + 6. * z * d,
        ]
    }

    pub fn path(&self) -> PiecewisePath {
        let bounds = |x: f64| {
            Some(Bounds {
                lower: -x,
                upper: x,
            })
        };
        let segments = self
            .coeffs
            .chunks_exact(4 * self.v.len())
            .map(|piece| Segment {
                axes: piece
                    .chunks_exact(4)
                    .enumerate()
                    .map(|(j, p)| SegmentAxis {
                        basis: Basis::Position([p[1], p[2], p[3], 0.]),
                        velocity: bounds(self.v[j]),
                        acceleration: bounds(self.a[j]),
                        remainder: [ZERO; 2],
                    })
                    .collect(),
                efforts: vec![],
                global_effort: false,
            })
            .collect();
        PiecewisePath {
            knots: self.knots.clone(),
            segments,
        }
    }
}
