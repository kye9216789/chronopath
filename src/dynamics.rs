//! Vertical planar 2R arm. Angles from horizontal, second angle relative.
//! SI units, positive counterclockwise, no friction or applied loads.
use crate::{Error, finite};

#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub length: f64,
    pub center: f64,
    pub mass: f64,
    /// Moment about COM normal to the plane (kg m²).
    pub inertia: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub links: [Link; 2],
    /// Magnitude of downward gravity in m/s².
    pub gravity: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub a: f64,
    pub b: f64,
    pub bias: f64,
}
impl Projection {
    pub fn torque(&self, u: f64, x: f64) -> Result<f64, Error> {
        if !u.is_finite() || !x.is_finite() || x < 0. {
            return Err(Error::InvalidInput);
        }
        finite(self.a.mul_add(u, self.b.mul_add(x, self.bias)))
    }
}
impl Arm {
    fn check(&self, q: [f64; 2], v: [f64; 2], a: [f64; 2]) -> Result<(), Error> {
        if !self.gravity.is_finite()
            || self.gravity < 0.
            || q.into_iter().chain(v).chain(a).any(|x| !x.is_finite())
            || self.links.iter().any(|l| {
                [l.length, l.mass, l.inertia]
                    .iter()
                    .any(|x| !x.is_finite() || *x <= 0.)
                    || !(0. ..=l.length).contains(&l.center)
            })
        {
            return Err(Error::InvalidInput);
        }
        Ok(())
    }
    /// Joint-space mass matrix and velocity-product terms projected on s.
    pub fn project(&self, q: [f64; 2], t: [f64; 2], k: [f64; 2]) -> Result<[Projection; 2], Error> {
        self.check(q, t, k)?;
        let [l, r] = self.links;
        let d = r.inertia + r.mass * r.center * r.center;
        let coupling = r.mass * l.length * r.center;
        let (sin, cos) = q[1].sin_cos();
        let m11 = l.inertia
            + l.mass * l.center * l.center
            + r.mass * l.length * l.length
            + d
            + 2. * coupling * cos;
        let m12 = d + coupling * cos;
        let m = [[m11, m12], [m12, d]];
        let c = [
            -coupling * sin * t[1] * (2. * t[0] + t[1]),
            coupling * sin * t[0] * t[0],
        ];
        let g2 = r.mass * r.center * self.gravity * (q[0] + q[1]).cos();
        let g = [
            g2 + (l.mass * l.center + r.mass * l.length) * self.gravity * q[0].cos(),
            g2,
        ];
        let row = |i: usize| -> Result<Projection, Error> {
            let dot = |v: [f64; 2]| m[i][0] * v[0] + m[i][1] * v[1];
            Ok(Projection {
                a: finite(dot(t))?,
                b: finite(dot(k) + c[i])?,
                bias: finite(g[i])?,
            })
        };
        Ok([row(0)?, row(1)?])
    }
    /// Original rigid-body balance from COM accelerations and force moments.
    pub fn replay(&self, q: [f64; 2], v: [f64; 2], a: [f64; 2]) -> Result<[f64; 2], Error> {
        self.check(q, v, a)?;
        let [l, r] = self.links;
        let direction = |angle: f64| [angle.cos(), angle.sin()];
        let e = direction(q[0]);
        let f = direction(q[0] + q[1]);
        let acc = |axis: [f64; 2], speed: f64, alpha: f64| {
            [
                -axis[1] * alpha - axis[0] * speed * speed,
                axis[0] * alpha - axis[1] * speed * speed,
            ]
        };
        let first = acc(e, v[0], a[0]);
        let second = acc(f, v[0] + v[1], a[0] + a[1]);
        let force = |link: Link, origin: [f64; 2], local: [f64; 2]| {
            [
                link.mass * (origin[0] + link.center * local[0]),
                link.mass * (origin[1] + link.center * local[1] + self.gravity),
            ]
        };
        let f1 = force(l, [0.; 2], first);
        let f2 = force(r, first.map(|x| l.length * x), second);
        let moment = |axis: [f64; 2], force: [f64; 2]| axis[0] * force[1] - axis[1] * force[0];
        let elbow = finite(r.inertia * (a[0] + a[1]) + r.center * moment(f, f2))?;
        let shoulder =
            finite(elbow + l.inertia * a[0] + l.center * moment(e, f1) + l.length * moment(e, f2))?;
        Ok([shoulder, elbow])
    }
}
