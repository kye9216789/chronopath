mod band;
mod batch;
mod bernstein;
mod implicit;
mod input;
mod solve;
mod verify;
pub use super::{Diagnostics, JerkError, Status};
pub use batch::*;
pub use implicit::{Side, Trajectory};
pub use input::*;
pub use verify::verify;

pub struct Prepared {
    spec: Spec,
    params: Vec<f64>,
    z: Vec<f64>,
    products: Option<implicit::Products>,
    status: Status,
    diagnostics: Diagnostics,
    output: Vec<f64>,
    trajectory: Option<Trajectory>,
}
impl Prepared {
    pub fn status(&self) -> Status {
        self.status
    }
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    pub fn output(&self) -> &[f64] {
        &self.output
    }
    pub fn x(&self) -> Option<&[f64]> {
        self.trajectory
            .as_ref()
            .map(|_| &self.output[1..1 + self.spec.samples()])
    }
    pub fn u(&self) -> Option<&[f64]> {
        let m = self.spec.samples();
        self.trajectory
            .as_ref()
            .map(|_| &self.output[1 + m..1 + 2 * m])
    }
    pub fn j(&self) -> Option<&[f64]> {
        self.trajectory
            .as_ref()
            .map(|_| &self.output[1 + 2 * self.spec.samples()..self.output.len() - self.spec.d])
    }
    pub fn sample(&self) -> Option<&[f64]> {
        self.trajectory
            .as_ref()
            .map(|_| &self.output[self.output.len() - self.spec.d..])
    }
    pub fn duration(&self) -> f64 {
        self.output[0]
    }
    pub fn trajectory(&self) -> Option<&Trajectory> {
        self.trajectory.as_ref()
    }
    pub fn parameters(&self) -> &[f64] {
        &self.params
    }
    pub fn variables(&self) -> &[f64] {
        &self.z
    }
    pub fn spec(&self) -> &Spec {
        &self.spec
    }
    pub fn jvp(&self, v: &[f64]) -> Result<Vec<f64>, JerkError> {
        self.product(v, false)
    }
    pub fn vjp(&self, w: &[f64]) -> Result<Vec<f64>, JerkError> {
        self.product(w, true)
    }
    fn product(&self, v: &[f64], transpose: bool) -> Result<Vec<f64>, JerkError> {
        let (n, m) = if transpose {
            (self.spec.output_len(), self.spec.param_len())
        } else {
            (self.spec.param_len(), self.spec.output_len())
        };
        if v.len() != n {
            return Err(JerkError::InvalidInput("product width"));
        }
        if self.status != Status::Ok {
            return Ok(vec![0.; m]);
        }
        let p = self
            .products
            .as_ref()
            .ok_or(JerkError::Product("derivatives unavailable"))?;
        if !finite(v) {
            return Err(JerkError::Product("nonfinite seed"));
        }
        p.apply(v, transpose, m)
            .filter(|y| finite(y))
            .ok_or(JerkError::Product("unreliable product"))
    }
}
fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}
fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0f64, |a, b| a.max(b.abs()))
}

#[test]
fn graded_stop() {
    let s = Spec::new(
        &(0..=12)
            .map(|i| (i as f64 / 12.).powf(1.6))
            .collect::<Vec<_>>(),
        &[0., 1.],
        1,
        1,
        0.01,
    )
    .unwrap()
    .with_stops(&[6])
    .unwrap();
    let x = [2., 3., 20., 0., 0., 0., 0., 0., 1., 0., 0.];
    let p = solve::run(&s, &x, true, true);
    assert_eq!(p.status(), Status::Ok);
    let tr = p.trajectory().unwrap();
    assert_eq!((tr.velocity[6], tr.acceleration[6]), (0., 0.));
    assert!(verify(&s, &x, p.duration(), tr));
    assert_eq!(p.jvp(&[0.; 11]).unwrap(), vec![0.; s.output_len()])
}

#[test]
fn time_knot_sides() {
    let s = Spec::new(&[0., 0.5, 1.], &[0., 1.], 1, 1, 0.01)
        .unwrap()
        .with_fraction(0.5)
        .unwrap();
    let x = [2., 3., 20., 0., 0., 0., 0., 0., 1., 0., 0.];
    let (tr, y, _) = implicit::outputs(&s, &x, &[1., 0.75, 0.1, 1.]);
    assert_eq!(
        tr.sides,
        [
            Side::Right,
            Side::Left,
            Side::Right,
            Side::Left,
            Side::Right
        ]
    );
    assert_ne!(y[10], y[11]);
    assert_eq!(y[13], 0.5)
}
