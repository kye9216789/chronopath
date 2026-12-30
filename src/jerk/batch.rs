use super::*;
use crate::pentadiag::Bands;
use std::thread;
#[derive(Debug)]
pub struct Batch {
    spec: Arc<Spec>,
    lanes: Vec<Prepared>,
}
fn parallel<T: Send>(count: usize, n: usize, op: impl Fn(usize, &mut Bands) -> T + Sync) -> Vec<T> {
    let workers = if count >= 8 && count.saturating_mul(n) >= 256 {
        thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
    } else {
        1
    };
    let chunk = count.div_ceil(workers).max(1);
    let run = |start: usize| {
        let mut scratch = Bands::default();
        (start..count.min(start + chunk))
            .map(|i| op(i, &mut scratch))
            .collect::<Vec<_>>()
    };
    if workers == 1 {
        return run(0);
    }
    thread::scope(|scope| {
        let jobs = (0..count)
            .step_by(chunk)
            .map(|i| scope.spawn(move || run(i)))
            .collect::<Vec<_>>();
        jobs.into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect()
    })
}
impl Spec {
    pub fn prepare_batch(&self, inputs: &[Inputs]) -> Result<Batch, JerkError> {
        self.validate_batch(inputs)?;
        let spec = Arc::new(self.clone());
        let lanes = parallel(inputs.len(), self.n(), |i, scratch| {
            solve::run(spec.clone(), inputs[i], scratch)
        });
        Ok(Batch { spec, lanes })
    }
    pub fn prepare_auto_batch(&self, inputs: &[Inputs]) -> Result<Vec<AutoSolution>, JerkError> {
        self.validate_batch(inputs)?;
        Ok(parallel(inputs.len(), self.n(), |i, scratch| {
            solve::run_auto(self, inputs[i], scratch)
        }))
    }
    fn validate_batch(&self, inputs: &[Inputs]) -> Result<(), JerkError> {
        if inputs
            .iter()
            .any(|input| input.params.len() != self.param_len())
            || inputs
                .len()
                .checked_mul(
                    self.param_len()
                        .max(self.output_len())
                        .max(std::mem::size_of::<Prepared>()),
                )
                .is_none_or(|v| v > isize::MAX as usize / 8)
        {
            return Err(JerkError::InvalidInput("batch shape"));
        }
        Ok(())
    }
}
impl Batch {
    pub fn packing(&self) -> Packing {
        self.spec.packing()
    }
    pub fn lanes(&self) -> &[Prepared] {
        &self.lanes
    }
    pub fn vjp(&self, weights: &[f64]) -> Result<Vec<f64>, JerkError> {
        self.products(weights, true)
    }
    pub fn jvp(&self, directions: &[f64]) -> Result<Vec<f64>, JerkError> {
        self.products(directions, false)
    }
    fn products(&self, seeds: &[f64], transpose: bool) -> Result<Vec<f64>, JerkError> {
        let (p, y) = (self.spec.param_len(), self.spec.output_len());
        let (input, output) = if transpose { (y, p) } else { (p, y) };
        if seeds.len() != self.lanes.len() * input {
            return Err(JerkError::InvalidInput("batch product shape"));
        }
        let chunks = parallel(self.lanes.len(), self.spec.n(), |i, _| {
            let mut out = vec![0.; output];
            let lane = &self.lanes[i];
            if lane.result.feasible() {
                let seed = &seeds[i * input..(i + 1) * input];
                if transpose {
                    lane.vjp(seed, &mut out)?;
                } else {
                    lane.jvp(seed, &mut out)?;
                }
            }
            Ok::<_, JerkError>(out)
        });
        let mut result = Vec::with_capacity(output * self.lanes.len());
        for chunk in chunks {
            result.extend(chunk?)
        }
        Ok(result)
    }
    pub fn batch_reduce(&self, weights: &[f64]) -> Result<Vec<f64>, JerkError> {
        let mut sum = vec![rows::Sum::default(); self.spec.param_len()];
        let products = self.vjp(weights)?;
        for (lane, values) in self.lanes.iter().zip(products.chunks_exact(sum.len())) {
            if lane.result.feasible() {
                for (v, &a) in sum.iter_mut().zip(values) {
                    v.add(a);
                }
            }
        }
        if !sum.iter().all(|v| v.value.is_finite()) {
            return Err(JerkError::Product("reduction overflow"));
        }
        Ok(sum.into_iter().map(|v| v.value).collect())
    }
}
