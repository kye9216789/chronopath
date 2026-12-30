use super::*;
pub struct Batch {
    lanes: Vec<Prepared>,
    width: usize,
    outputs: usize,
}
fn parallel<T: Send>(n: usize, op: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let chunk = n.div_ceil(workers).max(1);
    let op = &op;
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|i| scope.spawn(move || (i..(i + chunk).min(n)).map(op).collect::<Vec<_>>()))
            .collect();
        jobs.into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect()
    })
}
impl Spec {
    pub fn prepare_batch(&self, params: &[&[f64]], backward: bool) -> Result<Batch, JerkError> {
        if params.iter().any(|x| self.validate(x).is_err()) {
            return Err(JerkError::InvalidInput("batch parameters"));
        }
        let lanes = parallel(params.len(), |i| self.prepare(params[i], backward))
            .into_iter()
            .collect::<Result<_, _>>()?;
        Ok(Batch {
            lanes,
            width: self.param_len(),
            outputs: self.output_len(),
        })
    }
}
impl Batch {
    pub fn lanes(&self) -> &[Prepared] {
        &self.lanes
    }
    pub fn jvp(&self, seeds: &[&[f64]]) -> Result<Vec<Vec<f64>>, JerkError> {
        self.products(seeds, false)
    }
    pub fn vjp(&self, seeds: &[&[f64]]) -> Result<Vec<Vec<f64>>, JerkError> {
        self.products(seeds, true)
    }
    fn products(&self, seeds: &[&[f64]], transpose: bool) -> Result<Vec<Vec<f64>>, JerkError> {
        let width = if transpose { self.outputs } else { self.width };
        if seeds.len() != self.lanes.len() || seeds.iter().any(|w| w.len() != width) {
            return Err(JerkError::InvalidInput("batch product shape"));
        }
        parallel(seeds.len(), |i| self.lanes[i].product(seeds[i], transpose))
            .into_iter()
            .collect()
    }
    pub fn batch_reduce(&self, weights: &[&[f64]]) -> Result<Vec<f64>, JerkError> {
        let mut sum = vec![0.; self.width];
        for g in self.vjp(weights)? {
            for (a, b) in sum.iter_mut().zip(g) {
                *a += b
            }
        }
        if !finite(&sum) {
            return Err(JerkError::Product("reduction overflow"));
        }
        Ok(sum)
    }
}
