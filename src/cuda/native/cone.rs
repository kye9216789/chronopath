use super::*;
use crate::{
    barrier::Options,
    cone::{ConeGrid, ConeReachability, ConeStatus, PreparedCone},
};
unsafe extern "C" {
    fn cpc_open_cone(
        src: *const c_char,
        fp32: i32,
        barrier: i32,
        stream: *mut c_void,
        ordinal: i32,
    ) -> *mut c_void;
}

pub struct ConeCuda {
    reach: Context,
    barrier: Arc<Context>,
    precision: ReachPrecision,
}
pub struct ConeFactors {
    ctx: Arc<Context>,
    state: Mutex<Handle>,
    precision: ReachPrecision,
}
#[derive(Clone, Copy)]
pub struct ConeLayout([u32; 4]);
impl ConeLayout {
    pub fn new(batch: usize, n: usize, faces: usize) -> Result<Self, Error> {
        if !(1..=65536).contains(&batch) || !(2..=65536).contains(&n) || faces > 1 << 22 {
            return Err(Error::Shape);
        }
        let stride = 7 + 4 * n + 13 * faces;
        let width = 2 + 7 * n;
        if batch > (1 << 25) / (stride + width) {
            return Err(Error::Allocation);
        }
        Ok(Self([batch as u32, n as u32, stride as u32, width as u32]))
    }
    pub fn dimensions(self) -> [u32; 4] {
        self.0
    }
}

fn qr(p: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut r = [[0_f64; 3]; 3];
    if p.len() <= 3 {
        r[..p.len()].copy_from_slice(p);
        return r;
    }
    for &mut_row in p {
        let mut row = mut_row;
        for (j, a) in r.iter_mut().enumerate() {
            let h = a[j].hypot(row[j]);
            if h == 0. {
                continue;
            }
            let (c, s) = (a[j] / h, row[j] / h);
            for k in j..3 {
                (a[k], row[k]) = (c * a[k] + s * row[k], c * row[k] - s * a[k])
            }
        }
    }
    r
}
fn upload(ctx: &Context, input: &[f64]) -> Result<Handle, Error> {
    Ok(Handle(
        NonNull::new(unsafe {
            cpc_state(
                ctx.device.as_ptr(),
                input.as_ptr().cast(),
                size_of_val(input),
            )
        })
        .ok_or(Error::Allocation)?,
    ))
}
fn run(
    ctx: &Context,
    state: &Handle,
    precision: ReachPrecision,
    mode: u32,
    dims: [u32; 4],
    mut io: Vec<f64>,
) -> Result<Vec<f64>, Error> {
    if matches!(precision, ReachPrecision::F32) {
        let mut v: Vec<_> = io.iter().map(|a| *a as f32).collect();
        ctx.dispatch(state, mode, dims, &mut v)?;
        Ok(v.into_iter().map(f64::from).collect())
    } else {
        ctx.dispatch(state, mode, dims, &mut io)?;
        Ok(io)
    }
}
impl ConeFactors {
    pub(crate) fn solve(&self, b: &[f64]) -> Result<Vec<f64>, Error> {
        let n = b.len();
        let mut io = vec![0.; 3 * n];
        io[..n].copy_from_slice(b);
        let state = self.state.lock().map_err(|_| Error::Dispatch)?;
        let mut v = run(
            &self.ctx,
            &state,
            self.precision,
            1,
            [1, n as u32, 2 * n as u32, 3 * n as u32],
            io,
        )?;
        v.truncate(n);
        Ok(v)
    }
}
fn faces(g: &ConeGrid) -> usize {
    g.linear.iter().map(|v| 2 * v.len()).sum::<usize>()
        + g.stages.iter().map(Vec::len).sum::<usize>()
}
fn pack(g: &ConeGrid, start: Interval, end: Interval, lane: &mut [f64]) -> Result<(), Error> {
    Interval::new(start.lo, start.hi).map_err(|_| Error::Shape)?;
    Interval::new(end.lo, end.hi).map_err(|_| Error::Shape)?;
    lane[..4].copy_from_slice(&[start.lo, start.hi, end.lo, end.hi]);
    let (nodes, rows) = lane[7..].split_at_mut(4 * g.nodes());
    let mut j = 0;
    for (i, node) in nodes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        node[0] = g.spans.get(i).copied().unwrap_or(1.);
        node[1] = j as f64;
        for (at, mut r) in g.faces(i) {
            r.normalize();
            let row = &mut rows[13 * j..13 * j + 13];
            let degree = if r.p.is_empty() { 1. } else { 2. };
            row[..4].copy_from_slice(&[
                r.a,
                r.b,
                r.rhs,
                if i < g.nodes() - 1 && matches!(at, Endpoint::Right) {
                    -degree
                } else {
                    degree
                },
            ]);
            row[4..].copy_from_slice(qr(&r.p).as_flattened());
            j += 1
        }
        node[2] = j as f64;
    }
    if rows.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical);
    }
    Ok(())
}
impl ConeCuda {
    pub fn new(precision: ReachPrecision) -> Result<Self, Error> {
        unsafe { Self::for_stream(precision, std::ptr::null_mut(), -1) }
    }
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn for_stream(
        precision: ReachPrecision,
        stream: *mut c_void,
        ordinal: i32,
    ) -> Result<Self, Error> {
        let src = match precision {
            ReachPrecision::F32 => {
                concat!("#define CONE_FLOAT\n", include_str!("../cone.cu"), "\0")
            }
            ReachPrecision::F64 => concat!(include_str!("../cone.cu"), "\0"),
        };
        let open = |barrier| {
            NonNull::new(unsafe {
                cpc_open_cone(
                    src.as_ptr().cast(),
                    matches!(precision, ReachPrecision::F32) as i32,
                    barrier,
                    stream,
                    ordinal,
                )
            })
            .map(|device| Context { device })
            .ok_or(Error::Unavailable)
        };
        Ok(Self {
            reach: open(0)?,
            barrier: Arc::new(open(1)?),
            precision,
        })
    }
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn launch(
        &self,
        stream: *mut c_void,
        mut input_f64: usize,
        mut output: usize,
        layout: ConeLayout,
        barrier: bool,
    ) -> Result<(), Error> {
        if input_f64 == 0 || output == 0 {
            return Err(Error::Shape);
        }
        let mut dims = layout.0;
        let ctx = if barrier { &*self.barrier } else { &self.reach };
        unsafe {
            ctx.launch(
                Kernel::Forward,
                dims[0],
                stream,
                &mut [
                    (&raw mut input_f64).cast(),
                    (&raw mut output).cast(),
                    dims.as_mut_ptr().cast(),
                ],
            )
        }
    }
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn launch_products(
        &self,
        stream: *mut c_void,
        mut factors_f64: usize,
        mut output: usize,
        layout: ConeLayout,
    ) -> Result<(), Error> {
        if factors_f64 == 0 || output == 0 {
            return Err(Error::Shape);
        }
        let [batch, n, _, _] = layout.0;
        let mut dims = [batch, n, 2 * n, 3 * n];
        unsafe {
            self.barrier.launch(
                Kernel::Products,
                batch,
                stream,
                &mut [
                    (&raw mut factors_f64).cast(),
                    (&raw mut output).cast(),
                    dims.as_mut_ptr().cast(),
                ],
            )
        }
    }
    pub fn pack_reachability(
        problems: &[(ConeGrid, Interval, Interval)],
    ) -> Result<(ConeLayout, Vec<f64>), Error> {
        let n = problems.first().ok_or(Error::Shape)?.0.nodes();
        let layout = ConeLayout::new(
            problems.len(),
            n,
            problems.iter().map(|(g, _, _)| faces(g)).max().unwrap(),
        )?;
        let stride = layout.0[2] as usize;
        let mut input = vec![0.; stride * problems.len()];
        for ((g, s, t), lane) in problems.iter().zip(input.chunks_exact_mut(stride)) {
            if g.nodes() != n {
                return Err(Error::Shape);
            }
            pack(g, *s, *t, lane)?
        }
        Ok((layout, input))
    }
    pub fn solve_reachability(
        &self,
        problems: &[(ConeGrid, Interval, Interval)],
    ) -> Result<Vec<ConeReachability>, Error> {
        let (layout, input) = Self::pack_reachability(problems)?;
        let n = layout.0[1] as usize;
        let width = layout.0[3] as usize;
        let output = run(
            &self.reach,
            &upload(&self.reach, &input)?,
            self.precision,
            0,
            layout.0,
            vec![0.; problems.len() * width],
        )?;
        problems
            .iter()
            .zip(output.chunks_exact(width))
            .map(|((g, s, t), v)| {
                let x = &v[2 + 6 * n..];
                if v[0] == 0.
                    && v[1].is_finite()
                    && x[0] >= s.lo
                    && x[0] <= s.hi
                    && x[n - 1] >= t.lo
                    && x[n - 1] <= t.hi
                    && x.windows(2)
                        .enumerate()
                        .all(|(i, w)| g.certify(i, w[0], w[1], false))
                    && g.certify(n - 1, x[n - 1], x[n - 1], false)
                {
                    let sets = |j: usize| {
                        v[2 + j * 2 * n..2 + (j + 1) * 2 * n]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|a| Some(Interval { lo: a[0], hi: a[1] }))
                            .collect()
                    };
                    Ok(ConeReachability {
                        feasible: sets(0),
                        controllable: sets(1),
                        reachable: sets(2),
                        x: x.to_vec(),
                        u: x.windows(2)
                            .zip(&g.spans)
                            .map(|(w, s)| (w[1] - w[0]) / s)
                            .collect(),
                        seconds: Some(v[1]),
                        status: ConeStatus::Ok,
                        escalated: false,
                    })
                } else {
                    let mut r = g.reachability(*s, *t).map_err(|_| Error::Numerical)?;
                    r.escalated = true;
                    Ok(r)
                }
            })
            .collect()
    }
    pub fn prepare(
        &self,
        g: &ConeGrid,
        start: f64,
        end: f64,
        op: Options,
    ) -> Result<PreparedCone, Error> {
        self.prepare_batch(&[(g, start, end)], op)?
            .pop()
            .ok_or(Error::Shape)?
    }
    #[allow(clippy::type_complexity)]
    pub fn pack_barrier(
        problems: &[(&ConeGrid, f64, f64)],
        op: Options,
    ) -> Result<(ConeLayout, Vec<f64>, Vec<Option<PhaseFailure>>), Error> {
        if !op.mu.is_normal()
            || op.mu <= 0.
            || !op.tolerance.is_finite()
            || op.tolerance <= 0.
            || !(1..=100000).contains(&op.max_iterations)
        {
            return Err(Error::Shape);
        }
        let n = problems.first().ok_or(Error::Shape)?.0.nodes();
        let layout = ConeLayout::new(
            problems.len(),
            n,
            problems.iter().map(|(g, _, _)| faces(g)).max().unwrap(),
        )?;
        let stride = layout.0[2] as usize;
        let mut input = vec![0.; stride * problems.len()];
        let mut failures = vec![];
        for (&(g, start, end), lane) in problems.iter().zip(input.chunks_exact_mut(stride)) {
            if g.nodes() != n {
                return Err(Error::Shape);
            }
            let fixed = |x| Interval { lo: x, hi: x };
            pack(g, fixed(start), fixed(end), lane)?;
            match g.phase_one(start, end) {
                Ok(seed) => {
                    lane[4..7].copy_from_slice(&[op.mu, op.tolerance, op.max_iterations as f64]);
                    for (i, x) in seed.into_iter().enumerate() {
                        lane[10 + 4 * i] = x
                    }
                    failures.push(None);
                }
                Err(e) => failures.push(Some(e)),
            }
        }
        Ok((layout, input, failures))
    }
    pub fn prepare_batch(
        &self,
        problems: &[(&ConeGrid, f64, f64)],
        op: Options,
    ) -> Result<Vec<Result<PreparedCone, Error>>, Error> {
        let (layout, input, failures) = Self::pack_barrier(problems, op)?;
        let width = layout.0[3] as usize;
        let n = layout.0[1] as usize;
        let output = run(
            &self.barrier,
            &upload(&self.barrier, &input)?,
            self.precision,
            0,
            layout.0,
            vec![0.; problems.len() * width],
        )?;
        Ok(problems
            .iter()
            .zip(failures)
            .zip(output.chunks_exact(width))
            .map(|((&(g, start, end), failure), v)| {
                if failure.is_some() {
                    return Err(Error::Numerical);
                }
                if v[0] != 0. {
                    return Err(Error::Stalled);
                }
                let mut x = v[2..2 + n].to_vec();
                x[0] = start;
                x[n - 1] = end;
                let mut p = g
                    .finish_cone(x, op.mu, op.tolerance)
                    .map_err(|_| Error::Audit)?;
                let factors = &v[2 + n..2 + 3 * n];
                let epsilon = match self.precision {
                    ReachPrecision::F32 => f64::from(f32::EPSILON),
                    ReachPrecision::F64 => f64::EPSILON,
                };
                if p.accepts_factors(factors, epsilon) {
                    p.device = Some(ConeFactors {
                        ctx: self.barrier.clone(),
                        state: Mutex::new(upload(&self.barrier, factors)?),
                        precision: self.precision,
                    });
                } else {
                    p = p.refine(g, op.mu);
                }
                Ok(p)
            })
            .collect())
    }
}
