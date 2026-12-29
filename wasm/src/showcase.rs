use super::{accelerations, barrier, cubic::Cubic, endpoints, error};
use chronopath::{
    barrier::Options,
    grid::{Endpoint, Grid},
    physical::{Bounds, Joint, rows},
    reachability::{Interval, Status},
    refine::{Limits, Settings, Termination},
    validation::{Method, Observation, Quantity, Verdict},
};
use serde_json::{Value, json};
use wasm_bindgen::prelude::*;

struct Profile {
    s: Vec<f64>,
    x: Vec<f64>,
    u: Vec<f64>,
    upper: Vec<f64>,
    seconds: f64,
}

fn grid(n: usize) -> Result<Vec<f64>, String> {
    if !(2..=4096).contains(&n) {
        return Err("expected 2..4096 grid nodes".into());
    }
    Ok((0..n).map(|i| i as f64 / (n - 1) as f64).collect())
}

fn solve(path: &Cubic, s: Vec<f64>, mu: f64, start: f64, end: f64) -> Result<Profile, String> {
    if [mu, start, end].iter().any(|x| !x.is_finite() || *x < 0.) {
        return Err("invalid speeds or mu".into());
    }
    let n = s.len();
    let left = start * start;
    let right = end * end;
    let mut g = Grid::new(&s, &endpoints(n, left, right)).map_err(error)?;
    let mut joints = Vec::with_capacity(path.v.len());
    let bounds = |x: f64| Bounds {
        lower: -x,
        upper: x,
    };
    for (i, &z) in s.iter().enumerate() {
        joints.clear();
        let k = path.segment(z);
        for j in 0..path.v.len() {
            let [_, tangent, curvature] = path.jets(k, j, z);
            joints.push(Joint {
                tangent,
                curvature,
                velocity: bounds(path.v[j]),
                acceleration: bounds(path.a[j]),
            });
        }
        for row in rows(&joints, &[]).map_err(error)? {
            if i > 0 && (row.a != 0. || i + 1 == n) {
                g.add(i - 1, Endpoint::Right, row).map_err(error)?;
            }
            if i + 1 < n {
                g.add(i, Endpoint::Left, row).map_err(error)?;
            }
        }
    }
    let reach = g
        .reachability(
            Interval::new(left, left).map_err(error)?,
            Interval::new(right, right).map_err(error)?,
        )
        .map_err(error)?;
    let (x, seconds) = if mu > 0. {
        barrier(&g, mu)?
    } else {
        if reach.status != Status::Ok {
            return Err(error(reach.status));
        }
        (reach.x, reach.seconds.ok_or("missing duration")?)
    };
    let upper = reach
        .controllable
        .iter()
        .zip(&reach.reachable)
        .map(|(k, l)| match (k, l) {
            (Some(k), Some(l)) => k.hi.min(l.hi).sqrt(),
            _ => f64::NAN,
        })
        .collect();
    let u = accelerations(&s, &x);
    Ok(Profile {
        s,
        x,
        u,
        upper,
        seconds,
    })
}

#[wasm_bindgen]
pub fn waypoint_batch(
    points: &[f64],
    batch: usize,
    n: usize,
    v: &[f64],
    a: &[f64],
    mu: f64,
) -> Result<Vec<f64>, String> {
    if batch == 0 || points.is_empty() || points.len() % batch != 0 {
        return Err("invalid batch".into());
    }
    let nodes = grid(n)?;
    Ok(points
        .chunks_exact(points.len() / batch)
        .map(|lane| {
            Cubic::natural(lane, v, a)
                .and_then(|p| solve(&p, nodes.clone(), mu, 0., 0.))
                .map_or(f64::NAN, |p| p.seconds)
        })
        .collect())
}

impl Profile {
    fn sample(&self, path: &Cubic, i: usize, s: f64, j: usize) -> [f64; 3] {
        let [q, v, a] = path.jets(path.segment(s), j, s);
        let f = (s - self.s[i]) / (self.s[i + 1] - self.s[i]);
        let x = (1. - f) * self.x[i] + f * self.x[i + 1];
        [q, v * x.sqrt(), a * x + v * self.u[i]]
    }

    fn arrays(&self, path: &Cubic) -> Value {
        let mut t = vec![0.];
        let speed: Vec<_> = self.x.iter().map(|x| x.sqrt()).collect();
        let (mut q, mut qd, mut qdd) = (vec![], vec![], vec![]);
        for (i, &s) in self.s.iter().enumerate() {
            if i > 0 {
                t.push(t[i - 1] + 2. * (s - self.s[i - 1]) / (speed[i] + speed[i - 1]));
            }
            for j in 0..path.v.len() {
                let [p, v, a] = self.sample(path, i.min(self.u.len() - 1), s, j);
                q.push(p);
                qd.push(v);
                qdd.push(a);
            }
        }
        json!({"feasible":true,"totalTimeSec":self.seconds,"sGrid":self.s,"tGrid":t,"sDot":speed,"sDotUpper":self.upper,"sDDot":self.u,"q":q,"qd":qd,"qdd":qdd})
    }
}

#[wasm_bindgen]
pub fn waypoint_single(
    points: &[f64],
    n: usize,
    v: &[f64],
    a: &[f64],
    mu: f64,
    start: f64,
    end: f64,
) -> Result<String, String> {
    let path = Cubic::natural(points, v, a)?;
    let result = match solve(&path, grid(n)?, mu, start, end) {
        Ok(p) => p.arrays(&path),
        Err(reason) => json!({"feasible":false,"reason":reason}),
    };
    Ok(result.to_string())
}

fn verdict(observations: &[Observation]) -> &'static str {
    if observations
        .iter()
        .any(|o| matches!(o.check.verdict, Verdict::Violated(_)))
    {
        "Violated"
    } else if observations
        .iter()
        .all(|o| o.check.verdict == Verdict::Proven)
    {
        "Proven"
    } else {
        "Sampled"
    }
}

fn violation(path: &Cubic, p: &Profile, o: &Observation) -> Option<Value> {
    let Verdict::Violated(f) = o.check.verdict else {
        return None;
    };
    let i = o.check.stage;
    let (j, component, limit, quantity) = match o.check.quantity {
        Quantity::Velocity(j) => (j, 1, path.v[j], "velocity"),
        Quantity::Acceleration(j) => (j, 2, path.a[j], "acceleration"),
        Quantity::Torque(_) => return None,
    };
    let (l, r) = (p.s[i], p.s[i + 1]);
    let witness = (r - l).mul_add(f, l);
    let value = |s| p.sample(path, i, s, j)[component].abs();
    let mut peak = witness;
    let mut consider = |s: f64| {
        if value(s) > value(peak) {
            peak = s;
        }
    };
    for k in path.segment(l)..=path.segment(r) {
        let lo = l.max(path.knots[k]);
        let hi = r.min(path.knots[k + 1]);
        consider(lo);
        consider(hi);
        let [_, v, a] = path.jets(k, j, lo);
        let jerk = 6. * path.coeffs[4 * (k * path.v.len() + j) + 3];
        let u = p.u[i];
        let x = p.x[i] + 2. * u * (lo - l);
        let (b, c) = (jerk * x + 3. * a * u, 2.5 * jerk * u);
        let mut root = |z: f64| {
            if z > 0. && z < hi - lo {
                consider(lo + z);
            }
        };
        if component == 2 {
            root(-b / (2. * c));
        } else {
            let d = a * x + v * u;
            let disc = b * b - 4. * c * d;
            if disc >= 0. {
                let t = -0.5 * (b + disc.sqrt().copysign(b));
                root(t / c);
                root(d / t);
            }
        }
    }
    Some(
        json!({"intervalIndex":i,"sStart":l,"sEnd":r,"jointIndex":j,"quantity":quantity,
        "peakRatio":value(peak)/limit,"peakValue":value(peak),"limitValue":limit,"sPeak":peak,
        "sStar":witness,"exactWitness":o.witness.as_ref().map(ToString::to_string),"excess":value(witness)-limit}),
    )
}

fn certificate(path: &Cubic, p: &Profile, observations: &[Observation]) -> Value {
    let mut violations = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for o in observations {
        let key = match o.check.quantity {
            Quantity::Velocity(j) => (o.check.stage, j, false),
            Quantity::Acceleration(j) => (o.check.stage, j, true),
            Quantity::Torque(_) => continue,
        };
        if matches!(o.check.verdict, Verdict::Violated(_)) && seen.insert(key) {
            violations.extend(violation(path, p, o));
        }
    }
    let mut dense = Vec::new();
    let mut acc = Vec::new();
    let mut safe = true;
    for (i, w) in p.s.windows(2).enumerate() {
        for m in 0..=16 {
            let s = if m == 16 {
                w[1]
            } else {
                w[0] + (w[1] - w[0]) * m as f64 / 16.
            };
            dense.push(s);
            for j in 0..path.v.len() {
                let [_, v, a] = p.sample(path, i, s, j);
                if m == 0 || m == 16 {
                    safe &= v.abs() <= path.v[j] && a.abs() <= path.a[j];
                }
                acc.push(a);
            }
        }
    }
    json!({"gridSafe":safe,"encloseCertified":verdict(observations)=="Proven","sGrid":p.s,
        "qddGrid":p.arrays(path)["qdd"],"denseS":dense,"denseQdd":acc,"violations":violations})
}

#[wasm_bindgen]
pub fn waypoint_certificate(
    points: &[f64],
    n: usize,
    v: &[f64],
    a: &[f64],
    mu: f64,
    rounds: usize,
) -> Result<String, String> {
    let cubic = Cubic::natural(points, v, a)?;
    let path = cubic.path();
    let mut profile = solve(&cubic, grid(n)?, mu, 0., 0.)?;
    let before = profile.seconds;
    let original = profile.s.clone();
    let mut refined = vec![false; n - 1];
    for round in 0..=rounds {
        let checks = path
            .observe(&profile.s, &profile.x, None, Method::Enclose(6))
            .map_err(error)?;
        if round == rounds || verdict(&checks) == "Proven" {
            let mut result = certificate(&cubic, &profile, &checks);
            if rounds > 0 {
                let indices: Vec<_> = (0..n - 1).filter(|&i| refined[i]).collect();
                result["refinedIntervals"] = json!(indices);
                result["addedGridPoints"] = json!(profile.s.len() - n);
                result["totalTimeSecBefore"] = json!(before);
                result["totalTimeSecAfter"] = json!(profile.seconds);
            }
            return Ok(result.to_string());
        }
        let mut split = vec![false; profile.u.len()];
        for o in checks {
            if o.check.verdict != Verdict::Proven {
                split[o.check.stage] = true;
            }
        }
        let mut nodes = vec![0.];
        for (w, insert) in profile.s.windows(2).zip(split) {
            if insert {
                let mid = w[0].midpoint(w[1]);
                refined[original.partition_point(|&z| z <= mid) - 1] = true;
                nodes.push(mid);
            }
            nodes.push(w[1]);
        }
        if nodes.len() > 4096 {
            return Err("refinement exceeded 4096 nodes".into());
        }
        profile = solve(&cubic, nodes, mu, 0., 0.)?;
    }
    Err("invalid round count".into())
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn verify_and_refine_cubic(
    knots: &[f64],
    coeffs: &[f64],
    dof: usize,
    grid: &[f64],
    v_lim: &[f64],
    a_lim: &[f64],
    v_start: f64,
    v_end: f64,
    max_rounds: usize,
) -> Result<String, String> {
    if dof != v_lim.len() || grid.len() < 2 || v_start < 0. || v_end < 0. {
        return Err("invalid dimensions or speeds".into());
    }
    let cubic = Cubic::new(knots.to_vec(), coeffs.to_vec(), v_lim, a_lim)?;
    let path = cubic.path();
    let fixed = endpoints(grid.len(), v_start * v_start, v_end * v_end);
    let run = |rounds| {
        let report = path
            .refine(
                grid,
                &fixed,
                Options::default(),
                Limits {
                    max_nodes: 4096,
                    max_refinements: rounds,
                    depth: 6,
                },
                Settings::default(),
            )
            .map_err(error)?;
        if matches!(
            report.termination,
            Termination::Model(_) | Termination::Solver(_) | Termination::Nonconverged(_)
        ) {
            return Err(error(report.termination));
        }
        let snapshot = report.last.ok_or("missing solution")?;
        let x = snapshot.solution.x;
        let s = snapshot.nodes;
        let checks = path
            .observe(&s, &x, None, Method::Enclose(6))
            .map_err(error)?;
        Ok((
            Profile {
                u: accelerations(&s, &x),
                x,
                s,
                upper: vec![],
                seconds: snapshot.solution.seconds,
            },
            checks,
            report.termination,
        ))
    };
    let (initial, checks, _) = run(0)?;
    let (last, final_checks, termination) = run(max_rounds)?;
    Ok(json!({"initial":verdict(&checks),"initialGrid":initial.s,"initialX":initial.x,"witness":checks.iter().find_map(|o|violation(&cubic,&initial,o)),
        "final":verdict(&final_checks),"refinedGrid":last.s,"refinedX":last.x,"termination":error(termination)}).to_string())
}
