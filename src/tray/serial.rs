use super::{
    Affine, Bernstein, Cell, Enclosure, Failure, Result, Tray, Unsupported,
    dynamics::{Link, Motion, Vector, torque_nm},
    kinematics::{Frame, JointJet, Kinematics, SerialChain},
};
use crate::{
    certificate::{self, Problem, Report, Verdict},
    joint_candidate::{self, CheckedCandidate, Joint},
    reachability::Interval,
};

mod cubic;
pub use cubic::{CubicAxis, CubicChecked, CubicModel, CubicPlan};

type Rotation = [[i8; 3]; 3];

#[derive(Debug)]
#[doc = "One base-to-tip entry. The fixed rotation precedes local +z yaw. Link.parent_offset is the sole translation in both recursions."]
pub struct Axis<'a> {
    pub joint: Joint,
    pub rotation: Rotation,
    pub link: Link<'a>,
    pub torque_nm: [f64; 2],
}

#[derive(Debug)]
#[doc = r#"The carried mass must already be included exactly once in the final
body of the last link. Supply disjoint bodies, all in link
coordinates, and physically consistent boxes. The caller must establish
provenance, completeness and joint order. Fixed rotations are signed proper
permutations. Cup +z is compressive. SI, radians, constant nonnegative mu.
Each Joint declares exact binary64 power coefficients in the original s
(ascending powers of s-origin), degree <=16. No spline conversion is implied."#]
pub struct Model<'a> {
    joints: Vec<Joint>,
    mechanics: Mechanics<'a>,
}

#[derive(Debug)]
struct Mechanics<'a> {
    frames: Vec<Frame>,
    links: Vec<Link<'a>>,
    torque_nm: Vec<[f64; 2]>,
    cup: Frame,
    contact_mass_kg: [f64; 2],
    gravity: Vector,
    mu: [f64; 2],
    normal_newtons: [f64; 2],
}

#[derive(Debug, PartialEq)]
pub enum PlanFailure {
    Proposal(joint_candidate::Failure),
    InvalidLimits,
    LoadBudget { cell: Cell },
    PhysicalRows { cell: Cell, reason: Failure },
}

impl From<joint_candidate::Failure> for PlanFailure {
    fn from(value: joint_candidate::Failure) -> Self {
        Self::Proposal(value)
    }
}

#[derive(Debug)]
enum Source<'a> {
    Generated(CheckedCandidate<'a>),
    Supplied(Problem<'a>, Report),
}

#[derive(Debug)]
#[doc = r#"Inspect verified() before using a result. Only the exact-real forward
linear interpolation of nodal x=sdot² is covered, u=(Y-X)/(2h), duration
2h/(sqrt(X)+sqrt(Y)), both incident acceleration limits at breaks.
A strictly separated witness rejects this clock only. Proposal failure,
unsupported evidence and unresolved bounds give no feasibility conclusion.
No solver control, packed playback, tracking or jerk claim. Requires strict
IEEE binary64, ties to even, gradual underflow, correctly rounded sqrt and FMA."#]
pub struct Checked<'a> {
    model: &'a Model<'a>,
    source: Source<'a>,
    physical: Result<()>,
}

impl Checked<'_> {
    pub fn model(&self) -> &Model<'_> {
        self.model
    }

    pub fn problem(&self) -> Problem<'_> {
        match &self.source {
            Source::Generated(candidate) => candidate.problem(),
            Source::Supplied(p, _) => Problem { ..*p },
        }
    }

    pub fn joint_report(&self) -> &Report {
        match &self.source {
            Source::Generated(candidate) => candidate.report(),
            Source::Supplied(_, report) => report,
        }
    }

    #[doc = "Includes outward solver and nodal LP row residuals, endpoint and time diagnostics for generated proposals only."]
    pub fn proposal(&self) -> Option<&CheckedCandidate<'_>> {
        match &self.source {
            Source::Generated(candidate) => Some(candidate),
            Source::Supplied(..) => None,
        }
    }

    #[doc = "Pointwise physical checks only, conditional on compatible joins. Use verified() for the combined verdict."]
    pub fn physical(&self) -> Result<()> {
        self.physical
    }

    pub fn verified(&self) -> bool {
        self.joint_report().nodal_verdict == Verdict::VerifiedNodal && self.physical.is_ok()
    }
}

fn jet(joint: &Joint, span: [f64; 2]) -> Result<JointJet> {
    let i = joint.pieces.partition_point(|p| p.span[1] <= span[0]);
    let p = joint.pieces.get(i).ok_or(Unsupported)?;
    if p.span[0] > span[0] || span[1] > p.span[1] {
        return Err(Unsupported);
    }
    let hull =
        |order| Bernstein::from_power(&p.coefficients, p.origin, span, order).map(|b| b.hull());
    Ok(JointJet {
        q: hull(0)?,
        q_s: hull(1)?,
        q_ss: hull(2)?,
    })
}

#[doc = r#"Individual coefficient enclosures for externally validated original-s
jets. Supply one complete closed cell and incident side, or a single point,
in base-to-tip order. Preserve that provenance with the returned values.
Link bodies already include the carried load once. The chain contact mass
and frame can differ from the final composite. This function does not
validate a path, side, limits, time law or model provenance."#]
pub fn enclose_loads(
    chain: &SerialChain<'_>,
    links: &[Link<'_>],
    jets: &[JointJet],
) -> Result<(Kinematics, Vec<Affine>)> {
    if !certificate::supported_arithmetic() {
        return Err(Failure::Inconclusive);
    }
    if links.len() != chain.joints.len()
        || links
            .iter()
            .zip(chain.joints)
            .any(|(link, frame)| link.parent_offset != frame.offset_m)
    {
        return Err(Unsupported);
    }
    let k = chain.enclose(jets)?;
    if k.child_to_parent.len() != jets.len() {
        return Err(Unsupported);
    }
    let motion: Vec<_> = jets
        .iter()
        .zip(k.child_to_parent.iter().copied())
        .map(|(jet, child_to_parent)| Motion {
            child_to_parent,
            q_s: jet.q_s,
            q_ss: jet.q_ss,
        })
        .collect();
    let torque = torque_nm(chain.gravity_world_m_s2, links, &motion)?;
    Ok((k, torque))
}

impl<'a> Mechanics<'a> {
    fn new(
        axes: impl Iterator<Item = (Rotation, Link<'a>, [f64; 2])>,
        cup: Frame,
        contact_mass_kg: [f64; 2],
        gravity_world_m_s2: Vector,
        mu: [f64; 2],
        normal_newtons: [f64; 2],
    ) -> Result<Self> {
        if !certificate::supported_arithmetic() {
            return Err(Failure::Inconclusive);
        }
        let mut model = Self {
            frames: Vec::new(),
            links: Vec::new(),
            torque_nm: Vec::new(),
            cup,
            contact_mass_kg,
            gravity: gravity_world_m_s2,
            mu,
            normal_newtons,
        };
        for (rotation, link, torque) in axes {
            model.frames.push(Frame {
                rotation,
                offset_m: link.parent_offset,
            });
            model.links.push(link);
            model.torque_nm.push(torque);
        }
        let composite = model
            .links
            .last()
            .and_then(|link| link.bodies.last())
            .ok_or(Unsupported)?;
        if super::interval(contact_mass_kg)?.0 <= 0.
            || contact_mass_kg[0] > super::interval(composite.mass_kg)?.1
        {
            return Err(Unsupported);
        }
        Ok(model)
    }

    fn enclose(&self, cell: Cell, jets: &[JointJet]) -> Result<Enclosure> {
        let chain = SerialChain {
            joints: &self.frames,
            cup: self.cup,
            gravity_world_m_s2: self.gravity,
            mass_kg: self.contact_mass_kg,
        };
        let (k, torque_nm) = enclose_loads(&chain, &self.links, jets)?;
        Ok(Enclosure {
            cell,
            cup_xyz_newtons: k.cup_xyz_newtons,
            torque_nm,
            mu: self.mu,
        })
    }

    fn tray<'b>(
        &'b self,
        nodes: &'b [f64],
        edges: &'b [f64],
        [start_x, end_x]: [f64; 2],
    ) -> Tray<'b> {
        Tray {
            nodes,
            piece_edges: edges,
            normal_newtons: self.normal_newtons,
            torque_nm: &self.torque_nm,
            start_x,
            end_x,
            max_x: f64::MAX,
        }
    }

    fn physical(
        &self,
        nodes: &[f64],
        x: &[f64],
        edges: &[f64],
        depth: u8,
        enclose: impl Fn(Cell) -> Result<Enclosure>,
    ) -> Result<()> {
        if !certificate::supported_arithmetic() {
            return Err(Failure::Inconclusive);
        }
        let tray = self.tray(nodes, edges, [x[0], x[x.len() - 1]]);
        tray.verify_with(x, depth, |cell| tray.validate_loads(cell, enclose(cell)?))
    }
}

fn supplied_physical(report: &Report, check: impl FnOnce() -> Result<()>) -> Result<()> {
    if report.nodal_duration.is_some() {
        check()
    } else {
        Err(match report.nodal_verdict {
            Verdict::Inconclusive(certificate::Reason::InvalidInput) => Unsupported,
            Verdict::Inconclusive(certificate::Reason::Arithmetic) => Failure::Inconclusive,
            _ => Failure::InvalidClock,
        })
    }
}

impl<'a> Model<'a> {
    #[doc = "The last body is the carried body alone. Its COM and mass define the contact frame origin and force. Use with_composite for distinct contact and inertia data."]
    pub fn new(
        axes: Vec<Axis<'a>>,
        cup_rotation: Rotation,
        gravity_world_m_s2: Vector,
        mu: [f64; 2],
        normal_newtons: [f64; 2],
    ) -> Result<Self> {
        let payload = axes
            .last()
            .and_then(|axis| axis.link.bodies.last())
            .ok_or(Unsupported)?;
        let cup = Frame {
            offset_m: payload.com_m,
            rotation: cup_rotation,
        };
        Self::with_composite(
            axes,
            cup,
            payload.mass_kg,
            gravity_world_m_s2,
            mu,
            normal_newtons,
        )
    }

    #[doc = "The final body already includes the carried mass. Supply its composite COM and tensor in the link, but the distinct contact frame in tip coordinates and carried mass here. No extra dynamics body is added. Caller attests composition and correlated bounds."]
    pub fn with_composite(
        axes: Vec<Axis<'a>>,
        cup: Frame,
        contact_mass_kg: [f64; 2],
        gravity_world_m_s2: Vector,
        mu: [f64; 2],
        normal_newtons: [f64; 2],
    ) -> Result<Self> {
        if axes
            .iter()
            .any(|axis| axis.joint.pieces.iter().any(|p| p.coefficients.len() > 17))
        {
            return Err(Unsupported);
        }
        let mechanics = Mechanics::new(
            axes.iter().map(|a| (a.rotation, a.link, a.torque_nm)),
            cup,
            contact_mass_kg,
            gravity_world_m_s2,
            mu,
            normal_newtons,
        )?;
        Ok(Self {
            joints: axes.into_iter().map(|a| a.joint).collect(),
            mechanics,
        })
    }

    fn enclose(&self, cell: Cell) -> Result<Enclosure> {
        let jets = self
            .joints
            .iter()
            .map(|j| jet(j, cell.closed))
            .collect::<Result<Vec<_>>>()?;
        self.mechanics.enclose(cell, &jets)
    }

    fn edges(&self, start: f64) -> Vec<f64> {
        let mut edges = vec![start];
        for joint in &self.joints {
            edges.extend(joint.pieces.iter().map(|p| p.span[1]));
            edges.extend(joint.limits.iter().map(|l| l.span[1]));
        }
        edges.sort_unstable_by(f64::total_cmp);
        edges.dedup();
        edges
    }

    fn physical(&self, nodes: &[f64], x: &[f64], depth: u8) -> Result<()> {
        self.mechanics
            .physical(nodes, x, &self.edges(nodes[0]), depth, |cell| {
                self.enclose(cell)
            })
    }

    #[doc = "Conservative joint-only LP. Original joint and physical constraints are independently rechecked on the same returned x. No physical cuts or retry."]
    pub fn generate_and_verify(
        &'a self,
        grid: &'a [f64],
        endpoints: [Interval; 2],
        generation: joint_candidate::Budget,
        verification: certificate::Budget,
        tray_depth: u8,
    ) -> std::result::Result<Checked<'a>, joint_candidate::Failure> {
        let candidate = joint_candidate::generate_and_verify(
            grid,
            &self.joints,
            endpoints[0],
            endpoints[1],
            generation,
            verification,
        )?;
        Ok(self.recheck(candidate, tray_depth))
    }

    fn recheck(&'a self, candidate: CheckedCandidate<'a>, tray_depth: u8) -> Checked<'a> {
        let p = candidate.problem();
        let physical = self.physical(p.grid, p.x, tray_depth);
        Checked {
            model: self,
            source: Source::Generated(candidate),
            physical,
        }
    }

    #[doc = "Add conservative normal, inscribed friction polygon and torque rows on the joint proposal mesh. At most 16384 load evaluations across rebuilds. Failure is inconclusive. Inspect verified() for the independent original nodal and circular checks."]
    pub fn plan_and_verify(
        &'a self,
        grid: &'a [f64],
        [start, end]: [Interval; 2],
        generation: joint_candidate::Budget,
        verification: certificate::Budget,
        tray_depth: u8,
    ) -> std::result::Result<Checked<'a>, PlanFailure> {
        let first = *grid.first().ok_or(joint_candidate::Failure::InvalidInput)?;
        let edges = self.edges(first);
        let tray = self.mechanics.tray(grid, &edges, [start.lo, end.lo]);
        tray.validate_limits()
            .map_err(|_| PlanFailure::InvalidLimits)?;
        let mut remaining = super::MAX_CELLS;
        let candidate = joint_candidate::generate_with_rows(
            grid,
            &self.joints,
            [start, end],
            generation,
            verification,
            |lp, stage, closed| {
                let cell = Cell {
                    stage,
                    piece: edges.partition_point(|&s| s <= closed[0]) - 1,
                    closed,
                };
                remaining = remaining
                    .checked_sub(1)
                    .ok_or(PlanFailure::LoadBudget { cell })?;
                self.enclose(cell)
                    .and_then(|e| tray.validate_loads(cell, e))
                    .and_then(|loads| tray.add_rows(lp, cell, loads))
                    .map_err(|reason| PlanFailure::PhysicalRows { cell, reason })
            },
        )?;
        Ok(self.recheck(candidate, tray_depth))
    }

    #[doc = "Check external nodal x directly. No LP evidence is inferred. Physical evaluation requires a valid covered domain and a computable time law."]
    pub fn verify(
        &'a self,
        grid: &'a [f64],
        x: &'a [f64],
        endpoint_x: [[f64; 2]; 2],
        verification: certificate::Budget,
        tray_depth: u8,
    ) -> Checked<'a> {
        let problem = Problem {
            grid,
            x,
            endpoint_x,
            joints: &self.joints,
            solver: None,
        };
        let report = certificate::verify_nodal(&problem, verification);
        let physical = supplied_physical(&report, || self.physical(grid, x, tray_depth));
        Checked {
            model: self,
            source: Source::Supplied(problem, report),
            physical,
        }
    }
}

#[cfg(test)]
mod tests;
