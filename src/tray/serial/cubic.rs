use super::*;
use crate::{
    certificate::{CubicProblem, Limits},
    cubic::CubicPath,
};

#[derive(Debug)]
pub struct CubicAxis<'a> {
    pub limits: Vec<Limits>,
    pub rotation: Rotation,
    pub link: Link<'a>,
    pub torque_nm: [f64; 2],
}

#[derive(Debug)]
pub struct CubicModel<'a> {
    path: &'a CubicPath,
    limits: Vec<Vec<Limits>>,
    mechanics: Mechanics<'a>,
}

#[derive(Debug)]
pub struct CubicChecked<'a> {
    model: &'a CubicModel<'a>,
    problem: CubicProblem<'a>,
    report: Report,
    physical: Result<()>,
}

impl<'a> CubicChecked<'a> {
    pub fn model(&self) -> &'a CubicModel<'a> {
        self.model
    }

    pub fn problem(&self) -> CubicProblem<'a> {
        self.problem
    }

    pub fn joint_report(&self) -> &Report {
        &self.report
    }

    pub fn physical(&self) -> Result<()> {
        self.physical
    }

    pub fn verified(&self) -> bool {
        self.report.nodal_verdict == Verdict::VerifiedNodal && self.physical.is_ok()
    }
}

impl<'a> CubicModel<'a> {
    pub fn new(
        path: &'a CubicPath,
        axes: Vec<CubicAxis<'a>>,
        cup_rotation: Rotation,
        gravity_world_m_s2: Vector,
        mu: [f64; 2],
        normal_newtons: [f64; 2],
    ) -> Result<Self> {
        let payload = axes
            .last()
            .and_then(|a| a.link.bodies.last())
            .ok_or(Unsupported)?;
        let cup = Frame {
            offset_m: payload.com_m,
            rotation: cup_rotation,
        };
        Self::with_composite(
            path,
            axes,
            cup,
            payload.mass_kg,
            gravity_world_m_s2,
            mu,
            normal_newtons,
        )
    }

    pub fn with_composite(
        path: &'a CubicPath,
        axes: Vec<CubicAxis<'a>>,
        cup: Frame,
        contact_mass_kg: [f64; 2],
        gravity_world_m_s2: Vector,
        mu: [f64; 2],
        normal_newtons: [f64; 2],
    ) -> Result<Self> {
        if axes.len() != path.axes() {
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
            path,
            limits: axes.into_iter().map(|a| a.limits).collect(),
            mechanics,
        })
    }

    pub fn path(&self) -> &'a CubicPath {
        self.path
    }

    pub fn limits(&self) -> &[Vec<Limits>] {
        &self.limits
    }

    fn edges(&self) -> Vec<f64> {
        let mut edges = vec![self.path.domain()[0]];
        edges.extend(self.path.spans().iter().map(|s| s.bounds()[1]));
        edges.extend(self.limits.iter().flatten().map(|l| l.span[1]));
        edges.sort_unstable_by(f64::total_cmp);
        edges.dedup();
        edges
    }

    fn enclose(&self, cell: Cell) -> Result<Enclosure> {
        let span = self.path.span_for(cell.closed).map_err(|_| Unsupported)?;
        let jets = (0..self.path.axes())
            .map(|axis| {
                let rows = span
                    .restrict(axis, cell.closed)
                    .map_err(|_| Failure::Inconclusive)?
                    .rows;
                let [q, q_s, q_ss] = rows.map(|row| row.hull());
                Ok(JointJet { q, q_s, q_ss })
            })
            .collect::<Result<Vec<_>>>()?;
        self.mechanics.enclose(cell, &jets)
    }

    pub fn verify(
        &'a self,
        grid: &'a [f64],
        x: &'a [f64],
        endpoint_x: [[f64; 2]; 2],
        verification: certificate::Budget,
        tray_depth: u8,
    ) -> CubicChecked<'a> {
        let problem = CubicProblem {
            grid,
            x,
            endpoint_x,
            path: self.path,
            limits: &self.limits,
        };
        let report = certificate::verify_cubic(&problem, verification);
        let physical = supplied_physical(&report, || {
            self.mechanics
                .physical(grid, x, &self.edges(), tray_depth, |cell| {
                    self.enclose(cell)
                })
        });
        CubicChecked {
            model: self,
            problem,
            report,
            physical,
        }
    }
}

#[derive(Debug)]
pub struct CubicPlan<'a> {
    model: &'a CubicModel<'a>,
    grid: &'a [f64],
    endpoint_x: [[f64; 2]; 2],
    proposal: joint_candidate::Proposal,
    report: Report,
    physical: Result<()>,
}

impl CubicPlan<'_> {
    pub fn model(&self) -> &CubicModel<'_> {
        self.model
    }

    pub fn problem(&self) -> CubicProblem<'_> {
        CubicProblem {
            grid: self.grid,
            x: &self.proposal.candidate().x,
            endpoint_x: self.endpoint_x,
            path: self.model.path,
            limits: self.model.limits(),
        }
    }

    pub fn proposal(&self) -> &joint_candidate::Proposal {
        &self.proposal
    }
    pub fn joint_report(&self) -> &Report {
        &self.report
    }
    pub fn physical(&self) -> Result<()> {
        self.physical
    }
    pub fn verified(&self) -> bool {
        self.report.nodal_verdict == Verdict::VerifiedNodal && self.physical.is_ok()
    }
}

impl<'a> CubicModel<'a> {
    fn recheck(
        &'a self,
        grid: &'a [f64],
        endpoints: [Interval; 2],
        proposal: joint_candidate::Proposal,
        verification: certificate::Budget,
        tray_depth: u8,
    ) -> std::result::Result<CubicPlan<'a>, joint_candidate::Failure> {
        let endpoint_x = endpoints.map(|e| [e.lo, e.hi]);
        let CubicChecked {
            mut report,
            physical,
            ..
        } = self.verify(
            grid,
            &proposal.candidate().x,
            endpoint_x,
            verification,
            tray_depth,
        );
        let duration = report
            .nodal_duration
            .ok_or(joint_candidate::Failure::Arithmetic)?;
        report.solver_residuals = Some(
            proposal
                .residuals(grid, duration)
                .map_err(|_| joint_candidate::Failure::Arithmetic)?,
        );
        Ok(CubicPlan {
            model: self,
            grid,
            endpoint_x,
            proposal,
            report,
            physical,
        })
    }

    pub fn generate_and_verify(
        &'a self,
        grid: &'a [f64],
        endpoints: [Interval; 2],
        generation: joint_candidate::Budget,
        verification: certificate::Budget,
        tray_depth: u8,
    ) -> std::result::Result<CubicPlan<'a>, joint_candidate::Failure> {
        let proposal = joint_candidate::cubic_with_rows(
            grid,
            self.path,
            &self.limits,
            endpoints,
            generation,
            |_, _, _| Ok::<_, joint_candidate::Failure>(()),
        )?;
        self.recheck(grid, endpoints, proposal, verification, tray_depth)
    }

    pub fn plan_and_verify(
        &'a self,
        grid: &'a [f64],
        endpoints: [Interval; 2],
        generation: joint_candidate::Budget,
        verification: certificate::Budget,
        tray_depth: u8,
    ) -> std::result::Result<CubicPlan<'a>, PlanFailure> {
        let edges = self.edges();
        let tray = self.mechanics.tray(grid, &edges, endpoints.map(|e| e.lo));
        tray.validate_limits()
            .map_err(|_| PlanFailure::InvalidLimits)?;
        let mut remaining = crate::tray::MAX_CELLS;
        let proposal = joint_candidate::cubic_with_rows(
            grid,
            self.path,
            &self.limits,
            endpoints,
            generation,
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
        Ok(self.recheck(grid, endpoints, proposal, verification, tray_depth)?)
    }
}

#[cfg(test)]
mod planning_tests;
