pub const STAGE_LIMIT: usize = 128;
pub const BUDGET: usize = 1 << 28;
const ROW_CAP: usize = 8192;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Forward,
    Jvp,
    Vjp,
    PhaseOne,
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub double: bool,
    pub tensor: bool,
    pub mode: Mode,
    pub batch: usize,
    pub nodes: usize,
    pub rows: usize,
    pub fixed: usize,
    pub peak: usize,
    pub stage: Option<usize>,
    pub quadratic: bool,
    pub span_scratch: usize,
}

pub struct Workspace {
    pub stride: usize,
    pub width: usize,
    pub budget_words: usize,
}

impl Shape {
    pub fn host(batch: usize, nodes: usize, rows: usize, mode: Mode) -> Self {
        Self {
            batch,
            nodes,
            rows,
            mode,
            double: true,
            tensor: false,
            fixed: 0,
            peak: 0,
            stage: None,
            quadratic: false,
            span_scratch: 0,
        }
    }

    pub fn stage_cap(self) -> Option<usize> {
        (self.double && !self.tensor).then_some(STAGE_LIMIT)
    }

    fn has_row_cap(self) -> bool {
        self.tensor || self.mode == Mode::PhaseOne
    }

    pub fn ceiling(self) -> usize {
        let total = self.nodes.saturating_sub(1).saturating_mul(STAGE_LIMIT);
        if !self.double {
            ROW_CAP
        } else if self.has_row_cap() {
            total.min(ROW_CAP)
        } else {
            total
        }
    }

    pub fn workspace(self) -> Workspace {
        let n = self.nodes;
        let m = self.rows;
        if n > usize::MAX / 128
            || m > usize::MAX / 128
            || self.peak > usize::MAX / 4
            || self.span_scratch > usize::MAX / 4
        {
            return Workspace {
                stride: usize::MAX,
                width: usize::MAX,
                budget_words: usize::MAX,
            };
        }
        if self.mode == Mode::PhaseOne {
            let stride = 5 * n + 11 * m;
            return Workspace {
                stride,
                width: n + 1,
                budget_words: stride + n + 1,
            };
        }
        let base = if self.double {
            2 + 18 * n + 11 * m
        } else {
            2 + 12 * n + 8 * m
        };
        let stride = base
            + if self.quadratic {
                1 + if self.double { 11 * n } else { 8 * n }
            } else {
                0
            };
        let cost = if self.quadratic {
            1 + 5 * n.saturating_sub(1)
        } else {
            0
        };
        let product = 1 + 3 * n + 4 * m;
        let width = if self.mode == Mode::Forward {
            if self.tensor {
                (n + 4).max(self.peak)
            } else {
                n + 4
            }
        } else if !self.double && self.mode == Mode::Jvp {
            let scratch = if self.tensor {
                2 * n + 2 * m
            } else {
                self.span_scratch.max(2 * n)
            };
            1 + n + 4 * m + cost + scratch
        } else {
            product + cost
        };
        let budget_words = if self.tensor {
            stride + width.max(product + cost)
        } else if self.double {
            base + if self.mode == Mode::Forward {
                n + 4
            } else {
                product
            }
        } else {
            stride + width
        };
        Workspace {
            stride,
            width,
            budget_words,
        }
    }

    pub fn word_bytes(self) -> usize {
        if self.double { 8 } else { 4 }
    }

    fn capacity(self) -> usize {
        (BUDGET / self.word_bytes() / self.workspace().budget_words).min(65536)
    }

    pub fn checks(self) -> Vec<&'static str> {
        let mut failures = Vec::new();
        if !(2..=1024).contains(&self.nodes) {
            failures.push("nodes");
        }
        if !(1..=65536).contains(&self.batch) {
            failures.push("batch");
        }
        if self.rows > self.ceiling() {
            failures.push("rows");
        }
        if self.stage_cap().is_some_and(|cap| self.peak > cap) {
            failures.push("stage");
        }
        if self.tensor {
            if self.fixed > self.nodes || (self.fixed == 0 && self.rows == 0) {
                failures.push("inputs");
            }
            if self.peak > self.rows
                || self.peak.saturating_mul(self.nodes.saturating_sub(1)) < self.rows
            {
                failures.push("peak");
            }
        }
        if self.batch > BUDGET / self.word_bytes() / self.workspace().budget_words {
            failures.push("workspace");
        }
        failures
    }

    pub fn max_batch(self) -> usize {
        if (Self { batch: 1, ..self }).checks().is_empty() {
            self.capacity()
        } else {
            0
        }
    }

    pub fn max_rows_for_batch(self) -> usize {
        if !(2..=1024).contains(&self.nodes) || !(1..=65536).contains(&self.batch) {
            return 0;
        }
        let mut low = 0;
        let mut high = self.ceiling();
        while low < high {
            let rows = low + (high - low).div_ceil(2);
            if (Self {
                rows,
                peak: self.peak.min(rows),
                ..self
            })
            .capacity()
                >= self.batch
            {
                low = rows;
            } else {
                high = rows - 1;
            }
        }
        low
    }

    pub fn diagnostic(self, checks: &[&str]) -> String {
        let dtype = if self.double { "FP64" } else { "FP32" };
        let route = if self.tensor { "tensor" } else { "host" };
        let mode = match self.mode {
            Mode::Forward => "forward",
            Mode::Jvp => "jvp",
            Mode::Vjp => "vjp",
            Mode::PhaseOne => "phase_one",
        };
        let show = |v: Option<usize>| v.map_or_else(|| "None".into(), |x| x.to_string());
        let rule = if !self.double {
            ROW_CAP.to_string()
        } else if self.has_row_cap() {
            format!("min({ROW_CAP},{STAGE_LIMIT}*(N-1))")
        } else {
            format!("{STAGE_LIMIT}*(N-1)")
        };
        let advice = if checks == ["workspace"] && self.max_batch() > 0 {
            "; split the batch"
        } else {
            ""
        };
        format!(
            "CUDA Shape {dtype} {route} {mode} N={} batch={} actual_rows={} max_supported_rows={} H={} stage={} stage_cap={} rule={rule} max_batch={} limiting_checks={}{advice}",
            self.nodes,
            self.batch,
            self.rows,
            self.ceiling(),
            self.peak,
            show(self.stage),
            show(self.stage_cap()),
            self.max_batch(),
            checks.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_matches_route_ceiling() {
        let host = Shape {
            peak: 65,
            ..Shape::host(1, 129, 8193, Mode::Forward)
        };
        let tensor = Shape {
            tensor: true,
            ..host
        };
        let phase = Shape {
            mode: Mode::PhaseOne,
            ..host
        };
        for (shape, ceiling, rule) in [
            (host, 16384, "128*(N-1)"),
            (tensor, 8192, "min(8192,128*(N-1))"),
            (phase, 8192, "min(8192,128*(N-1))"),
            (
                Shape {
                    double: false,
                    ..host
                },
                8192,
                "8192",
            ),
            (
                Shape {
                    double: false,
                    ..tensor
                },
                8192,
                "8192",
            ),
        ] {
            assert_eq!(shape.ceiling(), ceiling);
            let checks = shape.checks();
            assert_eq!(checks.contains(&"rows"), ceiling < shape.rows);
            let message = shape.diagnostic(&checks);
            assert!(message.contains(&format!("max_supported_rows={ceiling} ")));
            assert!(message.contains(&format!("rule={rule} ")));
        }
    }
}
