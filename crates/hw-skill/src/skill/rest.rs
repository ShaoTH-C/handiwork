//! Going home, and putting a part down.

use super::{Ctx, Line, Move, Reason, Skill, Step, CARRY, GRIP_FORCE, OPEN};
use hw_types::{fm, v3, Pose, Setpoint, DT_CTRL};

/// The home pose, and stay there.
#[derive(Default)]
pub struct Home {
    way: Option<Move>,
    up: Option<Line>,
    posture: [f64; 7],
    there: bool,
}

const RAISE: f64 = 0.06;

impl Skill for Home {
    fn tick(&mut self, c: &mut Ctx) -> Step {
        let home = c.arm.model.home;
        if c.w.held.is_none() {
            *c.grip = [OPEN, GRIP_FORCE];
        }
        let far = home.iter().zip(&c.s.q).any(|(a, b)| (a - b).abs() > 0.02);
        if self.there || !far {
            self.there = true;
            *c.sp = Setpoint::Joint { q: home, qd: [0.0; 7], qdd: [0.0; 7] };
            return Step::Done;
        }
        if let Some(l) = self.up.as_mut().filter(|l| !l.over(0.1)) {
            let (to, v) = l.tick();
            c.task(Pose::IDENTITY, Pose::IDENTITY, to, v, CARRY, None, self.posture);
            return Step::Go;
        }
        if self.way.is_none() {
            c.why("nothing to do");
        }
        let way = self.way.get_or_insert_with(|| Move::to(c, c.arm.fk(&home), 0.0));
        match way.tick(c) {
            Ok(there) => self.there = there,
            Err(r) if self.up.is_some() => return Step::Fail(r),
            Err(_) => {
                let from = c.st.tool;
                self.up = Some(Line::new(from, Pose { p: v3::add(from.p, [0.0, 0.0, RAISE]), q: from.q }, 0.2));
                self.posture = c.s.q;
                self.way = None;
            }
        }
        Step::Go
    }

    fn phase(&self) -> (usize, &'static str) {
        (usize::from(self.there), if self.there { "watching" } else { "home" })
    }
}

enum Phase {
    Hover(Move),
    Down(Pose, f64),
    Open(f64),
    Up(Line),
}

pub struct Place {
    phase: Option<Phase>,
    spot: Pose,
    posture: [f64; 7],
}

const HOVER: f64 = 0.03;
const DOWN: f64 = 0.04;
/// the table is not further below than this
const DEEP: f64 = 0.06;

impl Place {
    pub fn new() -> Place {
        Place { phase: None, spot: Pose::IDENTITY, posture: [0.0; 7] }
    }

    fn free_spot(c: &Ctx) -> Option<v3::V3> {
        let board = c.board()?;
        let room = |x: f64, y: f64| {
            let clear = |p: &Pose, r: f64| v3::norm([p.p[0] - x, p.p[1] - y, 0.0]) > r;
            let on_board = board.inv().apply([x, y, 0.0]);
            c.w.parts.iter().enumerate().all(|(i, o)| c.w.held.is_some_and(|h| h.part == i) || clear(&o.pose, 0.07))
                && (on_board[0].abs() > 0.2 || on_board[1].abs() > 0.17)
        };
        let mut best: Option<(f64, v3::V3)> = None;
        for ix in 0..8 {
            for iy in 0..13 {
                let (x, y) = (0.36 + 0.04 * f64::from(ix), -0.3 + 0.05 * f64::from(iy));
                let way = v3::norm([x - c.st.tool.p[0], y - c.st.tool.p[1], 0.0]);
                if room(x, y) && best.is_none_or(|b| way < b.0) {
                    best = Some((way, [x, y, 0.0]));
                }
            }
        }
        best.map(|b| b.1)
    }
}

impl Skill for Place {
    fn tick(&mut self, c: &mut Ctx) -> Step {
        let Some(held) = c.w.held else {
            return if c.w.releasing { Step::Go } else { Step::Done };
        };
        let next = match &mut self.phase {
            None => {
                let Some(spot) = Self::free_spot(c) else { return c.fail(Reason::Unreachable, "no free spot on the table") };
                c.why(format!("free spot at {:.2}, {:.2} m", spot[0], spot[1]));
                // upright, turned as little as possible
                let x = (c.st.tool * held.tip).axis(0);
                let up = Pose::from_axis_angle(spot, [0.0, 0.0, 1.0], fm::atan2(x[1], x[0]));
                let above = Pose { p: v3::add(up.p, [0.0, 0.0, HOVER + held.axial]), q: up.q };
                Some(Phase::Hover(Move::to(c, above * held.tip.inv(), 5.0)))
            }
            Some(Phase::Hover(m)) => match m.tick(c) {
                Ok(true) => {
                    self.posture = m.end(c.s.q);
                    c.why(format!("{:.0} mm above the table", 1e3 * (HOVER + held.axial)));
                    Some(Phase::Down(c.st.tool, c.st.tool.p[2] - DEEP))
                }
                Ok(false) => None,
                Err(e) => return Step::Fail(e),
            },
            Some(Phase::Down(to, end)) => {
                to.p[2] -= DOWN * DT_CTRL;
                if to.p[2] < *end {
                    return c.fail(Reason::Lost, format!("no table within {:.0} mm", 1e3 * DEEP));
                }
                c.task(Pose::IDENTITY, Pose::IDENTITY, *to, [0.0, 0.0, -DOWN, 0.0, 0.0, 0.0], CARRY, None, self.posture);
                let force = c.st.w_ext_c[2];
                (force > 3.0).then(|| {
                    c.why(format!("{force:.1} N on the table"));
                    Phase::Open(0.0)
                })
            }
            Some(Phase::Open(t)) => {
                if *t == 0.0 {
                    c.w.releasing = true;
                    self.spot = c.st.tool * held.tip;
                }
                *t += DT_CTRL;
                *c.grip = [OPEN, GRIP_FORCE];
                (*t > 0.25).then(|| {
                    c.why("fingers open");
                    let from = c.st.tool;
                    Phase::Up(Line::new(from, Pose { p: v3::add(from.p, v3::scale(from.axis(2), -0.08)), q: from.q }, 0.25))
                })
            }
            Some(Phase::Up(l)) => {
                let (to, v) = l.tick();
                c.task(Pose::IDENTITY, Pose::IDENTITY, to, v, CARRY, None, self.posture);
                if l.over(0.0) {
                    let t = c.w.t;
                    c.w.parts[held.part].found(t, self.spot, held.sigma[0]);
                    c.w.held = None;
                    c.w.releasing = false;
                    c.arm.set_payload(None);
                    c.why("stands on the table");
                    return Step::Done;
                }
                None
            }
        };
        if next.is_some() {
            self.phase = next;
        }
        Step::Go
    }

    fn phase(&self) -> (usize, &'static str) {
        match self.phase {
            None | Some(Phase::Hover(_)) => (0, "hover"),
            Some(Phase::Down(..)) => (1, "descend"),
            Some(Phase::Open(_)) => (2, "open"),
            Some(Phase::Up(_)) => (3, "retreat"),
        }
    }
}
