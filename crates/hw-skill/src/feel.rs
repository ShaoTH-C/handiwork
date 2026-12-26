//! The search in one piece, for any arm that can press a part down and lean it.

use crate::belief::{BeliefView, Estimate, Reading, Sym2};
use crate::contact::{centre_of_pressure, dot, norm, scale, Rim, Touch, V2};
use crate::search::{Aim, Search, Strategy, LEAN};
use hw_types::{Pose, DT_CTRL};

pub const PRESS: f64 = 5.0; // N
/// noise of the centre of pressure at that force, more while the force is off by a newton or two
const COP_NOISE: f64 = 0.9e-3;
const ROUGH: f64 = 4.0;
const OFF: f64 = 2.0;
/// this much below any height at which the tip could still rest on the rim
const FALLEN: f64 = 0.3e-3;
const PATIENCE: f64 = 9.0;
/// how far from the goal the edge catches the leaning tip
const CATCH: f64 = 0.6e-3;
const AROUND: f64 = 3e-3;

/// Frame of the face for all of it: z up, zero where the upright tip touched first.
#[derive(Clone, Debug)]
pub struct Feel {
    pub strategy: Strategy,
    pub rim: Rim,
    search: Search,
    cov_o: Sym2,
    room: V2,
    reach: f64,
    t: f64,
    tick: u32,
    low: u32,
    touch: Option<Touch>,
    rolls: u32,
    pub restarts: u32,
}

pub(crate) fn flat(p: &Pose) -> V2 {
    [p.p[0], p.p[1]]
}

/// Sine of the lean times the direction of the low side.
pub(crate) fn low_side(p: &Pose) -> V2 {
    let z = p.axis(2);
    [z[0], z[1]]
}

impl Feel {
    /// The mate lies within +-`band` of `centre`; further than `room` from it the two faces no longer lie on each other.
    pub fn new(strategy: Strategy, rim: Rim, centre: V2, band: f64, cov_o: Sym2, room: V2) -> Feel {
        let search = Search::new(strategy, rim, centre, band, cov_o, room);
        let reach = (room[0].min(room[1]) - rim.disc).max(rim.open) + 2.0 * cov_o[0].max(cov_o[2]).sqrt();
        Feel { strategy, rim, search, cov_o, room, reach, t: 0.0, tick: 0, low: 0, touch: None, rolls: 0, restarts: 0 }
    }

    pub fn from(mut self, xy: V2) -> Feel {
        self.search = self.search.from(xy);
        self
    }

    pub fn again(&mut self, xy: V2) {
        self.search.again(xy);
        (self.t, self.low) = (0.0, 0);
    }

    /// Once a millisecond: where the tip is, where it was when the sensor felt `wrench`, and back comes where to press next.
    pub fn update(&mut self, tip: &Pose, late: &Pose, wrench: &[f64; 6]) -> Aim {
        self.t += DT_CTRL;
        self.tick += 1;
        let tilt = low_side(late);
        let lean = norm(tilt);
        let est = *self.estimate();
        let sunk = if self.rim.bore {
            tip.p[2] < -FALLEN - lean * self.reach
        } else {
            // who does not listen does not learn how the tip sits in the hand either
            let slack = if self.strategy == Strategy::Belief { 0.0 } else { 2.0 * lean * self.cov_o[0].max(self.cov_o[2]).sqrt() };
            tip.p[2] - est.zero - dot(low_side(tip), est.offset) < -FALLEN - slack
        };
        self.low = if sunk { self.low + 1 } else { 0 };
        if self.low == 9 {
            self.search.belief.pin(flat(tip), CATCH);
        }
        let off = wrench[2] - PRESS;
        let mut reading = None;
        if self.tick.is_multiple_of(20) && lean > 0.8 * LEAN && off.abs() < OFF && self.low == 0 {
            let (p, u) = (flat(late), scale(tilt, 1.0 / lean));
            let noise = COP_NOISE * (1.0 + ROUGH * off * off);
            reading = Some(Reading { c: centre_of_pressure(wrench), noise, p, u, lean, z: late.p[2] });
            self.touch = self.rim.reading(est.mean, p, u).map(|r| r.1);
        }
        let aim = self.search.tick(DT_CTRL, reading);
        if self.t > PATIENCE && !self.caught() && self.strategy == Strategy::Belief {
            self.rolls += self.search.rolls;
            self.restarts += 1;
            self.search = Search::new(self.strategy, self.rim, est.mean, est.sigma + AROUND, self.cov_o, self.room).from(flat(tip));
            (self.t, self.tick, self.low) = (0.0, 0, 0);
        }
        aim
    }

    /// The tip is lower than the rim lets it be.
    pub fn caught(&self) -> bool {
        self.low > 8
    }

    pub fn inside(&mut self, xy: V2) {
        self.within(xy, self.rim.clearance());
    }

    /// `play` is what is left between the two below their bevels.
    pub fn within(&mut self, xy: V2, play: f64) {
        self.search.belief.pin(xy, 0.5 * play);
    }

    pub fn estimate(&self) -> &Estimate {
        self.search.belief.estimate()
    }

    /// The mate itself, not the place for the believed tip, and its standard deviation.
    pub fn mate(&self) -> (V2, f64) {
        self.search.belief.mate()
    }

    pub fn touch(&self) -> Option<Touch> {
        self.touch
    }

    pub fn rolls(&self) -> u32 {
        self.rolls + self.search.rolls
    }

    pub fn view(&self) -> BeliefView {
        self.search.belief.view()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::{add, sub};
    use hw_types::Pcg32;

    fn run(rim: Rim, g: &mut Pcg32) -> (Feel, V2, V2) {
        let mate = [g.uniform(-5e-3, 5e-3), g.uniform(-5e-3, 5e-3)];
        let o = [2e-3 * g.normal(), 0.3e-3 * g.normal()];
        let goal = sub(mate, o);
        let mut feel = Feel::new(Strategy::Belief, rim, [0.0; 2], 5e-3, [4e-6, 0.0, 0.09e-6], [0.018; 2]);
        let (mut aim, mut fallen) = (Aim::default(), 0.0);
        for _ in 0..8000 {
            let lean = norm(aim.lean);
            let u = scale(aim.lean, 1.0 / lean.max(1e-9));
            let mut tip = Pose::from_axis_angle([0.0; 3], [-aim.lean[1], aim.lean[0], 0.0], lean);
            let k = rim.reading(goal, aim.xy, u).filter(|_| norm(sub(goal, aim.xy)) > 0.8e-3 && fallen == 0.0);
            let c = k.map_or([0.0; 2], |(k, _)| add(k, o));
            fallen = if k.is_some() { 0.0 } else { fallen + 12e-6 };
            tip.p = [aim.xy[0], aim.xy[1], dot(low_side(&tip), c) - fallen];
            let c = add(c, [0.9e-3 * g.normal(), 0.9e-3 * g.normal()]);
            aim = feel.update(&tip, &tip, &[0.0, 0.0, PRESS, PRESS * c[1], -PRESS * c[0], 0.0]);
            if feel.caught() {
                break;
            }
        }
        (feel, goal, aim.xy)
    }

    #[test]
    fn a_hole_and_a_shaft_are_found_and_not_claimed_before() {
        let mut g = Pcg32::new(8);
        for rim in [Rim { disc: 8e-3, open: 8.05e-3, bore: false }, Rim { disc: 4e-3, open: 4.5e-3, bore: true }] {
            for i in 0..12 {
                let (mut feel, goal, xy) = run(rim, &mut g);
                assert!(feel.caught() && norm(sub(goal, xy)) < 1.6e-3, "{rim:?} {i}: {} mm off", 1e3 * norm(sub(goal, xy)));
                feel.inside(goal);
                let v = feel.view();
                let best = (0..v.data.len()).max_by(|&a, &b| v.data[a].total_cmp(&v.data[b])).unwrap();
                let at = [v.origin[0] + v.cell * (best % v.nx) as f64, v.origin[1] + v.cell * (best / v.nx) as f64];
                assert!(norm(sub(at, add(goal, feel.estimate().offset))) < 1.5 * v.cell && feel.estimate().sigma < 0.3e-3);
            }
        }
    }
}
