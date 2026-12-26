//! Where to move the pressed tip until it falls in.

use crate::belief::{Belief, Reading, Sym2};
use crate::contact::{add, norm, scale, sub, Rim, V2};
use crate::manifest::PartKind;
use hw_types::fm;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Strategy {
    #[default]
    Belief,
    Spiral(Blind),
    Lissajous(Blind),
}

impl Strategy {
    pub fn all([spiral, lissajous]: [Blind; 2]) -> [(&'static str, Strategy); 3] {
        [("belief", Strategy::Belief), ("spiral", Strategy::Spiral(spiral)), ("lissajous", Strategy::Lissajous(lissajous))]
    }

    pub fn named(name: &str, b: [Blind; 2]) -> Option<Strategy> {
        Strategy::all(b).into_iter().find(|s| s.0 == name).map(|s| s.1)
    }
}

/// A curve that is run through without listening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blind {
    /// 0 keeps the tip upright
    pub lean: f64,
    /// distance of neighbouring lines, 0 = twice the clearance, 0.2 mm at least
    pub pitch: f64,
    pub speed: f64,
    /// the low side points where the curve goes, else it rolls around like in the belief search
    pub ahead: bool,
}

impl Blind {
    // each found the most holes with these, bench/tune.py
    pub fn spiral() -> Blind {
        Blind { lean: 7.0 * PI / 180.0, pitch: 2.4e-3, speed: 0.012, ahead: true }
    }

    pub fn lissajous() -> Blind {
        Blind { lean: 5.0 * PI / 180.0, pitch: 1.6e-3, speed: 0.02, ahead: true }
    }

    /// For the spiral and the Lissajous figure. Gear and nut take the one of the spiral for both.
    pub fn usual(kind: PartKind) -> [Blind; 2] {
        match kind {
            PartKind::Peg => [Blind::spiral(), Blind::lissajous()],
            PartKind::Gear => [Blind { lean: LEAN, pitch: 0.8e-3, speed: 0.008, ahead: true }; 2],
            PartKind::Nut => [Blind { lean: LEAN, pitch: 1.5e-3, speed: 0.02, ahead: false }; 2],
        }
    }
}

pub const LEAN: f64 = 3.0 * PI / 180.0;
pub const ROLL_TIME: f64 = 0.8;
const RAMP: f64 = 0.25;
/// in the middle the curve turns faster than a hand does, the low side comes after it with this time constant
const SWING: f64 = 0.08;
/// below this the tip goes to the mean instead of finishing the roll
const FOLLOW: f64 = 1.5e-3;
const FOLLOW_SPEED: f64 = 0.03;
const MIN_PITCH: f64 = 0.2e-3;
/// standard deviations of the in-hand offset, the largest one there is
const MOST: f64 = 1.75;
/// friction keeps the tip this far behind its reference
const TRAIL: f64 = 1.5e-3;

#[derive(Clone, Copy, Debug, Default)]
pub struct Aim {
    pub xy: V2,
    /// lean angle times the direction of the low side
    pub lean: V2,
}

#[derive(Clone, Debug)]
pub struct Search {
    pub strategy: Strategy,
    pub belief: Belief,
    pub rolls: u32,
    centre: V2,
    /// how far from the centre the goal can be
    reach: V2,
    room: V2,
    xy: V2,
    target: V2,
    t: f64,
    a: f64,
    lap: u32,
    low: V2,
}

/// A point of a curve: its speed along the parameter, and where the lap ends.
struct Spot {
    at: V2,
    rate: f64,
    end: f64,
}

impl Search {
    /// `centre` is the best guess of the goal, `band` the largest error of the camera on it per axis.
    pub fn new(strategy: Strategy, rim: Rim, centre: V2, band: f64, cov_o: Sym2, room: V2) -> Search {
        Search {
            strategy,
            belief: Belief::new(rim, centre, band, cov_o),
            rolls: 0,
            centre,
            reach: [cov_o[0], cov_o[2]].map(|s| band + MOST * s.sqrt() + TRAIL),
            room,
            xy: centre,
            target: centre,
            t: 0.0,
            a: 0.0,
            lap: 0,
            low: [0.0; 2],
        }
    }

    pub fn from(mut self, xy: V2) -> Search {
        self.xy = xy;
        self.target = xy;
        self
    }

    pub fn again(&mut self, xy: V2) {
        self.xy = xy;
        (self.t, self.low) = (0.0, [0.0; 2]);
    }

    pub fn tick(&mut self, dt: f64, r: Option<Reading>) -> Aim {
        self.t += dt;
        let (blind, spot) = match self.strategy {
            Strategy::Belief => {
                let lean = self.roll(dt, r);
                return Aim { xy: self.xy, lean };
            }
            Strategy::Spiral(b) => (b, self.spiral(self.pitch(&b))),
            Strategy::Lissajous(b) => (b, self.lissajous(self.pitch(&b))),
        };
        let was = self.xy;
        if self.glide(self.on_face(spot.at), FOLLOW_SPEED.max(2.0 * blind.speed) * dt) {
            self.a += blind.speed * dt / spot.rate;
            if self.a > spot.end {
                self.a = 0.0;
                self.lap += 1;
            }
        }
        let lean = blind.lean * (self.t / RAMP).min(1.0);
        let lean = if blind.ahead { self.lead(lean, sub(self.xy, was), dt) } else { self.wobble(lean) };
        Aim { xy: self.xy, lean }
    }

    /// Outwards, back in, outwards: each lap runs in the gaps of those before.
    fn spiral(&self, pitch: f64) -> Spot {
        let b = pitch / (2.0 * PI);
        let end = norm(self.reach) / b;
        let a = if self.lap.is_multiple_of(2) { self.a } else { end - self.a };
        // 0, 1/2, 1/4, 3/4, 1/8 .. of the pitch
        let r = a + 2.0 * PI * f64::from(self.lap.reverse_bits()) / 4_294_967_296.0;
        let (s, c) = fm::sin_cos(a);
        Spot { at: scale([c, s], b * r), rate: b * (1.0 + r * r).sqrt(), end }
    }

    fn lissajous(&self, pitch: f64) -> Spot {
        let ([x, y], far) = (self.reach, norm(self.reach));
        let n = (PI * x * y / (far * pitch)).round().max(3.0);
        let phase = 0.618 * PI / n * f64::from(self.lap);
        let ((sx, cx), (sy, cy)) = (fm::sin_cos(n * self.a), fm::sin_cos((n + 1.0) * self.a + phase));
        let rate = norm([x * n * cx, y * (n + 1.0) * cy]).max(0.03 * n * far);
        Spot { at: [x * sx, y * sy], rate, end: 2.0 * PI }
    }

    fn pitch(&self, blind: &Blind) -> f64 {
        if blind.pitch > 0.0 {
            blind.pitch
        } else {
            (2.0 * self.belief.rim.clearance()).max(MIN_PITCH)
        }
    }

    fn wobble(&self, lean: f64) -> V2 {
        let (s, c) = fm::sin_cos(2.0 * PI * self.t / ROLL_TIME);
        scale([c, s], lean)
    }

    fn lead(&mut self, lean: f64, way: V2, dt: f64) -> V2 {
        let to = scale(way, lean / norm(way).max(1e-12));
        self.low = add(self.low, scale(sub(to, self.low), dt / SWING));
        self.low
    }

    fn on_face(&self, way: V2) -> V2 {
        let far = |i: usize| (self.room[i] + 2.0 * self.belief.rim.disc - self.reach[i]).max(4e-3);
        add(self.centre, [way[0].clamp(-far(0), far(0)), way[1].clamp(-far(1), far(1))])
    }

    fn glide(&mut self, to: V2, step: f64) -> bool {
        let way = sub(to, self.xy);
        let d = norm(way);
        let there = d <= step;
        self.xy = if there { to } else { add(self.xy, scale(way, step / d)) };
        there
    }

    fn roll(&mut self, dt: f64, r: Option<Reading>) -> V2 {
        if let Some(r) = r {
            self.belief.observe(r);
        }
        self.belief.step();
        self.a += 2.0 * PI * dt / ROLL_TIME;
        let est = *self.belief.estimate();
        let full = self.a >= 2.0 * PI;
        if full {
            self.a -= 2.0 * PI;
            self.rolls += 1;
        }
        if est.sigma < FOLLOW {
            self.target = est.mean;
        } else if full {
            let rim = self.belief.rim;
            let limit = self.room[0].min(self.room[1]) - 1.5 * est.sigma;
            self.target = self.belief.best_view(0.95 * (rim.disc + rim.open), limit.max(4e-3));
        }
        self.glide(self.target, FOLLOW_SPEED * dt);
        let (s, c) = fm::sin_cos(self.a);
        let k = (self.t / RAMP).min(1.0);
        scale([c, s], LEAN * k * k * (3.0 - 2.0 * k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::oriented;
    use crate::contact::dot;
    use hw_types::{Pcg32, DT_CTRL};

    struct Found {
        path: f64,
        time: f64,
        ok: bool,
    }

    // no physics: upright the tip falls in within the clearance, leaned the edge pulls it in from 0.8 mm
    fn run(strategy: Strategy, c: f64, e: f64, g: &mut Pcg32) -> Found {
        let rim = Rim { disc: 8e-3, open: 8e-3 + c, bore: false };
        let b = g.uniform(0.0, 2.0 * PI);
        let y = [fm::cos(b), fm::sin(b)];
        let sx = (e / 3f64.sqrt()).min(4.5e-3);
        let ox = g.uniform(-1.0, 1.0) * e.min(8e-3);
        let o = add(scale([y[1], -y[0]], ox), scale(y, 0.3e-3 * g.normal()));
        let goal = sub([g.uniform(-e, e), g.uniform(-e, e)], o);
        let mut s = Search::new(strategy, rim, [0.0; 2], e, oriented(y, 0.3e-3, sx), [0.027; 2]);
        let upright = matches!(strategy, Strategy::Spiral(b) | Strategy::Lissajous(b) if b.lean == 0.0);
        let pull = if upright { c } else { 0.8e-3f64.max(c) };
        let (mut p, mut path, mut r) = ([0.0; 2], 0.0, None);
        for i in 0..60_000 {
            let aim = s.tick(DT_CTRL, r.take());
            path += norm(sub(aim.xy, p));
            p = aim.xy;
            let t = f64::from(i) * DT_CTRL;
            if norm(sub(goal, p)) < pull {
                return Found { path, time: t, ok: true };
            }
            let lean = norm(aim.lean);
            if i % 20 == 0 && lean > 0.0175 {
                let u = scale(aim.lean, 1.0 / lean);
                if let Some((k, _)) = rim.reading(goal, p, u) {
                    let c = [k[0] + o[0] + 1e-3 * g.normal(), k[1] + o[1] + 1e-3 * g.normal()];
                    r = Some(Reading { c, noise: 1e-3, p, u, lean, z: lean * dot(add(k, o), u) + 0.03e-3 * g.normal() });
                }
            }
        }
        Found { path, time: 60.0, ok: false }
    }

    fn table(n: usize) -> Vec<[f64; 3]> {
        let mut rows = vec![];
        for e in [2.5e-3, 5e-3, 12.5e-3] {
            for c in [0.5e-3, 0.1e-3, 0.05e-3] {
                let mut paths = [0.0; 3];
                for (k, (name, s)) in Strategy::all(Blind::usual(PartKind::Peg)).into_iter().enumerate() {
                    let mut g = Pcg32::new(21);
                    let f: Vec<Found> = (0..n).map(|_| run(s, c, e, &mut g)).collect();
                    let n = n as f64;
                    paths[k] = f.iter().map(|f| f.path).sum::<f64>() / n;
                    println!(
                        "{name:<10} error {:4.1} clearance {:4.2} mm   path {:6.1} mm   time {:5.2} s   found {:5.1} %",
                        e * 1e3,
                        c * 1e3,
                        paths[k] * 1e3,
                        f.iter().map(|f| f.time).sum::<f64>() / n,
                        f.iter().filter(|f| f.ok).count() as f64 / n * 100.0
                    );
                    if s == Strategy::Belief {
                        assert!(f.iter().all(|f| f.ok), "error {e} clearance {c}");
                    }
                }
                rows.push(paths);
            }
        }
        rows
    }

    fn gaps(strategy: Strategy, laps: u32) -> f64 {
        let rim = Rim { disc: 8e-3, open: 8.5e-3, bore: false };
        let mut s = Search::new(strategy, rim, [0.0; 2], 5e-3, oriented([1.0, 0.0], 2.9e-3, 0.3e-3), [0.027; 2]);
        let mut g = Pcg32::new(3);
        let mut goals: Vec<(V2, f64)> = (0..300).map(|_| ([g.uniform(-10e-3, 10e-3), g.uniform(-5.5e-3, 5.5e-3)], 1.0)).collect();
        let mut p = [0.0; 2];
        while s.lap < laps {
            let xy = s.tick(DT_CTRL, None).xy;
            assert!(norm(sub(xy, p)) <= FOLLOW_SPEED * DT_CTRL * 1.001);
            p = xy;
            for (goal, d) in &mut goals {
                *d = d.min(norm(sub(*goal, p)));
            }
        }
        goals.iter().fold(0.0f64, |m, g| m.max(g.1)) / 1e-3
    }

    #[test]
    fn blind_curves_leave_no_gap_and_come_back_between_their_lines() {
        let b = Blind { lean: 0.0, pitch: 0.0, speed: 0.015, ahead: false };
        assert!(gaps(Strategy::Spiral(b), 1) < 0.51);
        assert!(gaps(Strategy::Spiral(b), 2) < 0.36);
        assert!(gaps(Strategy::Lissajous(b), 1) < 0.72);
        assert!(gaps(Strategy::Lissajous(b), 3) < 0.5);
    }

    /// Share of the way more than 3 mm from the middle on which the low side is in front, and its fastest swing in leans per second.
    fn in_front(name: &str, b: Blind) -> (f64, f64) {
        let strategy = Strategy::named(name, [b; 2]).unwrap();
        let rim = Rim { disc: 8e-3, open: 8.1e-3, bore: false };
        let mut s = Search::new(strategy, rim, [0.0; 2], 5e-3, oriented([1.0, 0.0], 2.9e-3, 0.3e-3), [0.027; 2]);
        let (mut p, mut low, mut n, mut swing) = ([0.0; 2], [0.0; 2], [0.0; 2], 0f64);
        while s.lap < 2 {
            let aim = s.tick(DT_CTRL, None);
            let way = sub(aim.xy, p);
            swing = swing.max(norm(sub(aim.lean, low)) / DT_CTRL);
            (p, low) = (aim.xy, aim.lean);
            if norm(p) > 3e-3 {
                n[0] += 1.0;
                n[1] += f64::from(u8::from(dot(way, low) > 0.7 * norm(way) * b.lean));
            }
        }
        (n[1] / n[0], swing / b.lean)
    }

    #[test]
    fn the_low_side_goes_ahead_when_told() {
        for (b, name) in [(Blind::spiral(), "spiral"), (Blind::lissajous(), "lissajous")] {
            let [told, rolls] = [true, false].map(|ahead| in_front(name, Blind { ahead, ..b }));
            assert!(told.0 > 0.9 && told.1 < 2.0 / SWING && rolls.0 < 0.4, "{name}: {told:?} {rolls:?}");
        }
    }

    #[test]
    fn a_curve_goes_on_where_it_was_left() {
        for strategy in [Strategy::Spiral(Blind::spiral()), Strategy::Lissajous(Blind::lissajous())] {
            let rim = Rim { disc: 8e-3, open: 8.5e-3, bore: false };
            let new = || Search::new(strategy, rim, [0.0; 2], 5e-3, oriented([1.0, 0.0], 2.9e-3, 0.3e-3), [0.027; 2]);
            let (mut a, mut b) = (new(), new());
            for _ in 0..5000 {
                a.tick(DT_CTRL, None);
                b.tick(DT_CTRL, None);
            }
            b.again([0.0; 2]);
            let there = a.xy;
            let ticks = (0..2000).take_while(|_| norm(sub(b.tick(DT_CTRL, None).xy, there)) > 1e-4).count();
            assert!(ticks > 0 && ticks < 1000 && b.a >= a.a && b.a < a.a + 0.1, "{ticks}");
        }
    }

    #[test]
    fn feeling_beats_the_blind_curves() {
        for [ours, spiral, lissajous] in table(12) {
            assert!(ours < spiral && ours < lissajous);
        }
    }

    #[test]
    #[ignore = "heavy"]
    fn search_table() {
        table(200);
    }
}
