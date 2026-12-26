//! What the engine believes about the bench.

use crate::camera::FEATURE_ID;
use crate::contact::V2;
use crate::manifest::{Goal, Manifest};
use crate::plan::Fact;
use hw_types::{v3, Pose};

const MOVED: f64 = 0.7e-3;
/// The camera error may be a new one after this much motion (it is redrawn at 5 mm).
const FORGET: f64 = 3.5e-3;
/// A pose found by touch counts from the first frame this much later.
const SETTLE: f64 = 0.35;

#[derive(Clone, Copy, Debug, Default)]
pub struct Object {
    pub pose: Pose,
    /// largest horizontal error of `pose`, per axis
    pub band: f64,
    pub seen: bool,
    /// goes up when the error of `pose` may have changed
    pub epoch: u32,
    raw: Pose,
    frames: f64,
    travel: f64,
    shift: Option<v3::V3>,
    touched: Option<f64>,
}

impl Object {
    pub fn given(pose: Pose, band: f64) -> Object {
        Object { pose, band, seen: true, epoch: 1, ..Object::default() }
    }

    fn observe(&mut self, now: f64, band: f64, p: Pose) {
        let step = v3::norm(v3::sub(p.p, self.raw.p));
        let first = !self.seen;
        self.seen = true;
        if let Some(t) = self.touched {
            self.raw = p;
            if now - t > SETTLE {
                self.touched = None;
                self.shift = Some(v3::sub(self.pose.p, p.p));
                self.frames = 1.0;
                self.travel = 0.0;
            }
            return;
        }
        if step > MOVED {
            self.travel += step;
            self.frames = 0.0;
        }
        if first || self.travel > FORGET {
            self.shift = None;
            self.travel = 0.0;
            self.band = band;
            self.epoch += 1;
        }
        self.frames = (self.frames + 1.0).min(20.0);
        let was = if self.frames == 1.0 { p.p } else { self.raw.p };
        self.raw = Pose { p: v3::add(was, v3::scale(v3::sub(p.p, was), 1.0 / self.frames)), q: p.q };
        let q = if self.shift.is_some() && step <= MOVED { self.pose.q } else { p.q };
        self.pose = Pose { p: v3::add(self.raw.p, self.shift.unwrap_or_default()), q };
    }

    pub fn found(&mut self, now: f64, pose: Pose, band: f64) {
        self.pose = pose;
        self.band = band;
        self.touched = Some(now);
        self.shift = None;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub part: usize,
    pub tip: Pose,
    /// standard deviations of the tip across the closing axis and along it
    pub sigma: V2,
    /// largest error of the tip along the part axis
    pub axial: f64,
    pub opening: f64,
}

#[derive(Clone, Debug)]
pub struct World {
    pub t: f64,
    pub band: f64,
    pub parts: Vec<Object>,
    pub features: Vec<Object>,
    pub held: Option<Held>,
    pub releasing: bool,
    /// something was not where it should be, look again before the next pick
    pub doubt: bool,
    done: Vec<(Goal, f64)>,
    frames: u32,
}

impl World {
    pub fn new(m: &Manifest, band: f64) -> World {
        World {
            t: 0.0,
            band,
            parts: vec![Object::default(); m.parts.len()],
            features: vec![Object::default(); m.fixtures.len()],
            held: None,
            releasing: false,
            doubt: false,
            done: vec![],
            frames: 0,
        }
    }

    pub fn observe(&mut self, m: &Manifest, rows: &[f64]) {
        for r in rows.as_chunks::<8>().0 {
            let id = r[0] as usize;
            let pose = Pose::from(std::array::from_fn(|i| r[1 + i]));
            if id >= FEATURE_ID {
                if let Some(o) = self.features.get_mut(id - FEATURE_ID) {
                    o.observe(self.t, self.band, pose);
                }
            } else if let Some(k) = m.parts.iter().position(|p| p.id == id) {
                if self.held.is_none_or(|h| h.part != k) {
                    self.parts[k].observe(self.t, self.band, pose);
                }
            }
        }
        self.frames += 1;
        let (parts, features, band, t) = (&self.parts, &self.features, self.band, self.t);
        self.done.retain(|(g, since)| {
            if t - since < 2.0 * SETTLE {
                return true;
            }
            // seated as far as the camera can tell: both raw poses carry their own error
            let rel = features[g.feature].raw.inv() * parts[g.part].raw;
            let side = 2.0 * band + 3e-3;
            rel.p[0].abs() < side && rel.p[1].abs() < side && -rel.p[2] > m.fixtures[g.feature].seat_depth - 5e-3 && rel.axis(2)[2] > 0.99
        });
    }

    pub fn look(&mut self) {
        for o in self.parts.iter_mut().chain(&mut self.features) {
            o.seen = false;
            o.touched = None;
        }
        self.frames = 0;
    }

    pub fn fresh(&self) -> bool {
        self.frames >= 3
    }

    pub fn set_done(&mut self, g: Goal) {
        self.done.retain(|d| d.0 != g);
        self.done.push((g, self.t));
    }

    pub fn holds(&self, f: &Fact) -> bool {
        match f {
            Fact::Done(g) => self.done.iter().any(|d| d.0 == *g),
            Fact::Holding(p) => self.held.is_some_and(|h| h.part == *p),
            Fact::HandFree => self.held.is_none(),
        }
    }
}
