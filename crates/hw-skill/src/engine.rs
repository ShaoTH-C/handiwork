//! One control tick after the other: tree, skill, controller.

use crate::belief::BeliefView;
use crate::contact::{norm, Contact};
use crate::feel::Feel;
use crate::manifest::{Goal, Job, Manifest, PartKind, Pred};
use crate::plan::{self, Call, Fact};
use crate::search::{Blind, Strategy};
use crate::skill::{
    insert::Insert, mesh::Mesh, pick::Pick, rest::Home, rest::Place, thread::Thread, Ctx, Event, Reason, Shown, Skill, Step, GRIP_FORCE,
    OPEN,
};
use crate::tree::{Exec, Node, Status};
use crate::world::World;
use hw_arm::Arm;
use hw_types::{ArmState, Command, Pcg32, Sense, Setpoint, CMD_LEN, DT_CTRL, SENSE_LEN, TEL_LEN};

const FT_NOISE: [f64; 2] = [0.05, 0.002];
/// after a push from outside the skill goes on this much later
const CALM: f64 = 0.3;
/// how fast a part that is pressed goes on while the skill is paused, m/s
const CREEP: f64 = 1e-3;
/// or when it has been held up for that long
const PATIENCE: f64 = 3.0;
const DEFAULT_BAND: f64 = 5e-3;
const GRIP_TOL: f64 = 2.5e-3;

struct Active {
    call: Call,
    skill: Box<dyn Skill>,
    phase: usize,
    since: f64,
}

/// Everything a running skill touches; the tree is ticked against it.
struct Hands {
    arm: Arm,
    m: Manifest,
    world: World,
    /// place in `Strategy::all`
    search: usize,
    /// for each kind of part
    blind: [[Blind; 2]; 3],
    s: Sense,
    st: ArmState,
    sp: Setpoint,
    grip: [f64; 2],
    look: bool,
    shown: Shown,
    active: Option<Active>,
    /// the call that failed or was left last, to count its attempts
    last: Option<Call>,
    attempts: u32,
    events: Vec<Event>,
    why: String,
    /// time without the pauses
    clock: f64,
}

pub struct Engine {
    h: Hands,
    goals: Vec<Goal>,
    tree: Node,
    rng: Pcg32,
    noise: f64,
    cmd: Command,
    calm: f64,
    held: f64,
    loose: u32,
    look_left: f64,
    fault: bool,
}

impl Hands {
    fn strategy(&self) -> Strategy {
        let kind = self.last.and_then(|c| c.goal()).map_or(PartKind::Peg, |g| self.m.parts[g.part].kind);
        Strategy::all(self.blind[kind as usize])[self.search].1
    }

    fn ctx(&mut self) -> Ctx<'_> {
        Ctx {
            strategy: self.strategy(),
            arm: &mut self.arm,
            m: &self.m,
            w: &mut self.world,
            s: &self.s,
            st: &self.st,
            sp: &mut self.sp,
            grip: &mut self.grip,
            look: &mut self.look,
            shown: &mut self.shown,
            why: &mut self.why,
        }
    }

    fn note(&mut self, kind: &'static str, skill: &'static str, detail: &str) {
        let why = std::mem::take(&mut self.why);
        self.events.push(Event { t: self.s.t, kind, skill, detail: detail.into(), why });
    }

    fn start(&mut self, call: Call) {
        self.attempts = if self.last == Some(call) { self.attempts + 1 } else { 1 };
        self.last = Some(call);
        self.shown = Shown::default();
        let skill: Box<dyn Skill> = match call {
            Call::Home => Box::new(Home::default()),
            Call::Pick(p, g) => Box::new(Pick::new(p, g)),
            Call::Place => Box::new(Place::new()),
            Call::Reach(g) if g.pred == Pred::Threaded => Box::new(Thread::new(&self.ctx(), g)),
            Call::Reach(g) if g.pred == Pred::Meshed => Box::new(Mesh::new(&self.ctx(), g)),
            Call::Reach(g) => Box::new(Insert::new(&self.ctx(), g)),
        };
        self.active = Some(Active { call, skill, phase: usize::MAX, since: self.clock });
        self.why.clear();
        self.note("skill_start", call.name(), "");
    }

    fn end(&mut self, detail: &str) {
        if let Some(a) = self.active.take() {
            self.world.releasing = false;
            self.note("skill_end", a.call.name(), detail);
        }
    }

    fn pause(&mut self, on: bool) {
        let Some(a) = &self.active else { return };
        let (skill, phase) = (a.call.name(), a.skill.phase().1);
        let (name, why) = match (on, self.st.pushed) {
            (true, _) => ("hold", "somebody pushes the arm".into()),
            (_, true) => (phase, format!("pushed for {PATIENCE:.0} s, goes on all the same")),
            _ => (phase, format!("{CALM} s without a push")),
        };
        self.why = why;
        self.note("phase", skill, name);
    }

    fn step(&mut self) -> Status {
        let Some(mut a) = self.active.take() else { return Status::Failure };
        let step = a.skill.tick(&mut self.ctx());
        let (i, name) = a.skill.phase();
        if i != a.phase && !matches!(step, Step::Fail(_)) {
            a.phase = i;
            self.note("phase", a.call.name(), name);
        }
        let call = a.call;
        self.active = Some(a);
        match step {
            Step::Go => {
                self.why.clear();
                Status::Running
            }
            Step::Done => {
                if call != Call::Home {
                    self.end("success");
                    self.last = None;
                }
                Status::Success
            }
            Step::Fail(r) => {
                self.end(r.name());
                self.world.doubt |= !matches!(r, Reason::Jammed | Reason::NoPath);
                Status::Failure
            }
        }
    }
}

impl Exec for Hands {
    fn now(&self) -> f64 {
        self.clock
    }

    fn check(&self, fact: &Fact) -> bool {
        self.world.holds(fact)
    }

    fn run(&mut self, call: &Call) -> Status {
        if self.active.as_ref().is_none_or(|a| a.call != *call) {
            if self.why.is_empty() {
                self.why = format!("{} comes first", call.name());
            }
            self.end("recover");
            self.start(*call);
        }
        self.step()
    }

    fn abort(&mut self, limit: f64) {
        self.why = format!("{limit} s are up");
        self.end(Reason::Timeout.name());
    }
}

impl Engine {
    pub fn new(arm_json: &str, manifest_json: &str, job_json: &str, seed: u64) -> Result<Engine, String> {
        let arm = Arm::from_json(arm_json)?;
        let m = Manifest::from_json(manifest_json)?;
        let world = World::new(&m, DEFAULT_BAND);
        let h = Hands {
            arm,
            world,
            m,
            search: 0,
            blind: [PartKind::Peg, PartKind::Gear, PartKind::Nut].map(Blind::usual),
            s: Sense::default(),
            st: ArmState::default(),
            sp: Setpoint::Hold,
            grip: [OPEN, GRIP_FORCE],
            look: false,
            shown: Shown::default(),
            active: None,
            last: None,
            attempts: 0,
            events: vec![],
            why: String::new(),
            clock: 0.0,
        };
        let mut e = Engine {
            tree: plan::tree(&h.m, &[], false),
            h,
            goals: vec![],
            rng: Pcg32::new(seed),
            noise: 1.0,
            cmd: Command::default(),
            calm: 0.0,
            held: 0.0,
            loose: 0,
            look_left: 0.0,
            fault: false,
        };
        e.set_goals(job_json)?;
        Ok(e)
    }

    pub fn set_goals(&mut self, job_json: &str) -> Result<(), String> {
        let job: Job = serde_json::from_str(job_json).map_err(|e| format!("job: {e}"))?;
        self.goals = self.h.m.goals(&job.goals)?;
        if let Some(name) = &job.options.search {
            let all = Strategy::all(self.h.blind[0]);
            self.h.search = all.iter().position(|s| s.0 == name).ok_or(format!("unknown search {name}"))?;
        }
        if let Some(band) = job.options.camera_error {
            self.set_option("camera_error", band)?;
        }
        if let Some(x) = job.options.ft_noise {
            self.set_option("ft_noise", x)?;
        }
        self.plan();
        Ok(())
    }

    fn plan(&mut self) {
        self.tree = plan::tree(&self.h.m, &self.goals, self.h.strategy() != Strategy::Belief);
    }

    pub fn set_option(&mut self, key: &str, value: f64) -> Result<(), String> {
        let h = &mut self.h;
        let blind = h.blind.as_flattened_mut().iter_mut();
        let fits = |ok: bool, what: &str| if ok { Ok(()) } else { Err(format!("{key} = {value}, but it is {what}")) };
        match key {
            "search" => {
                fits([0.0, 1.0, 2.0].contains(&value), "0, 1 or 2")?;
                h.search = value as usize;
            }
            "search_lean" => {
                fits((0.0..=0.2).contains(&value), "0 to 0.2 rad")?;
                blind.for_each(|b| b.lean = value);
            }
            "search_pitch" => {
                fits((0.0..=0.02).contains(&value), "0 to 0.02 m")?;
                blind.for_each(|b| b.pitch = value);
            }
            "search_speed" => {
                fits((1e-3..=0.2).contains(&value), "0.001 to 0.2 m/s")?;
                blind.for_each(|b| b.speed = value);
            }
            "search_ahead" => {
                fits([0.0, 1.0].contains(&value), "0 or 1")?;
                blind.for_each(|b| b.ahead = value == 1.0);
            }
            "ft_noise" => {
                fits((0.0..=100.0).contains(&value), "0 to 100 times the usual")?;
                self.noise = value;
            }
            "camera_error" => {
                fits((0.0..=0.05).contains(&value), "0 to 0.05 m")?;
                h.world.band = value.max(0.2e-3);
            }
            _ => return Err(format!("unknown option {key}")),
        }
        if key == "search" {
            self.plan();
        }
        Ok(())
    }

    pub fn observe(&mut self, obs: &[f64]) {
        self.h.world.observe(&self.h.m, obs);
    }

    pub fn tick(&mut self, sense: &[f64; SENSE_LEN]) -> [f64; CMD_LEN] {
        if !sense.iter().all(|x| x.is_finite()) {
            return self.stop(&Sense::from_array(sense));
        }
        self.fault = false;
        let h = &mut self.h;
        h.s = Sense::from_array(sense);
        for (i, x) in h.s.ft_raw.iter_mut().enumerate() {
            *x += self.noise * FT_NOISE[i / 3] * self.rng.normal();
        }
        h.world.t = h.s.t;
        self.watch_grip();
        let h = &mut self.h;
        self.calm = if h.st.pushed { CALM } else { self.calm - DT_CTRL };
        let paused = |t: f64| t > 0.0 && t < PATIENCE;
        let before = paused(self.held);
        self.held = if self.calm > 0.0 { self.held + DT_CTRL } else { 0.0 };
        if paused(self.held) != before {
            h.pause(!before);
        }
        if paused(self.held) {
            // hold what was wanted last, without its motion
            match &mut h.sp {
                Setpoint::Hold => {}
                Setpoint::Joint { qd, qdd, .. } => (*qd, *qdd) = ([0.0; 7], [0.0; 7]),
                // on an axis that presses it is the speed limit
                Setpoint::Task(t) => t.twist_ref = t.force_axis.map(|presses| if presses { CREEP } else { 0.0 }),
            }
        } else {
            h.clock += DT_CTRL;
            h.look = false;
            self.tree.tick(h);
            if h.look {
                self.look_left = 0.4;
                h.note("look", h.active.as_ref().map_or("", |a| a.call.name()), "");
            }
        }
        self.look_left -= DT_CTRL;
        let tau;
        (tau, h.st) = h.arm.update(&h.s, &h.sp);
        self.cmd = Command { tau, grip_open: h.grip[0], grip_force: h.grip[1], look: self.look_left > 0.0 };
        self.cmd.to_array()
    }

    /// No skill goes on while a number is missing, the arm brakes and holds its weight.
    fn stop(&mut self, s: &Sense) -> [f64; CMD_LEN] {
        let h = &mut self.h;
        if !self.fault {
            h.end("fault");
            h.note("fault", "", "not a number");
            h.sp = Setpoint::Hold;
        }
        self.fault = true;
        self.cmd.tau = h.arm.update(s, &h.sp).0;
        self.cmd.to_array()
    }

    /// The part is gone when the fingers are not where its width would stop them.
    fn watch_grip(&mut self) {
        let h = &mut self.h;
        let Some(held) = h.world.held.filter(|_| !h.world.releasing) else {
            self.loose = 0;
            return;
        };
        let off = (h.s.grip_open - held.opening).abs() > GRIP_TOL;
        self.loose = if off { self.loose + 1 } else { 0 };
        if self.loose > 30 {
            h.why = format!("fingers at {:.1} mm, the part is {:.1} mm wide", 1e3 * h.s.grip_open, 1e3 * held.opening);
            h.world.held = None;
            h.world.doubt = true;
            h.arm.set_payload(None);
        }
    }

    pub fn telemetry(&self, out: &mut [f64; TEL_LEN]) {
        *out = [0.0; TEL_LEN];
        let h = &self.h;
        let entry = h.active.as_ref().and_then(|a| a.skill.entry());
        let feel = entry.and_then(|e| e.feel.as_ref());
        out[0] = h.s.t;
        out[1] = h.active.as_ref().map_or(-1.0, |a| a.call.id() as f64);
        out[2] = h.active.as_ref().map_or(0.0, |a| a.skill.phase().0 as f64);
        out[3] = f64::from(h.shown.contact as u8);
        let flags = [h.st.pushed, h.st.sigma_min < 0.03, h.st.saturated, self.fault, self.look_left > 0.0];
        out[4] = flags.iter().enumerate().map(|(i, &f)| if f { f64::from(1 << i) } else { 0.0 }).sum();
        out[5..11].copy_from_slice(&h.st.w_ext_c);
        out[11..18].copy_from_slice(&h.st.tool.to_array());
        let wanted = match &h.sp {
            Setpoint::Hold => h.st.tool,
            Setpoint::Joint { q, .. } => h.arm.fk(q),
            Setpoint::Task(t) => t.frame * t.pose_ref * t.tip.inv(),
        };
        out[18..25].copy_from_slice(&wanted.to_array());
        out[25] = h.shown.depth;
        out[26] = h.shown.jam;
        if let Some(f) = feel.filter(|f| f.strategy == Strategy::Belief) {
            let e = f.estimate();
            out[27] = e.sigma;
            out[28..30].copy_from_slice(&e.mean);
            // offset in C, shown along the axes of T
            if let Setpoint::Task(t) = &h.sp {
                let o = h.st.tool.rotate_inv(t.frame.rotate([e.offset[0], e.offset[1], 0.0]));
                out[49..51].copy_from_slice(&o[..2]);
            }
            out[55] = f64::from(f.rolls());
        }
        out[30] = f64::from(h.attempts);
        out[31] = h.active.as_ref().map_or(0.0, |a| h.clock - a.since);
        out[32..39].copy_from_slice(&self.cmd.tau);
        out[39..46].copy_from_slice(&h.st.residual);
        out[46] = h.active.as_ref().and_then(|a| a.call.goal()).map_or(-1.0, |g| g.feature as f64);
        out[47] = h.world.held.map_or(-1.0, |x| h.m.parts[x.part].id as f64);
        if h.shown.contact != Contact::Free || norm(h.shown.lean) > 0.0 {
            out[51..53].copy_from_slice(&h.shown.cop);
            out[53..55].copy_from_slice(&h.shown.lean);
        }
        out[56] = h.shown.path;
        if let Some(e) = entry {
            out[57..64].copy_from_slice(&e.frame.to_array());
        }
        if let Setpoint::Task(t) = &h.sp {
            for i in (0..6).filter(|&i| t.force_axis[i]) {
                out[64 + i] = t.wrench_ref[i];
                out[70] += f64::from(1 << i);
            }
        }
    }

    pub fn belief(&self) -> BeliefView {
        let feel = self.h.active.as_ref().and_then(|a| a.skill.entry()?.feel.as_ref());
        feel.filter(|f| f.strategy == Strategy::Belief).map_or_else(BeliefView::default, Feel::view)
    }

    pub fn tree(&self) -> String {
        self.tree.json()
    }

    pub fn drain_events(&mut self) -> String {
        let all = std::mem::take(&mut self.h.events);
        serde_json::to_string(&all).unwrap_or_default()
    }
}
