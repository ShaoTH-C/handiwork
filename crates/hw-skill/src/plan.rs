//! From goals to a tree: a goal is checked first, then its skill, whose needs are goals again.

use crate::manifest::{Goal, Manifest, Pred};
use crate::tree::{Kind, Node};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fact {
    Done(Goal),
    Holding(usize),
    HandFree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Home,
    /// the part, and the goal it is wanted for
    Pick(usize, Goal),
    Place,
    Reach(Goal),
}

impl Call {
    pub fn id(&self) -> usize {
        match self {
            Call::Home => 0,
            Call::Pick(..) => 1,
            Call::Place => 2,
            Call::Reach(g) => match g.pred {
                Pred::Inserted => 3,
                Pred::Meshed => 4,
                Pred::Threaded => 5,
                Pred::At => 2,
            },
        }
    }

    pub fn name(&self) -> &'static str {
        ["move", "pick", "place", "insert", "mesh", "thread"][self.id()]
    }

    /// what it is good for in the end
    pub fn goal(&self) -> Option<Goal> {
        match self {
            Call::Reach(g) | Call::Pick(_, g) => Some(*g),
            _ => None,
        }
    }

    fn requires(&self) -> Option<Fact> {
        match self {
            Call::Home | Call::Place => None,
            Call::Pick(..) => Some(Fact::HandFree),
            Call::Reach(g) => Some(Fact::Holding(g.part)),
        }
    }

    /// Tries, and seconds for one of them. A curve without ears needs its time.
    fn patience(&self, blind: bool) -> (u32, f64) {
        match self.id() {
            3..=5 if blind => (3, 120.0),
            1 | 3 => (3, 25.0),
            4 => (3, 40.0),
            5 => (3, 60.0),
            _ => (2, 25.0),
        }
    }
}

const DEPTH: u32 = 6;

fn skill(m: &Manifest, call: Call, blind: bool, depth: u32) -> Node {
    let (tries, limit) = call.patience(blind);
    let run = Node::new(Kind::Skill(call), call.name(), vec![]);
    let timed = Node::new(Kind::Timeout(limit), format!("{limit:.0} s"), vec![run]);
    let act = Node::new(Kind::Retry(tries), format!("{tries} tries"), vec![timed]);
    match call.requires() {
        Some(need) if depth < DEPTH => Node::new(Kind::Sequence, "", vec![achieve(m, need, call.goal(), blind, depth + 1), act]),
        _ => act,
    }
}

fn achieve(m: &Manifest, fact: Fact, goal: Option<Goal>, blind: bool, depth: u32) -> Node {
    let part = |i: usize| m.parts.get(i).map_or("", |p| p.name.as_str());
    let (label, call) = match (fact, goal) {
        (Fact::Done(g), _) => {
            let verb = format!("{:?}", g.pred).to_lowercase();
            (format!("{} {verb} {}", part(g.part), m.fixtures[g.feature].name), Call::Reach(g))
        }
        (Fact::Holding(p), Some(g)) => (format!("holding {}", part(p)), Call::Pick(p, g)),
        _ => ("hand free".into(), Call::Place),
    };
    let check = Node::new(Kind::Condition(fact), label.clone(), vec![]);
    Node::new(Kind::Fallback, label, vec![check, skill(m, call, blind, depth)])
}

/// `blind`: the search follows a curve.
pub fn tree(m: &Manifest, goals: &[Goal], blind: bool) -> Node {
    let mut all: Vec<Node> = goals.iter().map(|&g| achieve(m, Fact::Done(g), None, blind, 0)).collect();
    all.push(Node::new(Kind::Skill(Call::Home), "rest", vec![]));
    let mut root = Node::new(Kind::Goals, "job", all);
    root.number(&mut 0);
    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{Exec, Status};
    use hw_types::Pcg32;
    use serde_json::Value;

    const DT: f64 = 0.05;

    /// A bench on which every call takes some seconds and some fail.
    struct Script {
        t: f64,
        luck: Pcg32,
        failing: f64,
        out_of_reach: Option<usize>,
        done: Vec<Goal>,
        held: Option<usize>,
        busy: Option<(Call, f64)>,
        calls: Vec<Call>,
    }

    impl Exec for Script {
        fn now(&self) -> f64 {
            self.t
        }

        fn check(&self, f: &Fact) -> bool {
            match f {
                Fact::Done(g) => self.done.contains(g),
                Fact::Holding(p) => self.held == Some(*p),
                Fact::HandFree => self.held.is_none(),
            }
        }

        fn run(&mut self, call: &Call) -> Status {
            if *call == Call::Home {
                self.busy = None;
                return Status::Success;
            }
            if self.busy.is_none_or(|b| b.0 != *call) {
                self.calls.push(*call);
                self.busy = Some((*call, self.t + self.luck.uniform(0.5, 6.0)));
            }
            if self.busy.is_some_and(|b| self.t < b.1) {
                return Status::Running;
            }
            self.busy = None;
            let fails = self.luck.uniform(0.0, 1.0) < self.failing;
            match *call {
                Call::Pick(p, _) => {
                    assert_eq!(self.held, None, "picks with a full hand");
                    if fails || self.out_of_reach == Some(p) {
                        return Status::Failure;
                    }
                    self.held = Some(p);
                }
                Call::Reach(g) => {
                    assert_eq!(self.held, Some(g.part), "has nothing to put there");
                    if fails {
                        // now and then the part is lost on the way
                        self.held = self.held.filter(|_| self.luck.uniform(0.0, 1.0) < 0.5);
                        return Status::Failure;
                    }
                    self.held = None;
                    self.done.push(g);
                }
                _ => self.held = None,
            }
            Status::Success
        }

        fn abort(&mut self, _: f64) {
            self.busy = None;
        }
    }

    fn bench(seed: u64, failing: f64) -> (Manifest, Vec<Goal>, Script) {
        let job: Value = serde_json::from_str(include_str!("../../../jobs/board.json")).unwrap();
        let mut spec = job["scene"].clone();
        spec["goals"] = job["goals"].clone();
        let scene = hw_scene::build(&spec.to_string(), include_str!("../../../assets/panda/panda.xml")).unwrap();
        let m = Manifest::from_json(&scene.manifest_json).unwrap();
        let goals = m.goals(&m.goals).unwrap();
        let script =
            Script { t: 0.0, luck: Pcg32::new(seed), failing, out_of_reach: None, done: vec![], held: None, busy: None, calls: vec![] };
        (m, goals, script)
    }

    fn play(root: &mut Node, s: &mut Script, seconds: f64) -> Status {
        let end = s.t + seconds;
        while s.t < end {
            s.t += DT;
            if root.tick(s) == Status::Success {
                return Status::Success;
            }
        }
        root.status
    }

    #[test]
    fn every_set_of_goals_is_reached_in_spite_of_failures() {
        for seed in 0..64 {
            let (m, all, mut s) = bench(seed, 0.35);
            let mut goals: Vec<Goal> = all.iter().enumerate().filter(|(i, _)| seed >> i & 1 == 1).map(|(_, g)| *g).collect();
            let first = seed as usize / 16 % goals.len().max(1);
            goals.rotate_left(first);
            let mut root = tree(&m, &goals, false);
            assert_eq!(play(&mut root, &mut s, 2000.0), Status::Success, "seed {seed}");
            assert!(goals.iter().all(|g| s.done.contains(g)) && s.done.len() == goals.len() && s.held.is_none());
        }
    }

    #[test]
    fn a_goal_that_was_undone_is_reached_again() {
        let (m, goals, mut s) = bench(3, 0.0);
        let mut root = tree(&m, &goals, false);
        assert_eq!(play(&mut root, &mut s, 200.0), Status::Success);
        s.calls.clear();
        assert_eq!(play(&mut root, &mut s, 1.0), Status::Success);
        assert!(s.calls.is_empty());
        s.done.retain(|g| *g != goals[1]);
        s.t += DT;
        assert_eq!(root.tick(&mut s), Status::Running);
        assert_eq!(play(&mut root, &mut s, 200.0), Status::Success);
        assert_eq!(s.calls, [Call::Pick(goals[1].part, goals[1]), Call::Reach(goals[1])]);
    }

    #[test]
    fn the_others_go_on_when_a_part_can_not_be_reached() {
        let (m, goals, mut s) = bench(5, 0.0);
        s.out_of_reach = Some(goals[0].part);
        let mut root = tree(&m, &goals, false);
        assert_eq!(play(&mut root, &mut s, 300.0), root.status);
        assert_ne!(root.status, Status::Success);
        assert_eq!(s.done, goals[1..]);
        s.out_of_reach = None;
        assert_eq!(play(&mut root, &mut s, 100.0), Status::Success);
    }
}
