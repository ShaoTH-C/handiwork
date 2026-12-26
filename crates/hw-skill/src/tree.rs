//! Behaviour tree, ticked from the root every control tick.

use crate::plan::{Call, Fact};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    #[default]
    Idle,
    Running,
    Success,
    Failure,
}

#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Fallback,
    Sequence,
    /// The goals of the job and, last, what to do without any; a failed one rests while the others go on.
    Goals,
    Retry(u32),
    Timeout(f64),
    Condition(Fact),
    Skill(Call),
}

const REST: f64 = 4.0;

#[derive(Clone, Debug)]
pub struct Node {
    id: usize,
    kind: Kind,
    label: String,
    pub status: Status,
    children: Vec<Node>,
    /// failed tries of a retry, child in progress of the goals
    count: usize,
    /// start of a timeout, end of the rest of a failed goal
    at: Option<f64>,
}

pub trait Exec {
    fn now(&self) -> f64;
    fn check(&self, fact: &Fact) -> bool;
    fn run(&mut self, call: &Call) -> Status;
    fn abort(&mut self, limit: f64);
}

#[derive(Serialize)]
struct View<'a> {
    id: usize,
    kind: &'static str,
    label: &'a str,
    status: Status,
    children: Vec<View<'a>>,
}

impl Node {
    pub fn new(kind: Kind, label: impl Into<String>, children: Vec<Node>) -> Node {
        Node { id: 0, kind, label: label.into(), status: Status::Idle, children, count: 0, at: None }
    }

    pub fn number(&mut self, next: &mut usize) {
        self.id = *next;
        *next += 1;
        for c in &mut self.children {
            c.number(next);
        }
    }

    fn reset(&mut self) {
        self.status = Status::Idle;
        self.count = 0;
        self.at = None;
        self.children.iter_mut().for_each(Node::reset);
    }

    pub fn tick(&mut self, ex: &mut dyn Exec) -> Status {
        self.status = match self.kind {
            Kind::Condition(f) if ex.check(&f) => Status::Success,
            Kind::Condition(_) => Status::Failure,
            Kind::Skill(c) => ex.run(&c),
            Kind::Fallback => self.while_status(Status::Failure, ex),
            Kind::Sequence => self.while_status(Status::Success, ex),
            Kind::Goals => self.goals(ex),
            Kind::Retry(n) => self.retry(n as usize, ex),
            Kind::Timeout(limit) => self.timeout(limit, ex),
        };
        self.status
    }

    fn while_status(&mut self, pass: Status, ex: &mut dyn Exec) -> Status {
        for i in 0..self.children.len() {
            let s = self.children[i].tick(ex);
            if s != pass {
                self.children[i + 1..].iter_mut().filter(|c| c.status != Status::Idle).for_each(Node::reset);
                return s;
            }
        }
        pass
    }

    fn retry(&mut self, n: usize, ex: &mut dyn Exec) -> Status {
        match self.children[0].tick(ex) {
            Status::Failure if self.count + 1 < n => {
                self.count += 1;
                self.children[0].reset();
                Status::Running
            }
            Status::Running => Status::Running,
            s => {
                self.count = 0;
                s
            }
        }
    }

    fn timeout(&mut self, limit: f64, ex: &mut dyn Exec) -> Status {
        let start = *self.at.get_or_insert(ex.now());
        let mut s = self.children[0].tick(ex);
        if s == Status::Running && ex.now() - start > limit {
            ex.abort(limit);
            s = Status::Failure;
        }
        if s != Status::Running {
            self.at = None;
        }
        s
    }

    fn goals(&mut self, ex: &mut dyn Exec) -> Status {
        let Some((idle, goals)) = self.children.split_last_mut() else { return Status::Success };
        let first = self.count;
        let mut open = false;
        for k in std::iter::once(first).chain((0..goals.len()).filter(|&k| k != first)) {
            let Some(g) = goals.get_mut(k) else { continue };
            if g.at.is_some_and(|t| ex.now() < t) {
                open = true;
                continue;
            }
            g.at = None;
            match g.tick(ex) {
                Status::Failure => {
                    open = true;
                    g.at = Some(ex.now() + REST);
                }
                Status::Running => {
                    self.count = k;
                    idle.reset();
                    for (_, g) in goals.iter_mut().enumerate().filter(|(i, g)| *i != k && g.at.is_none()) {
                        let done = matches!(g.children.first(), Some(Node { kind: Kind::Condition(f), .. }) if ex.check(f));
                        g.status = if done { Status::Success } else { Status::Idle };
                    }
                    return Status::Running;
                }
                _ => {}
            }
        }
        // what failed stays so until a goal was worked on
        if idle.status != Status::Failure {
            idle.tick(ex);
        }
        if open {
            Status::Failure
        } else {
            Status::Success
        }
    }

    fn view(&self) -> View<'_> {
        let kind = match self.kind {
            Kind::Fallback => "fallback",
            Kind::Sequence | Kind::Goals => "sequence",
            Kind::Retry(_) => "retry",
            Kind::Timeout(_) => "timeout",
            Kind::Condition(_) => "condition",
            Kind::Skill(_) => "skill",
        };
        View { id: self.id, kind, label: &self.label, status: self.status, children: self.children.iter().map(Node::view).collect() }
    }

    pub fn json(&self) -> String {
        serde_json::to_string(&self.view()).unwrap_or_default()
    }
}
