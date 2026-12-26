use hw_types::{fm, v3, Pose};

const BLEND: f64 = 0.03;
const SPACING: f64 = 0.005;

pub fn length(a: &Pose, b: &Pose) -> f64 {
    v3::norm(v3::sub(b.p, a.p)).max(0.2 * v3::norm(a.rot_error(b)))
}

/// A straight leg (angle 0) or a circular arc from `from`, leaving along `dir` and turning towards `side`.
struct Piece {
    from: [f64; 3],
    dir: [f64; 3],
    side: [f64; 3],
    len: f64,
    angle: f64,
    turning: bool,
}

impl Piece {
    fn at(&self, s: f64) -> [f64; 3] {
        if self.angle == 0.0 {
            return v3::add(self.from, v3::scale(self.dir, s * self.len));
        }
        let (sin, cos) = fm::sin_cos(s * self.angle);
        let r = self.len / self.angle;
        v3::add(self.from, v3::add(v3::scale(self.dir, r * sin), v3::scale(self.side, r * (1.0 - cos))))
    }
}

/// Without `a`, straight if there is no `plane`.
pub fn poses(a: &Pose, b: &Pose, plane: Option<f64>) -> Vec<Pose> {
    let mut corners = vec![a.p];
    let mut across = 0;
    if let Some(plane) = plane {
        let top = plane.max(b.p[2]);
        if a.p[2] < top - 1e-6 {
            corners.push([a.p[0], a.p[1], top]);
            across = 1;
        }
        if top - b.p[2] > 1e-6 {
            corners.push([b.p[0], b.p[1], top]);
        }
    }
    corners.push(b.p);

    let legs: Vec<([f64; 3], f64)> = corners
        .windows(2)
        .map(|w| {
            let d = v3::sub(w[1], w[0]);
            (v3::unit(d), v3::norm(d))
        })
        .collect();
    let mut pieces = vec![];
    let mut cut = 0.0;
    for (i, &(dir, len)) in legs.iter().enumerate() {
        let turning = i == across;
        let from = v3::add(corners[i], v3::scale(dir, cut));
        let mut arc = None;
        let mut next = 0.0;
        if let Some(&(out, after)) = legs.get(i + 1) {
            let cos = v3::dot(dir, out);
            let angle = fm::acos(cos.clamp(-1.0, 1.0));
            if angle > 1e-3 && angle < 3.0 {
                let half = fm::tan(0.5 * angle);
                next = (BLEND * half).min(0.5 * len.min(after));
                let side = v3::unit(v3::sub(out, v3::scale(dir, cos)));
                let from = v3::add(corners[i], v3::scale(dir, len - next));
                let len = next / half * angle;
                arc = (len > 0.0).then_some(Piece { from, dir, side, len, angle, turning: turning || i + 1 == across });
            }
        }
        pieces.push(Piece { from, dir, side: [0.0; 3], len: (len - cut - next).max(0.0), angle: 0.0, turning });
        pieces.extend(arc);
        cut = next;
    }

    let turn = v3::norm(a.rot_error(b));
    let way: f64 = pieces.iter().filter(|p| p.turning).map(|p| p.len).sum();
    let mut done = 0.0;
    let mut out = vec![];
    for (i, p) in pieces.iter().enumerate() {
        let share = match p.turning {
            true if way > 1e-6 => p.len / way,
            true if pieces[..i].iter().all(|q| !q.turning) => 1.0,
            _ => 0.0,
        };
        let n = (p.len.max(0.3 * turn * share) / SPACING).ceil() as usize;
        for k in 1..=n {
            let s = k as f64 / n as f64;
            let f = (done + s * share).min(1.0);
            let f = f * f * (3.0 - 2.0 * f);
            out.push(Pose { p: p.at(s), ..a.lerp(b, f) });
        }
        done += share;
    }
    if out.is_empty() {
        out.push(*b);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_steps_and_right_ends() {
        let a = Pose::from_axis_angle([0.4, -0.2, 0.05], [1.0, 0.0, 0.0], 3.0);
        for (x, y, z, angle) in [(0.6, 0.1, 0.1, 2.0), (0.4, -0.2, 0.05, 1.0), (0.41, -0.2, 0.02, 3.0), (0.5, 0.2, 0.4, 2.5)] {
            let b = Pose::from_axis_angle([x, y, z], [0.9, 0.3, 0.1], angle);
            for plane in [None, Some(0.25), Some(0.4)] {
                let w = poses(&a, &b, plane);
                let mut last = a;
                for p in &w {
                    assert!(v3::norm(v3::sub(p.p, last.p)) < 0.0051 && v3::norm(last.rot_error(p)) < 0.03);
                    last = *p;
                }
                assert!(v3::norm(v3::sub(last.p, b.p)) < 1e-12 && v3::norm(last.rot_error(&b)) < 1e-9);
                let top = w.iter().map(|p| p.p[2]).fold(0.0, f64::max);
                assert!(plane.is_none_or(|h| (top - h.max(z)).abs() < 1e-9), "{top} {plane:?}");
            }
        }
    }
}
