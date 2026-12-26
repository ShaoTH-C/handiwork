use hw_arm::{Admittance, Arm, Impedance, Observer, Tool, Wrist};
use hw_types::{fm, qexp, qmul, v3, Payload, Pcg32, Pose, TaskSetpoint};
use nalgebra::{SMatrix, SVector};

const ARM: &str = include_str!("../../../assets/panda/arm.json");
type V7 = SVector<f64, 7>;
type M67 = SMatrix<f64, 6, 7>;

fn task(frame: Pose, tip: Pose) -> TaskSetpoint {
    let stiffness = [1000.0, 1000.0, 1000.0, 75.0, 75.0, 75.0];
    TaskSetpoint { frame, tip, stiffness, zeta: [1.0; 6], ..TaskSetpoint::default() }
}

fn pressed(mut t: TaskSetpoint, force: f64, speed: f64) -> TaskSetpoint {
    t.force_axis[2] = true;
    t.wrench_ref[2] = force;
    t.twist_ref[2] = speed;
    t
}

fn face(frame: &Pose, tool: &Pose, tip: &Pose, v: f64, stiffness: f64) -> [f64; 6] {
    let deep = -(frame.inv() * *tool * *tip).p[2];
    let f = if deep > 0.0 { (stiffness * deep - 200.0 * v).max(0.0) } else { 0.0 };
    let f = tool.rotate_inv(v3::scale(frame.axis(2), f));
    Pose::new(tip.p, [1.0, 0.0, 0.0, 0.0]).wrench([f[0], f[1], f[2], 0.0, 0.0, 0.0])
}

struct Torques {
    arm: Arm,
    q: [f64; 7],
    qd: [f64; 7],
}

impl Torques {
    fn jacobian(&self) -> M67 {
        let j = self.arm.jacobian(&self.q);
        M67::from_fn(|r, c| j[r][c])
    }

    fn mass(&self) -> SMatrix<f64, 7, 7> {
        let m = self.arm.mass_matrix(&self.q);
        SMatrix::from_fn(|r, c| m[r][c])
    }

    fn twist(&self) -> [f64; 6] {
        (self.jacobian() * V7::from(self.qd)).into()
    }

    fn inertia(&self) -> [[f64; 6]; 6] {
        let j = self.jacobian();
        let l = (j * self.mass().try_inverse().unwrap() * j.transpose()).try_inverse().unwrap();
        std::array::from_fn(|r| std::array::from_fn(|c| l[(r, c)]))
    }

    fn step(&mut self, tau: &V7, dt: f64) {
        let h = V7::from(self.arm.bias(&self.q, &self.qd));
        let a = self.mass().cholesky().unwrap().solve(&(tau - h - V7::from(self.qd)));
        for i in 0..7 {
            self.qd[i] += a[i] * dt;
            self.q[i] += self.qd[i] * dt;
        }
    }
}

#[test]
fn impedance_drives_an_arm_at_500_hz() {
    let arm = Arm::from_json(ARM).unwrap();
    let q = arm.model.home;
    let mut p = Torques { q, qd: [0.0; 7], arm };
    let tip = Pose::from_axis_angle([0.01, 0.0, 0.05], [1.0, 0.0, 0.0], std::f64::consts::PI);
    let start = p.arm.fk(&q) * tip;
    let frame = Pose::new(v3::add(start.p, [0.0, 0.0, -0.01]), start.q);
    let mut law = Impedance::new(2e-3);
    let mut observer = Observer::new(7, 2e-3, 30.0);
    let mut t = task(frame, tip);
    t.pose_ref = Pose::from_rotvec([0.005, -0.004, 0.01], [0.03, 0.0, 0.02]);
    let (mut tau, mut peak, mut force, mut outside) = (V7::zeros(), 0f64, 0.0, [0.0; 6]);
    for n in 0..1500 {
        let tool = p.arm.fk(&p.q);
        let v = p.twist();
        let mut wrench = face(&frame, &tool, &tip, v[2], 1e5);
        wrench[0] += if n > 1200 { 3.0 } else { 0.0 };
        force = (frame.inv() * tool).rotate([wrench[0], wrench[1], wrench[2]])[2];
        peak = peak.max(force);
        let m = p.mass();
        let j = p.jacobian();
        let bias = V7::from(p.arm.bias(&p.q, &p.qd)) + V7::from(p.qd);
        observer.step(m.as_slice(), bias.as_slice(), &p.qd, tau.as_slice());
        outside = observer.wrench(j.transpose().as_slice());
        if n == 600 {
            let at = frame.inv() * tool * tip;
            let off = at.rot_error(&t.pose_ref);
            assert!((0..3).all(|i| (at.p[i] - t.pose_ref.p[i]).abs() < 5e-5 && off[i].abs() < 1e-3), "{at:?}");
            t = pressed(t, 5.0, 0.0);
        }
        let w = law.wrench(&Tool { pose: tool, twist: Some(v), wrench }, &t, &p.inertia());
        tau = j.transpose() * SVector::<f64, 6>::from(w) + bias;
        for _ in 0..8 {
            let tool = p.arm.fk(&p.q);
            let mut w = face(&frame, &tool, &tip, p.twist()[2], 1e5);
            w[0] += if n > 1200 { 3.0 } else { 0.0 };
            let w = Pose { p: [0.0; 3], q: tool.q }.wrench(w);
            let out = p.jacobian().transpose() * SVector::<f64, 6>::from(w);
            p.step(&(tau + out), 2.5e-4);
        }
    }
    assert_eq!(law.softened(), None);
    assert!((force - 5.0).abs() < 0.2 && peak < 25.0, "{force} N, peak {peak} N");
    let tool = p.arm.fk(&p.q);
    let truth = Pose { p: [0.0; 3], q: tool.q }.wrench(face(&frame, &tool, &tip, 0.0, 1e5));
    let side = v3::scale(tool.axis(0), 3.0);
    for i in 0..3 {
        assert!((outside[i] - truth[i] - side[i]).abs() < 0.3, "{outside:?} {truth:?}");
    }
}

/// An arm that takes poses and follows them like a spring with a damper, `lag` seconds behind when nobody leads it.
struct Poses {
    at: Pose,
    v: [f64; 6],
    lag: f64,
    /// N/m and Nm/rad
    k: [f64; 2],
}

impl Poses {
    fn step(&mut self, to: &Pose, lead: &[f64; 6], wrench: &[f64; 6], dt: f64) {
        let e = self.at.rot_error(to);
        let w = Pose { p: [0.0; 3], q: self.at.q }.wrench(*wrench);
        for i in 0..6 {
            let (k, m) = if i < 3 { (self.k[0], 10.0) } else { (self.k[1], 0.3) };
            let e = if i < 3 { to.p[i] - self.at.p[i] } else { e[i - 3] };
            self.v[i] += (k * (e + self.lag * (lead[i] - self.v[i])) + w[i]) / m * dt;
        }
        self.at.p = v3::add(self.at.p, v3::scale([self.v[0], self.v[1], self.v[2]], dt));
        self.at.q = qmul(qexp(v3::scale([self.v[3], self.v[4], self.v[5]], dt)), self.at.q);
    }
}

#[test]
fn admittance_presses_with_an_arm_that_takes_poses() {
    let tip = Pose::from_axis_angle([0.0, 0.0, 0.05], [1.0, 0.0, 0.0], std::f64::consts::PI);
    let frame = Pose::new([0.5, 0.1, 0.02], [1.0, 0.0, 0.0, 0.0]);
    for period in [1e-3, 2e-3, 8e-3] {
        let mut arm = Poses { at: frame * Pose::new([0.0, 0.0, 5e-3], tip.inv().q) * tip.inv(), v: [0.0; 6], lag: 0.2, k: [6000.0, 500.0] };
        let mut law = Admittance::new(period, 20.0, 1.0);
        let mut t = pressed(task(frame, tip), 5.0, 0.01);
        let (mut last, mut worst, mut peak) = (0.0, 0f64, 0f64);
        for n in 0..(3.0 / period) as usize {
            let s = n as f64 * period;
            let (a, w) = (0.05, 7.0);
            if s > 1.0 {
                t.pose_ref = Pose::from_rotvec([0.0; 3], [a * fm::cos(w * s), a * fm::sin(w * s), 0.0]);
                t.twist_ref = [0.0, 0.0, 0.01, -a * w * fm::sin(w * s), a * w * fm::cos(w * s), 0.0];
            }
            let wrench = face(&frame, &arm.at, &tip, arm.v[2], 5e4);
            last = -wrench[2];
            peak = peak.max(last);
            if s > 2.0 {
                let e = (frame.inv() * arm.at * tip).rot_error(&t.pose_ref);
                worst = worst.max((last - 5.0).abs().max(100.0 * v3::norm(e)));
            }
            let to = law.pose(&Tool { pose: arm.at, twist: None, wrench }, &t);
            for _ in 0..(period / 2.5e-4) as usize {
                let wrench = face(&frame, &arm.at, &tip, arm.v[2], 5e4);
                arm.step(&to, &law.twist(), &wrench, 2.5e-4);
            }
        }
        assert!((last - 5.0).abs() < 0.5 && worst < 1.0 && peak < 20.0, "{period}: {last} N, {worst}, peak {peak} N");
    }
}

/// How far from 5 N a servo of 150 rad/s on 10 kg ends up, led by the speed of its reference, and how often it is in the air.
fn stiff(period: f64, damping: Option<f64>) -> (f64, usize) {
    let tip = Pose::from_axis_angle([0.0, 0.0, 0.05], [1.0, 0.0, 0.0], std::f64::consts::PI);
    let frame = Pose::new([0.5, 0.1, 0.02], [1.0, 0.0, 0.0, 0.0]);
    let mut was = frame * Pose::new([0.0, 0.0, 2e-3], tip.inv().q) * tip.inv();
    let mut arm = Poses { at: was, v: [0.0; 6], lag: 2.0 / 150.0, k: [2.25e5, 6750.0] };
    let mut law = Admittance::new(period, 20.0, 1.0);
    law.damping = damping.unwrap_or(law.damping);
    let t = pressed(task(frame, tip), 5.0, 0.012);
    let (mut wrench, mut off, mut air) = ([0.0; 6], 0f64, 0);
    let (n, steps) = ((3.0 / period) as usize, (period / 2.5e-4) as usize);
    for i in 0..n {
        let to = law.pose(&Tool { pose: arm.at, twist: None, wrench }, &t);
        let lead: [f64; 6] = std::array::from_fn(|j| if j < 3 { (to.p[j] - was.p[j]) / period } else { 0.0 });
        wrench = [0.0; 6];
        for s in 1..=steps {
            let f = face(&frame, &arm.at, &tip, arm.v[2], 1e5);
            arm.step(&was.lerp(&to, s as f64 / steps as f64), &lead, &f, 2.5e-4);
            wrench = std::array::from_fn(|j| wrench[j] + f[j] / steps as f64);
        }
        was = to;
        if i > n / 2 {
            off = off.max((wrench[2] + 5.0).abs());
            air += usize::from(wrench[2] == 0.0);
        }
    }
    (off, air)
}

#[test]
fn a_stiff_arm_stays_on_the_face_at_long_periods() {
    for period in [4e-3, 8e-3] {
        let (off, air) = stiff(period, None);
        assert!(off < 1.0 && air == 0, "{period}: {off} N off, {air} periods in the air");
    }
    assert!(stiff(8e-3, Some(0.0)).1 > 0);
}

#[test]
fn wrist_takes_out_what_hangs_on_it() {
    let sensor = Pose::from_axis_angle([0.0, 0.0, -0.16], [0.0, 0.0, 1.0], 0.7);
    let hand = Payload { mass: 0.9, com: [0.0, 0.002, -0.1], inertia: [1e-3, 1.2e-3, 8e-4, 0.0, 0.0, 0.0] };
    let part = Payload { mass: 0.1, com: [0.0, 0.0, 0.02], inertia: [3e-5, 3e-5, 4e-6, 0.0, 0.0, 0.0] };
    let mut g = Pcg32::new(5);
    let offset: [f64; 6] = std::array::from_fn(|i| if i < 3 { g.uniform(-3.0, 3.0) } else { g.uniform(-0.1, 0.1) });
    let mut wrists = [Wrist::new(2e-3, sensor, hand), Wrist::new(2e-3, sensor, hand)];
    let at = |s: f64| {
        let r = [fm::sin(2.0 * s) * 0.3, 0.2 * fm::cos(3.0 * s), 0.4 * fm::sin(s)];
        Pose::from_rotvec([0.1 * fm::sin(4.0 * s), 0.1 * fm::cos(3.0 * s), 0.3], v3::add([3.0, 0.0, 0.0], r))
    };
    let (mut worst, mut still) = (0f64, 0f64);
    for n in 0..1500 {
        let s = f64::from(n) * 2e-3;
        let moving = (s - 0.5).max(0.0);
        let tool = at(moving);
        let outside: [f64; 6] = if s > 1.0 { [1.0, -2.0, -5.0, 0.05, 0.02, -0.01] } else { [0.0; 6] };
        let mut load = sensor.inv().wrench(outside);
        for b in [hand, part] {
            let e = 1e-4;
            let c = |d: f64| at((s - 0.5 + d).max(0.0)).apply(b.com);
            let (l, m, r) = (c(-e), c(0.0), c(e));
            let a: [f64; 3] = std::array::from_fn(|i| (l[i] - 2.0 * m[i] + r[i]) / (e * e));
            let f = tool.rotate_inv([-b.mass * a[0], -b.mass * a[1], -b.mass * (a[2] + 9.81)]);
            let spin = |d: f64| {
                let (p, q) = (at((s - 0.5 + d - e).max(0.0)), at((s - 0.5 + d + e).max(0.0)));
                let w = tool.rotate_inv(v3::scale(p.rot_error(&q), 0.5 / e));
                [b.inertia[0] * w[0], b.inertia[1] * w[1], b.inertia[2] * w[2]]
            };
            let (h, h0, h1) = (spin(0.0), spin(-e), spin(e));
            let w = tool.rotate_inv(v3::scale(at((moving - e).max(0.0)).rot_error(&at(moving + e)), 0.5 / e));
            let turn = v3::add(v3::scale(v3::sub(h1, h0), 0.5 / e), v3::cross(w, h));
            let about = Pose::new(b.com, [1.0, 0.0, 0.0, 0.0]).wrench([f[0], f[1], f[2], -turn[0], -turn[1], -turn[2]]);
            let carried = sensor.inv().wrench(about);
            load = std::array::from_fn(|i| load[i] + carried[i]);
        }
        let raw: [f64; 6] = std::array::from_fn(|i| load[i] + offset[i] + if i < 3 { 0.02 } else { 1e-3 } * g.normal());
        let e = 1e-4;
        let (a, b) = (at((moving - e).max(0.0)), at(moving + e));
        let (v, w) = (v3::scale(v3::sub(b.p, a.p), 0.5 / e), v3::scale(a.rot_error(&b), 0.5 / e));
        for (i, wrist) in wrists.iter_mut().enumerate() {
            if n == 20 {
                wrist.carry(Some(part));
                wrist.tare();
            }
            let felt = wrist.step(&tool, (i > 0).then_some(&[v[0], v[1], v[2], w[0], w[1], w[2]]), &raw);
            assert!(!wrist.taring() || felt == [0.0; 6]);
            let miss = (0..6).map(|i| (felt[i] - outside[i]).abs() / if i < 3 { 1.0 } else { 0.1 }).fold(0.0, f64::max);
            if (80..240).contains(&n) {
                still = still.max(miss);
            }
            if s > 1.05 {
                worst = worst.max(miss);
            }
        }
    }
    assert!(wrists.iter().all(|w| !w.taring()) && still < 0.12 && worst < 0.25, "{still} {worst}");
}

/// What the sensor reads while the hand hangs still.
fn hanging(tool: &Pose, sensor: &Pose, hand: &Payload) -> [f64; 6] {
    let f = tool.rotate_inv([0.0, 0.0, -9.81 * hand.mass]);
    sensor.inv().wrench(Pose::new(hand.com, [1.0, 0.0, 0.0, 0.0]).wrench([f[0], f[1], f[2], 0.0, 0.0, 0.0]))
}

#[test]
fn a_wrist_moved_while_nobody_looked_feels_nothing_of_the_way() {
    let sensor = Pose::from_axis_angle([0.0, 0.0, -0.16], [0.0, 0.0, 1.0], 0.7);
    let hand = Payload { mass: 0.9, com: [0.0, 0.002, -0.1], inertia: [1e-3, 1.2e-3, 8e-4, 0.0, 0.0, 0.0] };
    let here = Pose::from_rotvec([0.4, 0.0, 0.3], [3.0, 0.2, 0.0]);
    for (aside, turned, tare) in [(4e-3, 0.0, false), (0.3, 0.26, false), (0.3, 0.26, true)] {
        let there = here * Pose::from_rotvec([aside, 0.0, 0.0], [0.0, turned, 0.0]);
        let mut wrist = Wrist::new(2e-3, sensor, hand);
        let mut most = 0f64;
        for n in 0..400 {
            if n == 200 && tare {
                wrist.tare();
            }
            let at = if n < 200 { here } else { there };
            let felt = wrist.step(&at, None, &hanging(&at, &sensor, &hand));
            most = felt.iter().fold(most, |a, x| a.max(x.abs()));
        }
        assert!(most < 1e-6, "{aside} m {tare}: {most} N");
    }
}

#[test]
fn a_missing_number_does_not_stay() {
    let (at, hand) = (Pose::from_rotvec([0.4, 0.0, 0.3], [3.0, 0.2, 0.0]), Payload { mass: 0.9, ..Payload::default() });
    let mut wrist = Wrist::new(2e-3, Pose::IDENTITY, hand);
    let mut observer = Observer::new(1, 2e-3, 30.0);
    let mut residual = 0.0;
    wrist.tare();
    for n in 0..600 {
        let (mut tool, mut raw, mut tau) = (at, hanging(&at, &Pose::IDENTITY, &hand), 1.0);
        match n {
            20 => raw[1] = f64::NAN,
            300 => (tool.p[0], tau) = (f64::NAN, f64::NAN),
            _ => {}
        }
        let felt = wrist.step(&tool, None, &raw);
        residual = observer.step(&[1.0], &[0.0], &[0.0], &[tau])[0];
        assert!(felt.iter().all(|x| if n == 20 || n == 300 { x.is_nan() } else { x.abs() < 1e-6 }), "{n}: {felt:?}");
    }
    assert!((residual + 1.0).abs() < 1e-3, "{residual}");
}

/// A tool that floats, `light` kg m^2 about its own axis and 0.05 across, gets a knock of 0.5 rad/s about that axis.
fn knocked(light: f64, turned: f64, period: f64) -> (Impedance, f64, f64) {
    type V3 = SVector<f64, 3>;
    let down = Pose::from_axis_angle([0.5, 0.0, 0.3], [1.0, 0.0, 0.0], std::f64::consts::PI + turned);
    let (mut law, mut at, mut t) = (Impedance::new(period), down, task(Pose::IDENTITY, Pose::IDENTITY));
    t.stiffness = [2000.0, 2000.0, 2000.0, 120.0, 120.0, 120.0];
    t.pose_ref = down;
    let mut w = V3::from(v3::scale(down.axis(2), 0.5));
    for _ in 0..(1.0 / period) as usize {
        let r = SMatrix::<f64, 3, 3>::from_fn(|i, j| at.axis(j)[i]);
        let i = r * SMatrix::from_diagonal(&V3::new(0.05, 0.05, light)) * r.transpose();
        let of = |a: usize, b: usize| if a.min(b) > 2 { i[(a - 3, b - 3)] } else { 4.0 * f64::from(a == b) };
        let inertia = std::array::from_fn(|a| std::array::from_fn(|b| of(a, b)));
        let tool = Tool { pose: at, twist: Some([0.0, 0.0, 0.0, w[0], w[1], w[2]]), wrench: [0.0; 6] };
        let f = law.wrench(&tool, &t, &inertia);
        w += i.try_inverse().unwrap() * V3::new(f[3], f[4], f[5]) * period;
        at.q = qmul(qexp(v3::scale(w.into(), period)), at.q);
        if w.norm() > 20.0 {
            break;
        }
    }
    (law, w.norm(), v3::norm(at.rot_error(&down)))
}

#[test]
fn a_light_wrist_does_not_swing_itself_up() {
    for light in [5e-4, 2e-3, 2e-2] {
        for period in [1e-3, 2e-3, 4e-3] {
            for degrees in [0.0, 10.0, 20.0, 45.0, 70.0] {
                let (law, speed, off) = knocked(light, f64::to_radians(degrees), period);
                assert!(speed < 1e-3 && off < 1e-3, "{light} {period} {degrees}: {speed} rad/s, {off} rad, {:?}", law.softened());
            }
        }
    }
    let (law, ..) = knocked(2e-3, f64::to_radians(20.0), 2e-3);
    assert!(law.softened().is_some_and(|(axis, k)| axis == 5 && k > 40.0 && k < 120.0), "{:?}", law.softened());
    let (law, ..) = knocked(2e-2, f64::to_radians(20.0), 2e-3);
    assert_eq!(law.softened(), None);
}
