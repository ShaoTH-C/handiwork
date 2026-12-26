use crate::{
    gear, near,
    solid::{prism, square, staves, Moments, Solid, Touch, P2, STEEL},
    spec::{Bolt, Button, Feature, Fixture, Hole, Piece, Shaft, Spec, Surface},
    thread,
};
use hw_types::Pose;
use serde_json::{json, Value};

const FLOOR: f64 = 0.003;

/// What a fixture adds to the board, everything in the board frame.
pub struct Fitted {
    pub solid: Solid,
    pub frame: Pose,
    pub facts: Value,
    /// centre and half size, for the planner
    pub boxes: Vec<[[f64; 3]; 2]>,
    pub moving: Vec<Moving>,
}

pub struct Moving {
    pub name: String,
    pub pose: Pose,
    pub joint: String,
    pub solid: Solid,
    pub facts: Value,
}

pub fn make(f: &Fixture, top: f64, spec: &Spec) -> Result<Fitted, String> {
    match &f.kind {
        Feature::Hole(h) => hole(h, f, top),
        Feature::Shaft(s) => shaft(s, f, top, spec),
        Feature::Bolt(b) => bolt(b, f, top, spec),
        Feature::Button(b) => Ok(button(b, f, top)),
        Feature::Surface(s) => Ok(surface(s, f.at, top)),
    }
}

fn above(at: P2, z: f64) -> Pose {
    Pose::new([at[0], at[1], z], [1.0, 0.0, 0.0, 0.0])
}

fn hole(h: &Hole, f: &Fixture, top: f64) -> Result<Fitted, String> {
    let (r, half, at) = (h.radius + h.clearance, 0.5 * h.block, f.at);
    if r + h.chamfer > half - 1e-3 || h.chamfer >= h.depth {
        let mm = |x: f64| (1e7 * x).round() / 1e4;
        return Err(format!("{}: no room for a {} mm hole in a {} mm block", f.name, mm(2.0 * r), mm(h.block)));
    }
    let (floor, mouth) = (top + FLOOR, top + FLOOR + h.depth);
    let rim = square(half);
    let mut s = Solid::default();
    s.cuboid(at, [half; 2], [top, floor], Touch::Ground, "black_oxide");
    s.ring(above(at, 0.0), r, &rim, [floor, mouth - h.chamfer], Touch::Mate, "black_oxide");
    if h.chamfer > 0.0 {
        for (a, b) in staves(r, &rim).iter().zip(staves(r + h.chamfer, &rim)) {
            s.hull(prism(a, &b, [mouth - h.chamfer, mouth]), above(at, 0.0), Touch::Mate, "black_oxide");
        }
    }
    s.cuboid(at, [half; 2], [top, mouth], Touch::Guard, "");
    s.mass = Moments::prism(&rim, [top, mouth], STEEL).minus(Moments::cylinder(r, [floor, mouth], STEEL)).at([at[0], at[1], 0.0]);
    Ok(Fitted {
        solid: s,
        frame: above(at, mouth),
        facts: json!({ "seat_depth": h.depth, "opening_radius": r, "surface_half": [half, half] }),
        boxes: vec![[[at[0], at[1], 0.5 * (top + mouth)], [half, half, 0.5 * (mouth - top)]]],
        moving: Vec::new(),
    })
}

const COLLAR: f64 = 0.009;

fn shaft(s: &Shaft, f: &Fixture, top: f64, spec: &Spec) -> Result<Fitted, String> {
    let gear = spec
        .parts
        .iter()
        .find_map(|p| match &p.kind {
            Piece::Gear(g) if near::feature(spec, &p.name, "shaft") == Some(f.name.as_str()) => Some(g),
            _ => None,
        })
        .cloned();
    let (seat, tip) = (top + FLOOR, top + FLOOR + s.height);
    let mut solid = Solid::default();
    solid.cylinder(f.at, COLLAR, [top, seat], Touch::Ground, "black_oxide");
    solid.cylinder(f.at, s.radius, [seat, tip], Touch::Solid, "steel");
    solid.mass =
        Moments::cylinder(COLLAR, [top, seat], STEEL).plus(Moments::cylinder(s.radius, [seat, tip], STEEL)).at([f.at[0], f.at[1], 0.0]);
    let mut boxes = vec![[[f.at[0], f.at[1], 0.5 * (top + tip)], [COLLAR, COLLAR, 0.5 * (tip - top)]]];
    let mut moving = Vec::new();
    let mut face = COLLAR;
    if !s.neighbours.is_empty() {
        let g = gear.ok_or(format!("{}: neighbours need a gear among the parts", f.name))?;
        let spur = gear::Spur { module: g.module, teeth: g.teeth };
        face = spur.root_r();
        let a = spur.distance(&spur, g.backlash);
        for (k, name) in s.neighbours.iter().enumerate() {
            let side = if (f.at[1] >= 0.0) == (k == 0) { 1.0 } else { -1.0 };
            let at = [f.at[0], f.at[1] + side * a];
            solid.cylinder(at, COLLAR, [top, seat], Touch::Show, "black_oxide");
            solid.cylinder(at, s.radius, [seat + g.width, seat + g.width + 0.0008], Touch::Show, "steel");
            boxes.push([[at[0], at[1], 0.5 * (top + seat + g.width)], [spur.tip_r(), spur.tip_r(), 0.5 * (seat + g.width - top)]]);
            moving.push(Moving {
                name: name.clone(),
                pose: above(at, seat),
                joint: "type=\"hinge\" axis=\"0 0 1\" frictionloss=\"0.04\" armature=\"0.0001\" \
                    solreffriction=\"0.001 1\" solimpfriction=\"0.99 0.999 0.0001\""
                    .into(),
                solid: spur.idler(g.width, "steel", STEEL),
                facts: json!({ "name": name, "teeth": g.teeth, "module": g.module }),
            });
        }
    }
    Ok(Fitted {
        solid,
        frame: above(f.at, tip),
        facts: json!({ "seat_depth": s.height, "disc_radius": s.radius, "surface_half": [face, face] }),
        boxes,
        moving,
    })
}

const HEAD: f64 = 0.006;
const PILOT: f64 = 0.002;
const TURNS: usize = 5;

fn bolt(b: &Bolt, f: &Fixture, top: f64, spec: &Spec) -> Result<Fitted, String> {
    let nut = spec
        .parts
        .iter()
        .find_map(|p| match &p.kind {
            Piece::Nut(n) if near::feature(spec, &p.name, "bolt") == Some(f.name.as_str()) => Some(n),
            _ => None,
        })
        .cloned();
    let t = thread::Thread { d: b.d, p: b.pitch };
    let (seat, tip) = (top + HEAD, top + HEAD + b.length);
    let mut local = Solid::default();
    local.cylinder([0.0; 2], t.root_r(), [seat, tip - PILOT], Touch::Show, "steel");
    local.cylinder([0.0; 2], t.root_r(), [tip - PILOT, tip], Touch::Solid, "steel");
    let z = tip - PILOT - t.bolt_start();
    let steps = ((z - seat - t.bolt_start()) / (b.pitch / 8.0)) as usize;
    let more = steps.checked_sub(8 * TURNS).ok_or_else(|| format!("{}: {} mm is too short for {TURNS} turns", f.name, b.length * 1e3))?;
    t.outside(&mut local, z, TURNS, more, "steel");
    let head = crate::solid::polygon(6, 0.75 * b.d, 0.0);
    local.hull(prism(&head, &head, [top, seat]), Pose::IDENTITY, Touch::Ground, "steel");
    local.cylinder([0.0; 2], 0.5 * b.d, [seat, tip], Touch::Guard, "");
    for g in &mut local.geoms {
        g.pose.p[0] += f.at[0];
        g.pose.p[1] += f.at[1];
    }
    local.mass =
        Moments::prism(&head, [top, seat], STEEL).plus(Moments::cylinder(0.92 * 0.5 * b.d, [seat, tip], STEEL)).at([f.at[0], f.at[1], 0.0]);

    let mut facts = json!({ "pilot": PILOT, "disc_radius": t.root_r(), "surface_half": [0.75 * b.d, 0.75 * b.d], "seat_depth": 0.0 });
    if let Some(n) = nut {
        // z and yaw of a nut whose ridge runs midway between two turns of the bolt
        let z0 = z - tip - t.nut_start(n.flank_clearance) + 0.5 * b.pitch;
        let engage = b.pitch - z0;
        facts["helix"] = json!({ "pitch": b.pitch, "z0": z0.rem_euclid(b.pitch) });
        facts["lead_phase"] = json!((-z0 / b.pitch).rem_euclid(1.0) * 2.0 * std::f64::consts::PI);
        facts["engage_depth"] = json!(engage);
        facts["seat_depth"] = json!(engage + b.pitch);
        facts["max_depth"] = json!((TURNS - 1) as f64 * b.pitch + engage);
    }
    Ok(Fitted {
        solid: local,
        frame: above(f.at, tip),
        facts,
        boxes: vec![[[f.at[0], f.at[1], 0.5 * (top + tip)], [0.75 * b.d, 0.75 * b.d, 0.5 * (tip - top)]]],
        moving: Vec::new(),
    })
}

const CAP: f64 = 0.010;

fn button(b: &Button, f: &Fixture, top: f64) -> Fitted {
    let (half, body, cap) = (0.022, top + 0.018, 0.006 + b.travel);
    let mut s = Solid::default();
    s.cuboid(f.at, [half; 2], [top, body], Touch::Ground, "black_oxide");
    s.mass = Moments::prism(&square(half), [top, body], STEEL).at([f.at[0], f.at[1], 0.0]);
    let mut c = Solid::default();
    c.cylinder([0.0; 2], CAP, [0.0, cap], Touch::Solid, "red_cap");
    c.mass = Moments::cylinder(CAP, [0.0, cap], 1400.0);
    // half of the force is preload
    let joint = format!(
        "type=\"slide\" axis=\"0 0 1\" range=\"{} 0\" stiffness=\"{}\" springref=\"{}\" damping=\"2\" armature=\"0.02\" \
         solreflimit=\"0.001 1\" solimplimit=\"0.99 0.999 0.0001\"",
        -b.travel,
        0.5 * b.force / b.travel,
        b.travel
    );
    Fitted {
        solid: s,
        frame: above(f.at, body + cap),
        facts: json!({ "seat_depth": b.travel, "disc_radius": CAP, "surface_half": [CAP, CAP] }),
        boxes: vec![[[f.at[0], f.at[1], 0.5 * (top + body + cap)], [half, half, 0.5 * (body + cap - top)]]],
        moving: vec![Moving { name: "cap".into(), pose: above(f.at, body), joint, solid: c, facts: json!({ "name": "cap" }) }],
    }
}

fn surface(s: &Surface, at: P2, top: f64) -> Fitted {
    let (half, z) = ([0.5 * s.size[0], 0.5 * s.size[1]], top + 0.006);
    let mut solid = Solid::default();
    solid.cuboid(at, half, [top, z], Touch::Ground, "steel");
    let rim = [[half[0], half[1]], [-half[0], half[1]], [-half[0], -half[1]], [half[0], -half[1]]];
    solid.mass = Moments::prism(&rim, [top, z], STEEL).at([at[0], at[1], 0.0]);
    Fitted {
        solid,
        frame: above(at, z),
        facts: json!({ "seat_depth": 0.0, "surface_half": half }),
        boxes: vec![[[at[0], at[1], 0.5 * (top + z)], [half[0], half[1], 0.5 * (z - top)]]],
        moving: Vec::new(),
    }
}
