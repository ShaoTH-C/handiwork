use crate::solid::{Geom, Shape, Solid, Touch};
use hw_types::Pose;
use std::fmt::Write;

// contype / conaffinity, the arm is 1/0 and the table 2/1 in panda.xml.
// hull and guard are coarse outlines for arm and table, the exact pieces only meet other exact pieces.
const CLASSES: &str = r#"
    <default class="hw">
      <geom solref="0.001 1" solimp="0.99 0.999 0.0001" friction="FRICTION 0.005 0.0001" condim="4" group="1"/>
      <default class="hw_ground"><geom contype="2" conaffinity="3"/></default>
      <default class="hw_solid"><geom contype="12" conaffinity="15"/></default>
      <default class="hw_mate"><geom contype="12" conaffinity="12"/></default>
      <default class="hw_ridge"><geom contype="4" conaffinity="4"/></default>
      <default class="hw_ring"><geom contype="8" conaffinity="8"/></default>
      <default class="hw_hull"><geom contype="0" conaffinity="3" group="3" rgba="0 0 0 0"/></default>
      <default class="hw_guard"><geom contype="0" conaffinity="1" group="3" rgba="0 0 0 0"/></default>
      <default class="hw_show"><geom contype="0" conaffinity="0"/></default>
      <site size="0.001" group="4" rgba="0 0 0 0"/>
    </default>
"#;

const MATERIALS: &str = r#"
    <material name="steel" rgba="0.70 0.72 0.75 1" metallic="1" roughness="0.32" specular="0.6" shininess="0.6"/>
    <material name="brass" rgba="0.80 0.62 0.30 1" metallic="1" roughness="0.30" specular="0.6" shininess="0.6"/>
    <material name="black_oxide" rgba="0.17 0.18 0.20 1" metallic="0.8" roughness="0.55" specular="0.4" shininess="0.4"/>
    <material name="anodised" rgba="0.25 0.33 0.43 1" metallic="0.6" roughness="0.60" specular="0.3" shininess="0.3"/>
    <material name="red_cap" rgba="0.74 0.16 0.13 1" metallic="0" roughness="0.45" specular="0.4" shininess="0.4"/>
"#;

fn class(t: Touch) -> &'static str {
    match t {
        Touch::Ground => "hw_ground",
        Touch::Solid => "hw_solid",
        Touch::Mate => "hw_mate",
        Touch::Ridge => "hw_ridge",
        Touch::Ring => "hw_ring",
        Touch::Hull => "hw_hull",
        Touch::Guard => "hw_guard",
        Touch::Show => "hw_show",
    }
}

/// 0.1 nm steps, no trailing zeros
fn num(x: f64) -> String {
    let s = format!("{x:.10}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0" } else { s }.to_string()
}

fn nums(v: &[f64]) -> String {
    v.iter().map(|x| num(*x)).collect::<Vec<_>>().join(" ")
}

fn at(p: &Pose) -> String {
    let mut s = String::new();
    if p.p != [0.0; 3] {
        write!(s, " pos=\"{}\"", nums(&p.p)).unwrap();
    }
    if p.q != Pose::IDENTITY.q {
        write!(s, " quat=\"{}\"", nums(&p.q)).unwrap();
    }
    s
}

#[derive(Default)]
pub struct Text {
    pub asset: String,
    pub world: String,
}

impl Text {
    pub fn geoms(&mut self, name: &str, solid: &Solid) {
        for (k, v) in solid.meshes.iter().enumerate() {
            writeln!(self.asset, "    <mesh name=\"{name}_m{k}\" vertex=\"{}\"/>", nums(&v.concat())).unwrap();
        }
        for (k, g) in solid.geoms.iter().enumerate() {
            self.geom(name, k, g);
        }
    }

    fn geom(&mut self, name: &str, k: usize, g: &Geom) {
        let shape = match &g.shape {
            Shape::Cylinder { r, half } => format!("type=\"cylinder\" size=\"{}\"", nums(&[*r, *half])),
            Shape::Box(h) => format!("type=\"box\" size=\"{}\"", nums(h)),
            Shape::Mesh(m) => format!("type=\"mesh\" mesh=\"{name}_m{m}\""),
        };
        let look = if g.look.is_empty() { String::new() } else { format!(" material=\"{}\"", g.look) };
        writeln!(self.world, "      <geom name=\"{name}_g{k}\" class=\"{}\" {shape}{}{look}/>", class(g.touch), at(&g.pose)).unwrap();
    }

    pub fn open(&mut self, name: &str, pose: &Pose, joint: &str, solid: &Solid) {
        writeln!(self.world, "    <body name=\"{name}\"{}>\n      {joint}", at(pose)).unwrap();
        writeln!(
            self.world,
            "      <inertial pos=\"{}\" mass=\"{}\" fullinertia=\"{}\"/>",
            nums(&solid.mass.com()),
            num(solid.mass.m),
            solid.mass.inertia().map(|x| format!("{x:.6e}")).join(" ")
        )
        .unwrap();
    }

    pub fn site(&mut self, name: &str, pose: &Pose) {
        writeln!(self.world, "      <site name=\"{name}\" class=\"hw\"{}/>", at(pose)).unwrap();
    }

    pub fn close(&mut self) {
        self.world.push_str("    </body>\n");
    }
}

/// Puts the text into the markers.
pub fn splice(world: &str, t: &Text, friction: f64, home: Option<&[f64]>) -> Result<String, String> {
    let mut out = world.to_string();
    for (mark, text) in [
        ("<!--HW:DEFAULT-->", CLASSES.replace("FRICTION", &num(friction)).as_str()),
        ("<!--HW:ASSET-->", &[MATERIALS, &t.asset].concat()),
        ("<!--HW:WORLD-->", &t.world),
        ("<!--HW:SENSOR-->", ""),
    ] {
        if !out.contains(mark) {
            return Err(format!("{mark} is missing in the MJCF"));
        }
        out = out.replacen(mark, text.trim_start_matches('\n'), 1);
    }
    if let Some(qpos) = home {
        let end = out.rfind("</mujoco>").ok_or("no </mujoco> in the MJCF")?;
        out.insert_str(end, &format!("  <keyframe><key name=\"home\" qpos=\"{}\"/></keyframe>\n", nums(qpos)));
    }
    Ok(out)
}
