//! scene SPEC.json panda.xml OUT.xml OUT.json

use std::fs::{read_to_string, write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let out = hw_scene::build(&read_to_string(&a[1])?, &read_to_string(&a[2])?)?;
    write(&a[3], out.mjcf)?;
    write(&a[4], out.manifest_json)?;
    Ok(())
}
