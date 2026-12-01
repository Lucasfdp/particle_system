//! Build script for the app's own shaders (§ 5): compiles every `.comp` / `.vert` /
//! `.frag` in `shaders/` to SPIR-V with `glslc`, with `shaders/` on the include path so
//! they can `#include "particle.glsl"` (§ 4's struct, written once).
//!
//! Same fallback as the engine's build script (scop § 16, option C): if `glslc` is
//! missing, the committed copies in `shaders/spv/` are used. This file duplicates
//! `engine/build.rs` on purpose for now — sharing it is a § 21 job.

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    // Run this script again whenever anything in shaders/ (including spv/) changes.
    println!("cargo:rerun-if-changed=shaders");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo always sets OUT_DIR"));
    let entries = fs::read_dir("shaders").expect("particle_system/shaders/ should exist");

    for entry in entries {
        let path = entry.expect("readable directory entry").path();
        let is_shader = matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("vert" | "frag" | "comp") // not .glsl: those are only #included
        );
        if !is_shader {
            continue;
        }
        let name = path
            .file_name()
            .expect("a file has a name")
            .to_string_lossy()
            .into_owned();
        let output = out_dir.join(format!("{name}.spv"));
        let committed = Path::new("shaders/spv").join(format!("{name}.spv"));

        match Command::new("glslc")
            .arg(&path)
            .arg("-I")
            .arg("shaders") // #include "particle.glsl"
            .arg("-o")
            .arg(&output)
            .status()
        {
            Ok(status) if status.success() => check_committed(&output, &committed, &name),
            // A real compile error: stop the build. glslc's own message (file:line:
            // error) is shown above this one. A failing build script panics.
            Ok(_) => panic!("glslc failed to compile {}", path.display()),
            Err(e) if e.kind() == ErrorKind::NotFound => use_committed(&committed, &output, &name),
            Err(e) => panic!("could not run glslc: {e}"),
        }
    }
}

/// `glslc` worked: the committed fallback should hold the same bytes.
fn check_committed(fresh: &Path, committed: &Path, name: &str) {
    match (fs::read(fresh), fs::read(committed)) {
        (Ok(a), Ok(b)) if a == b => {}
        (Ok(_), Ok(_)) => println!(
            "cargo:warning=shaders/spv/{name}.spv is stale (shader changed): run `make spv` and commit it"
        ),
        _ => println!(
            "cargo:warning=shaders/spv/{name}.spv is missing: run `make spv` and commit it"
        ),
    }
}

/// No `glslc`: copy the committed SPIR-V instead of compiling.
fn use_committed(committed: &Path, output: &Path, name: &str) {
    if let Err(e) = fs::copy(committed, output) {
        panic!(
            "glslc isn't installed and there's no committed shaders/spv/{name}.spv ({e}). \
             Install glslc (`make deps` tells you how), then run `make spv`."
        );
    }
    println!("cargo:warning=glslc not found: using the committed shaders/spv/{name}.spv");
}
