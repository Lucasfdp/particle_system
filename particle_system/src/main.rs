//! particle_system — the app crate (42 subject v4.1). § 1: an empty window on the
//! engine, the particle count from the command line, honest fps in the title.
//! § 5: the particles are created on the GPU, as a sphere or a cube (Tab).
//! § 6: and drawn as points pulled straight from the particle buffer.
//! § 7: a compute pass moves them every frame (the spin, P pauses it), with the
//! engine's barriers handing the buffer from compute to drawing.

mod count;
mod init;
mod particle;
mod spin;

use std::process::ExitCode;

use engine::{
    App, CameraSettings, ComputeId, DispatchSize, Flow, FpsCounter, Frame, Gfx, GpuInfo, Input,
    Key, MouseButton, OrbitCamera, PointsId, PresentPreference, RunError, Shaders, StorageId,
    StorageMemory, WindowConfig, run, run_compute_test, text_size,
};

use count::{Count, commas, parse_count, with_commas};
use init::{SCALE, Shape, create_init, create_test_buffer, next_seed, run_init, run_init_test};
use particle::{PARTICLE_BYTES, buffer_bytes, mib};
use spin::{SPIN_SPEED, Spin};

const DEFAULT_COUNT: u32 = 1_000_000;
/// Invocations per workgroup for the particle shaders (§ 2). A starting guess:
/// a multiple of every subgroup size, within what desktop GPUs allow. § 13 measures
/// the best value and § 16 checks it against the GPU's limits.
const LOCAL_SIZE: u32 = 256;
const BACKGROUND: [f32; 4] = [0.02, 0.02, 0.04, 1.0];
const ZERO_MESSAGE: &str = "Well..... This is what you asked for";
/// § 5: how many points `--init-test` checks per shape (a test buffer, not particles).
const INIT_TEST_POINTS: u32 = 100_000;
/// § 6: the points shaders (`shaders/points.*`), compiled by `build.rs`.
const POINTS_SHADERS: Shaders<'static> = Shaders {
    vertex: include_bytes!(concat!(env!("OUT_DIR"), "/points.vert.spv")),
    fragment: include_bytes!(concat!(env!("OUT_DIR"), "/points.frag.spv")),
};

const USAGE: &str = "\
usage: particle_system [count] [--vsync] [--compute-test | --init-test]
  count    how many particles (default 1,000,000), e.g.
           1000000  1_000_000  500k  3m  1.5m  1e6  2^20  pi  42  lots  max
  --vsync  cap fps at the screen's refresh rate (default: uncapped)
  --compute-test  run the GPU compute self-test on [count] values, print the result, exit
  --init-test     check the init shader's sphere and cube on a test buffer, exit
keys: Tab = switch sphere / cube, R = new random cloud, P = pause the spin, Esc = quit
mouse: drag = turn around the cloud, wheel = zoom, C = reset the camera";

/// What the program runs: the particle system, or one of the self-tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Particles,
    /// § 3: fill `count` values on the GPU and check them.
    ComputeTest,
    /// § 5: check the init shader's clouds on a test buffer.
    InitTest,
}

/// What was asked for on the command line.
struct Options {
    count: Count,
    present: PresentPreference,
    mode: Mode,
}

/// Reads the arguments (without the program name). `Err` holds the message to print.
fn parse_args(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut count = None;
    let mut present = PresentPreference::Uncapped;
    let mut mode = Mode::Particles;
    for arg in args {
        match arg.as_str() {
            "--vsync" => present = PresentPreference::Vsync,
            "--compute-test" | "--init-test" if mode != Mode::Particles => {
                return Err("choose one test at a time".to_string());
            }
            "--compute-test" => mode = Mode::ComputeTest,
            "--init-test" => mode = Mode::InitTest,
            "-h" | "--help" => return Err(String::new()),
            _ if count.is_some() => return Err(format!("unexpected argument '{arg}'")),
            _ => count = Some(parse_count(&arg)?),
        }
    }
    let count = count.unwrap_or(Count {
        value: DEFAULT_COUNT,
        note: None,
    });
    Ok(Options {
        count,
        present,
        mode,
    })
}

struct Particles {
    count: u32,
    /// § 4: the particle buffer, in GPU memory only. `None` for a count of 0 (a
    /// 0-byte buffer is invalid) and before `setup`.
    buffer: Option<StorageId>,
    /// § 6: draws the particles as points, pulling from `buffer`.
    points: Option<PointsId>,
    camera: OrbitCamera,
    /// § 7: the per-frame compute pass, and this frame's turn (0 while paused).
    spin: Option<Spin>,
    spin_angle: f32,
    paused: bool,
    /// § 5: the init pipeline, bound to `buffer`. `None` for a count of 0.
    init: Option<ComputeId>,
    shape: Shape,
    seed: u32,
    /// Particles, or a self-test that runs in `setup` and quits on the first frame.
    mode: Mode,
    /// Set by a failed self-test, so `main` can exit with an error code.
    failed: std::rc::Rc<std::cell::Cell<bool>>,
    fps: FpsCounter,
    /// The latest title, rebuilt when the fps counter gives a reading (twice a second).
    title: String,
}

impl Particles {
    fn new(count: u32) -> Self {
        Particles {
            count,
            buffer: None,
            points: None,
            camera: OrbitCamera::new(CameraSettings::default()),
            spin: None,
            spin_angle: 0.0,
            paused: false,
            init: None,
            shape: Shape::Sphere,
            seed: clock_seed(),
            mode: Mode::Particles,
            failed: Default::default(),
            fps: FpsCounter::new(0.5),
            title: format!("particle_system — {} particles", with_commas(count)),
        }
    }
}

impl Particles {
    /// § 3 checkpoint: fill a test buffer on the GPU and check every value.
    fn run_compute_test(&self, gfx: &mut Gfx<'_>) -> Result<(), RunError> {
        if self.count == 0 {
            println!("compute test: 0 values — nothing to test");
            return Ok(());
        }
        let test = run_compute_test(gfx, self.count, LOCAL_SIZE)?;
        match test.first_wrong {
            None => println!(
                "compute test: OK ({} values, {} workgroups of {LOCAL_SIZE})",
                with_commas(test.count),
                with_commas(test.dispatch.workgroups)
            ),
            Some((index, found)) => {
                println!(
                    "compute test: FAILED at value {} (found {found}, expected {})",
                    with_commas(index),
                    u64::from(index) * 2
                );
                self.failed.set(true);
            }
        }
        Ok(())
    }
}

impl Particles {
    /// § 5 checkpoint: the init shader on a test buffer, both shapes, checked.
    fn run_init_test(&self, gfx: &mut Gfx<'_>) -> Result<(), RunError> {
        let init = create_init(gfx, LOCAL_SIZE)?;
        let test_buffer = create_test_buffer(gfx, INIT_TEST_POINTS)?;
        for shape in [Shape::Sphere, Shape::Cube] {
            let check = run_init_test(gfx, init, test_buffer, INIT_TEST_POINTS, LOCAL_SIZE, shape)?;
            println!(
                "init test {:<6} {}: {} points, {} outside, centre ({:+.4}, {:+.4}, {:+.4}), \
                 inner half {:.2} % (even spread: 12.50 %), {} with unwritten fields",
                shape.name(),
                if check.ok() { "OK    " } else { "FAILED" },
                with_commas(check.points as u32),
                check.outside,
                check.mean[0],
                check.mean[1],
                check.mean[2],
                check.inner_share * 100.0,
                check.unwritten
            );
            if !check.ok() {
                self.failed.set(true);
            }
        }
        Ok(())
    }

    /// § 5: (re)builds every particle on the GPU as `self.shape`, with `self.seed`.
    fn initialise(&self, gfx: &mut Gfx<'_>) -> Result<(), RunError> {
        if let Some(init) = self.init {
            run_init(gfx, init, self.count, LOCAL_SIZE, self.shape, self.seed)?;
        }
        Ok(())
    }

    fn title_prefix(&self) -> String {
        format!(
            "particle_system — {} particles — {}",
            with_commas(self.count),
            self.shape.name()
        )
    }
}

impl App for Particles {
    fn setup(&mut self, gfx: &mut Gfx<'_>) -> Result<(), RunError> {
        // Nothing to create yet: the particle buffer arrives in § 4 — and never for a
        // count of 0. § 2: describe the GPU's compute side and the dispatch we'll need.
        for line in compute_report(&gfx.info(), self.count) {
            println!("{line}");
        }
        match self.mode {
            Mode::ComputeTest => return self.run_compute_test(gfx),
            Mode::InitTest => return self.run_init_test(gfx),
            Mode::Particles => {}
        }
        self.buffer = create_particle_buffer(gfx, self.count)?;
        if let Some(buffer) = self.buffer {
            // § 5: the only writer of particles — on the GPU, from each id alone.
            let init = create_init(gfx, LOCAL_SIZE)?;
            gfx.bind_storage(init, &[buffer])?;
            self.init = Some(init);
            self.initialise(gfx)?;
            // § 6: drawing reads the same buffer, pulled by gl_VertexIndex.
            self.points = Some(gfx.create_points(POINTS_SHADERS, &[buffer])?);
            // § 7: and a compute pass that moves them every frame.
            self.spin = Some(Spin::new(gfx, buffer, self.count, LOCAL_SIZE)?);
            println!(
                "init: {} as a {}",
                with_commas(self.count),
                self.shape.name()
            );
        }
        self.title = self.title_prefix();
        Ok(())
    }

    fn update(&mut self, input: &Input, dt: f32, gfx: &mut Gfx<'_>) -> Flow {
        if input.pressed(Key::Escape) || self.mode != Mode::Particles {
            return Flow::Exit;
        }
        // § 5: Tab switches shape, R rolls a new cloud of the same shape. Both re-run
        // the init shader with a new seed (one stalled frame — fine for a key press).
        let switch = input.pressed(Key::Tab);
        if switch || input.pressed(Key::R) {
            if switch {
                self.shape = self.shape.other();
            }
            self.seed = next_seed(self.seed);
            if let Err(e) = self.initialise(gfx) {
                eprintln!("particle_system: re-initialisation failed: {e}");
                return Flow::Exit;
            }
            println!("init: {}", self.shape.name());
            self.title = self.title_prefix();
        }
        // § 7: this frame's turn, from the time the frame took (smooth at any fps).
        if input.pressed(Key::P) {
            self.paused = !self.paused;
        }
        self.spin_angle = if self.paused { 0.0 } else { SPIN_SPEED * dt };
        // § 6: the orbit camera (scop § 20): drag to turn, wheel to zoom, C to reset.
        if input.mouse_held(MouseButton::Left) {
            let (dx, dy) = input.mouse_delta();
            self.camera.drag(dx, dy);
        }
        self.camera.zoom(input.scroll());
        if input.pressed(Key::C) {
            self.camera.reset();
        }
        if let Some(reading) = self.fps.tick(dt) {
            self.title = format!(
                "{} — {:.0} fps ({:.2} ms)",
                self.title_prefix(),
                reading.fps,
                reading.frame_ms
            );
        }
        Flow::Continue
    }

    fn draw(&self, frame: &mut Frame) {
        frame.clear(BACKGROUND);
        frame.set_title(self.title.clone());
        // § 6: frame the cloud (radius SCALE) and draw every particle as a point.
        let framing = self.camera.framing(SCALE);
        let view = self.camera.view(framing.distance);
        frame.set_camera(self.camera.projection(frame.aspect(), framing) * view);
        frame.set_camera_position(self.camera.eye(framing.distance));
        // § 7: compute first (the engine runs it before any drawing and places the
        // barriers), then the draw that reads what it wrote.
        if let Some(spin) = &self.spin
            && self.spin_angle != 0.0
        {
            spin.dispatch(frame, self.spin_angle);
        }
        if let Some(points) = self.points {
            frame.draw_points(points, self.count);
        }
        if self.count == 0 {
            // Centred; 1–3 pixels per font texel depending on the window's width.
            let (width, height) = frame.size();
            let scale = (width / 900.0).clamp(1.0, 3.0).round();
            let (text_w, text_h) = text_size(ZERO_MESSAGE, scale);
            let position = ((width - text_w) / 2.0, (height - text_h) / 2.0);
            frame.draw_text(ZERO_MESSAGE, position, scale, [0.85, 0.85, 0.9]);
        }
    }
}

/// § 4: checks `count` particles fit this GPU, then creates their buffer in GPU
/// memory — never RAM: no staging, no mapping, nothing written by the CPU.
/// Nothing at all for a count of 0.
fn create_particle_buffer(gfx: &mut Gfx<'_>, count: u32) -> Result<Option<StorageId>, RunError> {
    if count == 0 {
        return Ok(None);
    }
    let info = gfx.info();
    let bytes = buffer_bytes(
        count,
        info.max_storage_buffer_range,
        info.max_memory_allocation_size,
    )
    .map_err(|too_big| {
        RunError::app(format!(
            "{} particles need {} MiB, but this GPU's {} is {} MiB (at most {} particles)",
            with_commas(count),
            mib(too_big.bytes),
            too_big.which,
            mib(too_big.limit),
            commas(too_big.max_count())
        ))
    })?;
    let buffer = gfx.create_storage(bytes, StorageMemory::Gpu)?;
    println!(
        "particles: {} × {PARTICLE_BYTES} B = {} MiB in GPU memory (limit {} MiB per buffer)",
        with_commas(count),
        mib(bytes),
        mib(info
            .max_storage_buffer_range
            .min(info.max_memory_allocation_size))
    );
    Ok(Some(buffer))
}

/// § 2: the GPU, its compute limits, and how `count` particles split into
/// workgroups of `LOCAL_SIZE` — plus a warning for anything that wouldn't fit.
fn compute_report(info: &GpuInfo, count: u32) -> Vec<String> {
    let (major, minor, patch) = info.vulkan_version;
    let [size_x, size_y, size_z] = info.max_workgroup_size;
    let mut lines = vec![
        format!(
            "GPU: {} (Vulkan {major}.{minor}.{patch}), queue family {} (graphics + present + compute), {}",
            info.name, info.queue_family, info.present_mode
        ),
        format!(
            "compute: workgroups of up to {} invocations ({size_x} × {size_y} × {size_z} per axis), \
             up to {} per axis per dispatch, {} KB shared memory, subgroup {}",
            info.max_workgroup_invocations,
            with_commas(info.max_workgroup_count[0]),
            info.max_shared_memory / 1024,
            info.subgroup_size
        ),
    ];

    if count == 0 {
        lines.push("dispatch: 0 particles — nothing to dispatch".to_string());
        return lines;
    }
    let d = DispatchSize::for_items(count, LOCAL_SIZE);
    lines.push(format!(
        "dispatch: {} particles at local size {LOCAL_SIZE} → {} workgroups, {} invocations, {} idle",
        with_commas(count),
        with_commas(d.workgroups),
        commas(d.invocations),
        with_commas(d.idle)
    ));

    if LOCAL_SIZE > info.max_workgroup_invocations || LOCAL_SIZE > size_x {
        lines.push(format!(
            "warning: local size {LOCAL_SIZE} is over this GPU's limit (§ 16 will pick one that fits)"
        ));
    }
    if info.subgroup_size > 0 && !LOCAL_SIZE.is_multiple_of(info.subgroup_size) {
        lines.push(format!(
            "warning: local size {LOCAL_SIZE} isn't a multiple of the subgroup size {} (wasted lanes)",
            info.subgroup_size
        ));
    }
    if d.workgroups > info.max_workgroup_count[0] {
        lines.push(format!(
            "warning: {} workgroups is over the {} allowed in one direction (needs a 2D dispatch)",
            with_commas(d.workgroups),
            with_commas(info.max_workgroup_count[0])
        ));
    }
    lines
}

/// A different starting seed each run (the clock's nanoseconds; no crate needed).
fn clock_seed() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos())
}

fn main() -> ExitCode {
    let options = match parse_args(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            if !message.is_empty() {
                eprintln!("particle_system: {message}");
            }
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(note) = &options.count.note {
        println!("{note}");
    }

    let config = WindowConfig {
        title: "particle_system".to_string(),
        width: 1280,
        height: 800,
        present: options.present,
    };
    let mut app = Particles::new(options.count.value);
    app.mode = options.mode;
    let failed = app.failed.clone();
    match run(config, app) {
        Ok(()) if failed.get() => ExitCode::FAILURE,
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("particle_system: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> impl Iterator<Item = String> {
        list.iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .into_iter()
    }

    #[test]
    fn defaults() {
        let options = parse_args(args(&[])).unwrap();
        assert_eq!(options.count.value, DEFAULT_COUNT);
        assert_eq!(options.present, PresentPreference::Uncapped);
    }

    #[test]
    fn count_and_vsync_in_any_order() {
        let options = parse_args(args(&["--vsync", "3m"])).unwrap();
        assert_eq!(options.count.value, 3_000_000);
        assert_eq!(options.present, PresentPreference::Vsync);
    }

    #[test]
    fn two_counts_or_junk_are_errors() {
        assert!(parse_args(args(&["1m", "2m"])).is_err());
        assert!(parse_args(args(&["lots of them"])).is_err());
    }

    #[test]
    fn test_flags() {
        let options = parse_args(args(&["--compute-test", "1000"])).unwrap();
        assert_eq!(options.mode, Mode::ComputeTest);
        assert_eq!(options.count.value, 1000);
        assert_eq!(
            parse_args(args(&["--init-test"])).unwrap().mode,
            Mode::InitTest
        );
        assert_eq!(parse_args(args(&[])).unwrap().mode, Mode::Particles);
        assert!(parse_args(args(&["--init-test", "--compute-test"])).is_err());
    }
}
