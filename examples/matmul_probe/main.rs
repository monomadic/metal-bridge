//! See `probe.rs`. MPSGraph is macOS-only, so elsewhere this example builds
//! and exits with a note instead of running.

#[cfg(target_os = "macos")]
mod probe;

#[cfg(target_os = "macos")]
fn main() {
    probe::main();
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("matmul_probe needs macOS (MPSGraph); nothing ran.");
}
