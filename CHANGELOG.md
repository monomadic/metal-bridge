# Changelog

All notable changes to this crate are recorded here. The crate is pre-1.0; the
operations it already has do not change (a changed graph is a numerical change),
but names may be tidied and new operations appear as ports need them.

## Unreleased

- Extracted from `monomadic/topaz-rs` (`crates/metal-bridge`) into its own
  repository with full history. No code changes.
- Added `examples/hello_gpu.rs`, a public README, `doc/provenance.md`,
  `CONTRIBUTING.md`, a `LICENSE` file for the Apache-2.0 licence the manifest
  already declared, and CI for macOS and Linux.
- `resident::feed`, `feed_half`, `run` and `run_compiled` reject a slice whose
  length differs from its shape, and feeds that do not match the graph's
  placeholders, instead of letting the graph read past the device buffer. A
  registered empty slice is no longer read through. No graph changes.
- The probe examples build (and exit with a note) off macOS; Linux CI now
  builds every target, and macOS CI runs `cargo doc` with warnings denied.
- Caches are least-recently-used instead of emptying when full: graphs
  (`GraphCache`), compiled executables (2048, now kept with the graph they
  were compiled from) and Metal pipelines (256, compiled outside the cache
  lock). `sinusoidal_bf16` no longer grows the pipeline cache without bound.
- `resident::run`, `prepare` and `run_compiled` handle Float16 placeholders
  from `build::placeholder_half`, feeding them with `feed_half`.
- Added `Executable` (a multi-target graph encoded into a caller's
  `MPSCommandBuffer` over caller-owned buffers) and `compute` (cached
  pipelines from caller source with a chosen math mode, and dispatch into a
  caller's encoder). Additive; no existing graph or kernel changes.

## 0.1.0 (history inside topaz-rs, 2026-11-17 → 2026-12-09)

- Philox RNG matching PyTorch 2.10 MPS (`normal_bf16`, `permutation`,
  `normal_from_state`), proven against captured draws.
- BF16 linear, LoRA merge, SiLU, staged attention, power, RMS norm, RoPE;
  convolution rank 1–3; group norm and moments; 2-D convolution with resident
  weights; chained ops on resident tiles.
- `resident`: device-resident weights, F32 linear / fused attention /
  convolution / group norm, whole-model graph builders, device-resident feeds
  and multi-target runs, compiled executables.
- Builders added last: `subtract`, `divide`, `square_root`, `tanh`, `mean`,
  `pad_zero`, `cast`; note on rank-5 `pad` being wrong on macOS 26.5.
