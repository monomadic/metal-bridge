# metal-bridge

**Run neural networks on Apple GPUs from Rust, producing the same bits as PyTorch-MPS.**

`metal-bridge` is a small Rust crate that drives Apple's [MPSGraph](https://developer.apple.com/documentation/metalperformanceshadersgraph)
and Metal compute kernels through the [`objc2`](https://github.com/madsmtm/objc2) bindings.
It exists for one job: porting a PyTorch model to a standalone Rust binary on macOS
and being able to **prove** the port is numerically identical — not "close", identical,
byte for byte.

- No Objective-C sources, no build script, no Python, no model-specific code.
- Every GPU operation documents the exact MPSGraph calls it makes.
- Graphs, kernels and feed paths are chosen to match what PyTorch's MPS backend emits.
- PyTorch's Philox RNG is reimplemented, so seeds give the same noise tensors.
- Builds on every platform; GPU calls return `Error::Unsupported` off macOS, so a
  cross-platform project can depend on it unconditionally. Items that expose Apple
  types (`Context`, `sys`, `ops::chain`, `resident::run`/`build`/`feed` and the
  like) exist only on macOS, so code that names them needs `#[cfg(target_os = "macos")]`.

It has carried several real diffusion models (a 32-block DiT, temporal VAEs, UNets,
transformer encoders) from PyTorch to Rust with validator checksums that did not change.

## Who this is for

You have a PyTorch model that runs on `mps`, you want it in a Rust binary with no Python
runtime, and you need to know the port is right. `metal-bridge` gives you the primitives
(matmul, attention, convolution, norms, activations, RoPE, FFT, padding, casts, RNG) and
the graph-assembly layer to build whole models, with a methodology for proving parity
at each stage.

If you want a general-purpose tensor library with autograd and a CUDA backend, look at
[candle](https://github.com/huggingface/candle) or [burn](https://github.com/tracel-ai/burn)
instead. If you want bit-parity with PyTorch on Apple silicon, you are in the right place.

## Quick start

```toml
[dependencies]
metal-bridge = { git = "https://github.com/monomadic/metal-bridge" }
```

```rust
use metal_bridge::resident;

// y = x @ wᵀ + b
let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3]
let w = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0]; // [2, 3]
let b = [10.0f32, 20.0];
let mut y = [0.0f32; 4];                   // [2, 2]
resident::linear(&x, &w, &b, (2, 2, 3), &mut y)?;
assert_eq!(y, [11.0, 22.0, 14.0, 25.0]);
```

```sh
cargo run --example hello_gpu      # the above, plus the same thing as a hand-built graph
cargo test                         # shape checks + Philox KAT everywhere; GPU tests on macOS
```

Requirements: macOS 14+ for BF16 random ops, macOS 15+ for fused attention,
Rust 1.88+. Nothing to install beyond Xcode's command-line tools.

## Why the graphs must match exactly

PyTorch's MPS backend lowers each tensor op to MPSGraph. A Rust port gets the same
output bits only when it builds the *same* graph: the same ops, data types, casts,
staging and feeds. Similar-looking ops change the result: fused SDPA does not match
staged attention, hardware `rsqrt` does not match `sqrt` then reciprocal, `x*x` does
not match `pow`, and a cached graph can diverge from one built per call because its
intermediates stay resident.

So every operation here documents the exact MPSGraph calls it makes. Changing an
operation counts as a numerical change, and every consumer must re-prove bit-identity
afterwards. The flip side is that once a stage matches, it stays matched.

## How a port goes

1. **Capture references.** Hook the PyTorch model and dump each stage's input/output
   tensors (and the seed/draw index for any noise) to disk.
2. **Build the stage in Rust** from `metal-bridge` ops, or as one graph with the
   `resident::build` helpers.
3. **Compare bytes.** Feed the captured input, compare the output to the captured
   reference with `==`, not a tolerance.
4. **Move to the next stage.** When something doesn't match, it is one of a short list
   of known traps (op choice, dtype staging, feed path, caching, fast-math). Fix, re-prove.
5. **Record the checksum** with the OS build. Apple does not promise MPSGraph's
   numerics or random stream are stable across releases.

## Contents

| Item | What it is |
|---|---|
| `Context::shared()` | System Metal device and one command queue, created once per process. |
| `GraphCache`, `CachedGraph` | Graphs keyed by an op-and-shape string, built on first use and run with `runWithMTLCommandQueue:feeds:targetTensors:targetOperations:`. A per-graph mutex serialises each run. At capacity the least recently used graph is evicted. |
| `CachedGraph::{build, run_targets}` | An uncached graph for ops whose reference built one per call; a run that targets a subset of outputs (MPSGraph compiles one executable per target set). |
| `Executable`, `Binding` | A graph compiled for several targets (`compileWithDevice:feeds:targetTensors:…`) that encodes into a caller's `MPSCommandBuffer` over buffers the caller owns (`initWithMTLBuffer:shape:dataType:`, `encodeToCommandBuffer:inputsArray:resultsArray:…`). Feeds in the caller's order; nothing is committed. |
| `compute::{Kernels, dispatch, MathMode, Grid}`, `compute::{buffer, upload, write, read}` | Pipelines from caller source compiled with default options, fast math off, or `MTLMathModeSafe` + precise functions, cached per process; `dispatch` binds buffers and `setBytes` and encodes a 1-D or 2-D grid into the caller's encoder. Shared buffers filled and read with bounds checks. |
| `tensor_data_from_bytes`, `read_bytes` | Host bytes ↔ `MPSGraphTensorData` through an `MPSNDArray` (`writeBytes`/`readBytes`, contiguous). |
| `tensor_data_from_buffer`, `tensor_data_from_nsdata` | The other two feed paths: a shared `MTLBuffer` filled in place, and a copied `NSData`. Feed paths are part of the graph for parity purposes. |
| `DataType` | F32, BF16 (host `u16` bits), I32. |
| `bf16`, `f16` | Exact widening; narrowing rounds to nearest, ties to even, as PyTorch does. |
| `random::{philox, state}` | PyTorch's Philox4x32-10 counter and its seven-word MPS state tensor. |
| `random::normal_bf16[_f32]` | PyTorch 2.10 MPS `torch.randn(dtype=bfloat16)` for a given (seed, draw index). |
| `random::normal_from_state` | Normal F32 or BF16 draws for an explicit seven-word state, rank 0–4. |
| `random::permutation` | PyTorch 2.10 MPS `randperm`: argsort of uniform Int32 keys. |
| `ops::{Bf16Linear, linear_bf16, linear_f32}` | `x @ wᵀ + b` with resident BF16 weights, or F32 data feeds. |
| `ops::lora_merge_bf16` | `bf16(base + (up @ down) * scale)` in F32. |
| `ops::silu_bf16` | BF16 → F32 `x * sigmoid(x)` → BF16 graph. |
| `ops::attention_bf16` | Staged multi-head attention: BF16 scores, F32 scale and softmax, BF16 output. Not fused SDPA. |
| `ops::attention_single_head` | PyTorch's one-head math SDPA graph in F32 (with the `1e-20` score bias) or BF16. |
| `ops::convolution`, `ops::{Conv2d, Conv2dInput}` | Rank 1–3 convolution with bias, explicit symmetric padding, F32 or BF16; 2-D variant with device-resident weights. |
| `ops::group_norm_f32`, `ops::rms_norm_f32`, `ops::moments` | Normalisation statistics computed the way PyTorch stages them (never `rsqrt`). |
| `ops::avg_pool2d` | Average pool when the output divides the input exactly. |
| `ops::chain`, `ops::tile_chain` | Chains of ops on device-resident BF16 tiles for tiled image models. |
| `kernel::{powr_abs_bf16, powr_abs}` | `powr(abs(x), e)` with a runtime exponent (a literal square folds to `x*x`). |
| `kernel::{silu_precise, exp_half_precise}` | `precise::exp` variants with contraction off. |
| `kernel::sinusoidal_bf16` | Timestep embedding: sine for the first half, cosine after, rounded to BF16 in-kernel. |
| `kernel::rope_interleaved` | Rotary embedding on interleaved pairs with `precise::cos/sin`. |
| `kernel::wavelet_blur` | One à-trous level of a clamped 3×3 binomial blur per plane. |
| `resident::{register, unregister}` | Host F32 slices kept on the device, uploaded once, matched by address and length. |
| `resident::{linear, attention, convolution, group_norm}` | F32 graphs on shared-buffer feeds, cached per shape: `x @ wᵀ + b`; fused SDPA; convolution with bias; in-graph group norm. |
| `resident::build` | Sub-graph builders for whole-model graphs: `placeholder[_half]`, `linear`, `attention`, `convolution`, `convolution_transpose`, `group_norm`, `silu`, `relu`, `sigmoid`, `tanh`, `add`, `subtract`, `multiply`, `divide`, `square_root`, `mean`, `scalar`, `broadcast`, `reshape`, `transpose`, `concat`, `stack`, `slice`, `pad_zero`, `pad_reflect`, `cast`, `real_fft`, `inverse_real_fft`. |
| `resident::{run, feed, feed_half, run_targets, run_targets_core}` | Run whole-model graphs; device-resident feeds and multi-target runs that keep intermediates on the GPU between graph segments. |
| `resident::{prepare, run_compiled}` | Compile a whole-model graph once to a specialised `MPSGraphExecutable` and run it with inputs in feed order. |
| `profile` | Opt-in wall-time accounting for the feed, run and read steps. |
| `sys` | Re-exports of the objc2 crates, so callers build extra graphs against the same versions. |

Kernels compile with `fastMathEnabled = NO`. Each op's doc comment lists its exact
graph calls, feed path and threadgroup width — `cargo doc --open` is the full reference.

## Parity traps (the short list)

Things that have each cost a day at least once:

- **Fused vs staged.** MPSGraph's fused SDPA ≠ PyTorch's `softmax(q·kᵀ/√d)·v` staged in BF16/F32. Pick whichever the reference used.
- **`rsqrt`.** PyTorch's MPS norms do `sqrt` then divide. Hardware `rsqrt` rounds differently.
- **`pow(x, 2)` vs `x*x`.** A literal exponent folds to multiplication in Metal; a runtime exponent does not. Match the reference.
- **Caching.** A graph that the reference built per call must stay uncached here; resident intermediates change rounding on large tiles.
- **Feed path.** `initWithDevice:data:`, `initWithMTLBuffer:` and `MPSNDArray` feeds are different code paths. Re-prove when switching.
- **Fast math.** Off, everywhere, always. `#pragma clang fp contract(off)` in kernels that mix multiply and add.
- **Five-dimensional `pad`.** MPSGraph (macOS 26.5) returns wrong values on rank-5 constant padding; `concat` a zero block instead.
- **OS builds.** Record the macOS build with every checksum. The random stream in particular is not guaranteed stable.

## Validation

`cargo test` runs shape validation, the Philox known-answer vector and BF16/F16
rounding on every platform, and GPU determinism, caching, thread-agreement and
builder tests on macOS. Two tests compare against bit patterns recorded on one
specific GPU and OS build (`powr` rounding, BF16 reduction order) and run only
with `METAL_BRIDGE_PARITY_HOST=1`, because other hardware rounds differently and
that is not a bug in either — it is the reason this crate records OS builds.

`cargo run --example normal_reference -- <dir> <seed> <d0,d1,..> <draws>` compares
`random::normal_bf16` against captured PyTorch draws stored as `<dir>/noise-<i>.f32`.

The crate's own history: it replaced four Objective-C bridges inside a private
media-inference project one at a time. Each replacement was proven against the
Objective-C export on the same inputs, committed as a byte-comparison test, and
then checked against every downstream model validator — hundreds of runs across
several models — with no checksum changes. See [`doc/provenance.md`](doc/provenance.md).

## Platform notes

| Target | What you get |
|---|---|
| macOS 15+, Apple silicon | Everything. |
| macOS 14 | Everything except fused attention (`resident::attention`, `build::attention`). |
| macOS 13 and earlier | Not tested; BF16 random ops return `Error::OsTooOld`. |
| Linux, Windows | Compiles; pure helpers (`bf16`, `f16`, `random::philox`, shape checks) work; GPU calls return `Error::Unsupported`. The `*_probe` examples are macOS-only. |

Intel Macs should work but are not tested.

## Status

Used in production for the author's own model ports. The API is stable in the sense
that existing operations don't change (they can't, without breaking parity), but new
operations are added as ports need them and some names may be tidied before a
crates.io release. Pin a commit if that matters to you.

## Contributing

Issues and PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). The one hard rule:
a change to an existing operation's graph is a numerical change and needs a parity
proof, not just passing tests.

## License

Apache-2.0. See [LICENSE](LICENSE).
