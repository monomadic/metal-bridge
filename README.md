# metal-bridge

MPSGraph operations in Rust that reproduce PyTorch-MPS graphs bit for bit.
The crate uses `objc2-metal-performance-shaders-graph` and `objc2-metal` (0.3)
and has no Objective-C sources, build script or model-specific code. Where
PyTorch's arithmetic has no MPSGraph equivalent, it compiles small Metal
kernels from source at run time. Any port
of a PyTorch model that runs on MPS can use it.

## Why the graphs must match exactly

PyTorch's MPS backend lowers each tensor op to MPSGraph. A Rust port gets the
same output bits only when it builds the same graph: the same ops, data types,
casts, staging and feeds. Similar-looking ops can change the result. For
example, fused SDPA does not match staged attention, hardware `rsqrt` does not
match `sqrt` then reciprocal, and `x*x` does not match `pow`. So every operation
here documents the exact MPSGraph calls it makes. Changing an operation counts
as a numerical change, and every consumer must re-prove bit-identity
afterwards.

## Contents

| Item | What it is |
|---|---|
| `Context::shared()` | System Metal device and one command queue, created once per process. |
| `GraphCache`, `CachedGraph` | Graphs keyed by an op-and-shape string, built on first use and run with `runWithMTLCommandQueue:feeds:targetTensors:targetOperations:`. A per-graph mutex serialises each run. The cache empties itself at capacity. |
| `tensor_data_from_bytes`, `read_bytes` | Host bytes ↔ `MPSGraphTensorData` through an `MPSNDArray` (`writeBytes`/`readBytes`, contiguous). |
| `tensor_data_from_buffer`, `tensor_data_from_nsdata` | The other two feed paths: a shared `MTLBuffer` filled in place (`initWithMTLBuffer:shape:dataType:`), and a copied `NSData` (`initWithDevice:data:shape:dataType:`). |
| `CachedGraph::{build, run_targets}` | An uncached graph for ops whose reference built one per call; a run that targets a subset of outputs (MPSGraph compiles one executable per target set). |
| `DataType` | F32, BF16 (host `u16` bits), I32. |
| `bf16` | Exact widening. Narrowing rounds to nearest, ties to even (`bits + 0x7fff + lsb`), as the existing bridges do. |
| `random::{philox, state}` | PyTorch's Philox4x32-10 counter and its seven-word MPS state tensor. |
| `random::normal_bf16[_f32]` | PyTorch 2.10 MPS `torch.randn(dtype=bfloat16)` for a given (seed, draw index). |
| `random::normal_from_state` | Normal F32 or BF16 draws for an explicit seven-word state, `NSData` state feed, rank 0–4 (callers flatten more axes to `[count]`). |
| `random::permutation` | PyTorch 2.10 MPS `randperm`: argsort of uniform Int32 keys. |
| `ops::{Bf16Linear, linear_bf16}` | BF16 `x @ wᵀ + b` with resident buffer-fed weights; cached graph. |
| `ops::linear_f32` | F32 `x @ wᵀ + b`, data feeds. |
| `ops::lora_merge_bf16` | `bf16(base + (up @ down) * scale)` in F32. |
| `ops::silu_bf16` | BF16 → F32 `x * sigmoid(x)` → BF16 graph. |
| `ops::attention_bf16` | Staged multi-head attention `[1, heads, tokens, dim]`: BF16 scores, F32 scale and softmax, BF16 output; softmax also targeted. Not fused SDPA. |
| `ops::attention_single_head` | PyTorch's one-head math SDPA graph in F32 (with the `1e-20` score bias) or BF16. |
| `ops::convolution` | Rank 1–3 convolution with bias, explicit symmetric padding, F32 or BF16. |
| `ops::group_norm_f32` | Group mean and variance as separate graph runs, affine on the host with every step rounded. |
| `ops::rms_norm_f32` | `powr` squares, graph mean over the last axis, then host sqrt and reciprocal (never `rsqrt`). |
| `kernel::{powr_abs_bf16, powr_abs}` | `powr(abs(x), e)` with a runtime exponent (a literal square folds to `x*x`), optionally rounded to BF16 in the kernel. |
| `kernel::{silu_precise, exp_half_precise}` | `x / (1 + exp(-x))` and `exp(0.5x)` with `precise::exp`, contraction off. |
| `ops::{Conv2d, Conv2dInput}` | 2-D convolution with buffer-fed weights kept on the device (BF16 or F32); cached graph. |
| `ops::moments` | Mean and variance over given axes from one cached run targeting both, buffer feed, F32 or BF16. |
| `resident::{register, unregister}` | Host F32 slices kept on the device: uploaded once with `newBufferWithBytes:`, matched by address and length. |
| `resident::{linear, attention, convolution, group_norm}` | F32 graphs on shared-buffer feeds, cached per shape (2048), runs serialised under one lock and written through `runWithMTLCommandQueue:feeds:targetOperations:resultsDictionary:`: `x @ wᵀ + b`; fused SDPA (`value_width == width`); convolution with bias; in-graph group norm (mean, variance, `sqrt`, divide), optionally across the batch. |
| `resident::{run, build}` | Whole-model graphs on the same cache, feed path and lock, assembled from the sub-graph builders the ops above use (Astra's GPU-resident encoder). |
| `resident::{feed, run_targets}` | Device-resident feeds and multi-target runs that return device tensor data, for graphs split into segments whose values cross without a host copy (Astra's segmented UNet). |
| `resident::{prepare, run_compiled}` | Whole-model graphs compiled once per key to a specialised `MPSGraphExecutable` (waiting for compilation, outside the run lock) and run with inputs in feed order (Astra's decoder). |
| `ops::avg_pool2d` | Average pool of one plane when the output divides the input exactly (PyTorch's adaptive pool then reduces to this). |
| `kernel::sinusoidal_bf16` | `scale * exp(log_base * x / divisor)` → sine for the first `half` elements, cosine after, rounded to BF16 in the kernel (a timestep embedding). |
| `kernel::wavelet_blur` | One à-trous level of a clamped 3×3 binomial blur per plane (a wavelet colour fix). |
| `kernel::rope_interleaved` | Rotary embedding on interleaved pairs with `precise::cos/sin`, contraction off; trailing values pass through. |
| `sys` | Re-exports of the objc2 crates, so callers build extra graphs against the same versions. |

Kernels compile with `fastMathEnabled = NO`. Each op's doc comment lists its
exact graph calls, feed path and threadgroup width.

On non-macOS targets the crate still builds. The pure helpers work there and
GPU calls return `Error::Unsupported`. BF16 random ops need macOS 14.

## Validation

`cargo test -p metal-bridge` checks shape validation, the Philox known-answer
vector, BF16 rounding, and GPU determinism, caching and thread agreement.

To compare against captured PyTorch draws, run the example on a directory of
`noise-<i>.f32` files:

```sh
cargo run -p metal-bridge --example normal_reference -- <dir> 32 3,40,40,16 2
```

[`doc/metal-bridge-rng-validation.json`](../../doc/metal-bridge-rng-validation.json)
records the first consumer's proof. Before the Objective-C source was removed,
the crate matched it byte for byte: 252 normal cases, 96 permutation cases and
5 Wonder noise shapes. After the switch, the production crate also matched
native PyTorch 2.10 MPS captures.
[`doc/metal-bridge-seedvr2-validation.json`](../../doc/metal-bridge-seedvr2-validation.json)
records the second: every `crates/seedvr2` export matched its replacement on
synthetic inputs before the switch, and every seedvr2, Wonder and Super Focus
validator is byte-identical to the Objective-C build after it.
[`doc/metal-bridge-astra-validation.json`](../../doc/metal-bridge-astra-validation.json)
records topaz-kit's Astra engine: every `astra_metal.m` export, the
GPU-resident decoder included, matched its replacement bit for bit, and 18
validator runs (both decoder modes) are byte-identical after the switch.
[`doc/metal-bridge-astra-unet-validation.json`](../../doc/metal-bridge-astra-unet-validation.json)
records the second Astra round, after the Objective-C had grown a segmented
GPU UNet, a GPU encoder and a compiled float32/float16 decoder: each matched
its replacement bit for bit, and 47 validator runs are byte-identical after the
switch, again after float16 became the decoder default. Apple does not promise the MPSGraph random
stream is stable across OS releases, so record the OS build with every
checksum.

## Migration order

Each bridge moves only when its existing validators pass with **unchanged
checksums**, on a host that meets the inference host policy. Use the same steps
as the RNG move:

1. Add the op to this crate, built from the same MPSGraph calls.
2. Add a temporary test that calls the old Objective-C export and the new op
   on the same inputs and compares the bytes.
3. Commit that proof.
4. Switch the callers.
5. Rerun the model validators.
6. Delete the `.m` code in a separate commit.

Caching counts too. Keep a graph uncached when the bridge it replaces built
it per call: caching seedvr2's LoRA-merge graph kept its large intermediates
resident, and Super Focus's 1440×1440 decode then diverged in 3 of 15 runs
until it was built per call again. Read a cached graph's results while
holding it.

Feed paths count as part of the graph. `initWithDevice:data:`,
`initWithMTLBuffer:` and `MPSNDArray` feeds are different code paths, so
re-prove identity when a port changes which one it uses.

| # | Bridge | Location | Ops to add here | Validators that must keep their checksums |
|---|---|---|---|---|
| ✓ | `hyperion_rng.m` and Wonder's `topaz_wonder_normal_bf16` | topaz-rs | normal BF16, permutation | kit `probes/hyperion25/validate-rust-*.py`, Objective-C parity (done) |
| ✓ | `crates/seedvr2/src/metal.m`, `vae_metal.m` | topaz-rs | state-fed normal; linear, dense, LoRA, SiLU, staged attention, power, RMS, RoPE; VAE convolution, group norm, linear, attention, SiLU, stddev (done; `src/compat.rs` keeps five C exports for seedvr2-render) | `crates/seedvr2/examples/validate_{rng_seed,block,stack,vae*}.rs`; downstream Wonder and Super Focus validators |
| ✓ | `src/wonder_metal.m`, `src/wonder_vae.m` | topaz-rs | convolution (cached weights handle), group statistics (graph and manual), time embedding, colour pool; attention reuses `attention_bf16` (done; no shims needed) | `topaz-wonder-vae-validate`, `topaz-wonder-frame-validate`, `topaz-wonder-metal-validate`, `topaz-superfocus-validate` |
| ✓ | `probes/astra-engine/src/astra_metal.m` | topaz-kit | `resident`: linear, fused attention, convolution, in-graph group norm, whole-decoder and whole-encoder graphs, segmented UNet (`feed`, `run_targets`), compiled decoder (`prepare`, `run_compiled`); `kernel::wavelet_blur` (done; cached graphs as before) | `topaz-astra-{vae,stage,render,trained,symbolic}-validate`, GPU, each `ASTRA_HOST_*` stage, float16 default and `ASTRA_DECODE_F32` |
| 4 | `probes/seedvr2-render/src/vae_transfer.m`, `render.m` | topaz-kit | temporal VAE feed, cached norm statistics (a fork of seedvr2's former `vae_metal.m`) | seedvr2-render checks |

The seedvr2 step came first because Wonder, Super Focus and seedvr2-render
call `crates/seedvr2`. topaz-rs now has no Objective-C sources. Astra and seedvr2-render live in topaz-kit and switch
there; Astra has switched, so seedvr2-render is the last bridge. This crate has no dependency on either repository's model code.
