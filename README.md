# metal-bridge

MPSGraph operations in Rust that reproduce PyTorch-MPS graphs bit for bit.
The crate uses `objc2-metal-performance-shaders-graph` and `objc2-metal` (0.3)
and has no Objective-C sources, build script or model-specific code. Any port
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
| `DataType` | F32, BF16 (host `u16` bits), I32. |
| `bf16` | Exact widening. Narrowing rounds to nearest, ties to even (`bits + 0x7fff + lsb`), as the existing bridges do. |
| `random::{philox, state}` | PyTorch's Philox4x32-10 counter and its seven-word MPS state tensor. |
| `random::normal_bf16[_f32]` | PyTorch 2.10 MPS `torch.randn(dtype=bfloat16)` for a given (seed, draw index). |
| `random::permutation` | PyTorch 2.10 MPS `randperm`: argsort of uniform Int32 keys. |
| `sys` | Re-exports of the objc2 crates, so callers build extra graphs against the same versions. |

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
native PyTorch 2.10 MPS captures. Apple does not promise the MPSGraph random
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

Feed paths count as part of the graph. `initWithDevice:data:`,
`initWithMTLBuffer:` and `MPSNDArray` feeds are different code paths, so
re-prove identity when a port changes which one it uses.

| # | Bridge | Location | Ops to add here | Validators that must keep their checksums |
|---|---|---|---|---|
| ✓ | `hyperion_rng.m` and Wonder's `topaz_wonder_normal_bf16` | topaz-rs | normal BF16, permutation | kit `probes/hyperion25/validate-rust-*.py`, Objective-C parity (done) |
| 1 | `crates/seedvr2/src/metal.m`, `vae_metal.m` | topaz-rs | `seedvr2_normal`: F32 output, rank > 4 flattened to `[count]`, `NSData` state feed. Then linear, dense, LoRA, precise SiLU, staged attention, power, RMS, RoPE. Then VAE convolution, group norm, linear, attention, SiLU, stddev. | `crates/seedvr2/examples/validate_{rng_seed,block,stack,vae*}.rs`; downstream `topaz-wonder-block-validate`, `topaz-superfocus-validate` |
| 2 | `src/wonder_vae.m` (and what stays in `wonder_metal.m`) | topaz-rs | convolution (cached weights handle), group statistics (graph and manual), numeric, colour pool, `attention_dims` | `topaz-wonder-vae-validate`, `topaz-wonder-frame-validate`, `topaz-wonder-metal-validate`, `topaz-superfocus-validate` |
| 3 | `probes/astra-engine/src/astra_metal.m` | topaz-kit | linear, attention, convolution, norm without the BF16 flag, wavelet blur | `topaz-astra-vae-validate`, `topaz-astra-{unet,trained,symbolic}-validate` |
| 4 | `probes/seedvr2-render/src/vae_transfer.m`, `render.m` | topaz-kit | temporal VAE feed, cached norm statistics (a fork of `vae_metal.m`, so it follows step 1) | seedvr2-render checks |

Step 1 comes first because Wonder, Super Focus and seedvr2-render already
call `crates/seedvr2`. Astra and seedvr2-render live in topaz-kit and switch
there. This crate has no dependency on either repository's model code.
