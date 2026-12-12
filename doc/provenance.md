# Provenance

`metal-bridge` was extracted from a private Rust media-inference project
(`monomadic/topaz-rs`) in December 2026, with its full history. This page
preserves the validation record and the migration plan from that repository's
README, which referred to validators and JSON records that live there. The
links below are to that private repository and will not resolve for most
readers; the text is kept because it describes *how* parity was established.

The names Wonder, Astra, seedvr2, Super Focus and Hyperion are the model ports
the crate served. None of their code is in this crate.

## Validation

`cargo test -p metal-bridge` checks shape validation, the Philox known-answer
vector, BF16 rounding, and GPU determinism, caching and thread agreement.

To compare against captured PyTorch draws, run the example on a directory of
`noise-<i>.f32` files:

```sh
cargo run -p metal-bridge --example normal_reference -- <dir> 32 3,40,40,16 2
```

[`doc/metal-bridge-rng-validation.json`](https://github.com/monomadic/topaz-rs/blob/master/doc/metal-bridge-rng-validation.json)
records the first consumer's proof. Before the Objective-C source was removed,
the crate matched it byte for byte: 252 normal cases, 96 permutation cases and
5 Wonder noise shapes. After the switch, the production crate also matched
native PyTorch 2.10 MPS captures.
[`doc/metal-bridge-seedvr2-validation.json`](https://github.com/monomadic/topaz-rs/blob/master/doc/metal-bridge-seedvr2-validation.json)
records the second: every `crates/seedvr2` export matched its replacement on
synthetic inputs before the switch, and every seedvr2, Wonder and Super Focus
validator is byte-identical to the Objective-C build after it.
[`doc/metal-bridge-astra-validation.json`](https://github.com/monomadic/topaz-rs/blob/master/doc/metal-bridge-astra-validation.json)
records topaz-kit's Astra engine: every `astra_metal.m` export, the
GPU-resident decoder included, matched its replacement bit for bit, and 18
validator runs (both decoder modes) are byte-identical after the switch.
[`doc/metal-bridge-astra-unet-validation.json`](https://github.com/monomadic/topaz-rs/blob/master/doc/metal-bridge-astra-unet-validation.json)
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
