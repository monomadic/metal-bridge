# Contributing

Thanks for looking. This crate is small and opinionated, and the opinions are
what make it useful, so here is what a good change looks like.

## The one rule

**An existing operation's graph never changes without a parity proof.**

Every op documents the exact MPSGraph calls, data types, staging and feed path
it uses, because that combination is what makes a port's output identical to
PyTorch-MPS. If you change any of those, you have changed the numbers, even if
every test still passes. A PR that touches an existing op's graph must:

1. Say which reference (PyTorch version, OS build) the new graph was matched to.
2. Include or link a byte comparison on real inputs, not a tolerance.
3. Note in the op's doc comment what changed and why.

Bug fixes that make an op match its documented graph when it previously did not
are welcome and need the same evidence.

## Adding an operation

- Add it beside its siblings (`ops`, `kernel`, or `resident::build`).
- Document the exact MPSGraph methods or Metal kernel source it uses, the feed
  path, threadgroup width if a kernel, and any OS minimum.
- Validate shapes on the host before touching Metal; return
  `Error::InvalidShape` with the offending dims.
- Keep the non-macOS build green: the function should exist on every target and
  return `Error::Unsupported` where there is no GPU path.
- Add a GPU test under `tests/` that checks a known answer, and a host test if
  there is pure logic.
- Add a row to the Contents table in `README.md`.

## Style

- `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, on macOS and Linux.
- `unsafe` blocks each carry a `// SAFETY:` line saying why the objc2 call is sound.
- No model names, model paths or app discovery in this crate. It is a bridge,
  not a model zoo.
- Prefer many small functions with precise names over flags that switch
  behaviour; a different graph is a different function.

## Running the tests

```sh
cargo test                    # macOS: everything; elsewhere: host-only tests
cargo run --example hello_gpu
```

GPU tests need a Mac. CI runs them on a macOS runner; Linux CI checks that the
crate still compiles and the host-only tests pass.

## Reporting a parity mismatch

Open an issue with: the op, the PyTorch and macOS versions, tensor shapes and
dtypes, and ideally a minimal pair of input/expected-output files. "Off by one
ULP on 3 of 2 million elements" is a real bug here and worth reporting.
