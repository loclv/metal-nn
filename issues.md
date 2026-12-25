# Metal port issues

Issues found while porting `goosenn` and the transformer benchmark to Metal
(`https://github.com/ParkerrDev/metal-lang`, commit `29c6080`).

## Language and compiler limits

1. No module system. The whole port lives in one task file (`goosenn.metl`).
2. No heap and no dynamic allocation. All storage uses fixed-size global
   `words` arrays, and each tensor is a fixed offset in a shared buffer.
3. No dynamic shapes. Places in goosenn that compute shapes at runtime
   (`reshape`, broadcasting, variable sequence lengths) were replaced with
   fixed benchmark shapes (V32/D32/F64/H2/B4/T16).
4. No runtime autograd. `backward()` and the tape were replaced with a
   hand-written reverse pass (`backward_*` procedures).
5. No `if` expressions in task `let` bindings. Workarounds needed plain
   `if` statements and temp variables.
6. All procedures need an explicit return path on every branch (error E72).
7. No unused bindings are allowed (error E16).
8. Float literals have limits: at most 7 fractional digits, and numerator and
   scale must be <= 2^24 (error E13).
9. Task `words` arrays default to `i64`. Float buffers need an explicit type
   (`words x:f32[..]`), otherwise reads truncate.
10. Globals must be declared before procedures that use them; `buf` must be
    global.
11. `try let t = monotonic() else {...}` does not take a trailing semicolon
    in the grammar.
12. The math library only exposes `sqrt` for `f32`. The port carries custom
    `expf`, `logf`, and `tanhf` routines.
13. No printing of float values directly; the port uses a fixed-point helper
    (`fixed20`) to print losses and times.
14. No buffered/optimized array ops. Generated code has per-access bounds
    checks and scalar loops. This makes the Metal version about 11x slower
    per step than single-thread PyTorch (14.1 ms vs 1.23 ms).

## Build and host issues

15. The Metal compiler is an x86-64 Linux binary. On the arm64 macOS host it
  must run under a Linux environment (used an Ubuntu 24.04 arm64 VM) and a
  user-mode QEMU (`qemu-x86_64-static`). Cross-compiling the compiler to
  aarch64 also needed `--defsym ENABLE_ARM=1` and generated
  `build/arm-templates.bin`.

## Missing goosenn features

Not ported because they need heap, tape, or dynamic shapes, or are outside the
benchmark subset:

- `SGD`, `AdamW`, dropout, conv1d, RNN, GRU
- positional encoding, sparse embedding
- `save_params` / `load_params`, tokenizer helpers
- test suite (`tests/test_goosenn.goose`); correctness is checked only
  against PyTorch on the benchmark checkpoints
