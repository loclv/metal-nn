# goosenn in Metal

Port of the [gnn - A small PyTorch-style neural network library](https://github.com/loclv/gnn) core to [Metal](https://github.com/ParkerrDev/metal-lang)
(`goosenn.metl`), plus the same causal-transformer training benchmark
as `benchmarks/transformer_bench.{goose,py}` in the goosenn repository.

## Files

- `goosenn.metl` — Metal task with the library procedures and the benchmark
  driver.
- `transformer_bench.py` — PyTorch reference with the same model, data,
  target, optimizer, and deterministic weight initialization.
- `run_bench.sh` — builds and runs both.
- `issues.md` — known Metal and porting limitations.

## Ported from goosenn

Metal has no module system, no heap, and no runtime autograd. The task file
therefore holds fixed-shape storage in global `f32`/`i64` `words` arrays,
library procedures that take buffer offsets, and a hand-written reverse pass.

| goosenn piece | Metal status |
|---|---|
| `embedding`, `linear`, `layer_norm`, `gelu` (tanh form), `softmax` | ported (forward and backward) |
| causal `MultiHeadAttention` (split/merge heads inline) | ported (forward and backward) |
| tied output projection, `causal_lm_loss` | ported (forward and backward) |
| `adam_step`, `zero_grad` | ported |
| deterministic weight init (`param_uniform`, `param_zeros`, `param_ones`) | ported with a shared LCG so both benchmarks start from identical weights |
| `backward()` tape, dynamic shapes, `reshape`, broadcasting | not ported (Metal has no heap or tape; each buffer has a fixed offset) |
| `SGD`, `AdamW`, dropout, conv1d, RNN, GRU, positional encoding, sparse embedding | not ported |
| serialization (`save_params`/`load_params`), tokenizer helpers | not ported |
| test suite (`tests/test_goosenn.goose`) | not ported; correctness checked against PyTorch below |

## Correctness check

Both implementations start from the same deterministic weights (shared LCG
Xavier-uniform init). Loss values match to the printed 1e-6 resolution at
every checkpoint:

| Step | Metal loss | PyTorch loss |
|---|---|---|
| 0 | 3.467245 | 3.467244 |
| 50 | 0.036753 | 0.036754 |
| 99 (last) | 0.001419 | 0.001419 |

## Benchmark

Same workload as `benchmarks/transformer_bench.*`: vocab 32, dim 32, 2 heads,
FFN 64, batch 4, sequence 16, 9600 parameters, 100 Adam steps (lr 0.003), one
CPU thread for PyTorch.

Measured in an Ubuntu 24.04 ARM64 Linux VM (4 vCPU, Apple M1 host). The Metal
compiler is the x86-64 Linux build run under `qemu-x86_64-static`; the Metal
program itself is a native AArch64 Linux ELF. Three runs each:

| Implementation | Time, 100 steps | ms per step |
|---|---|---|
| Metal (`goosenn.metl`, `--io --opt`) | 1408.4 – 1409.7 ms | 14.08 – 14.10 |
| PyTorch 2.16, 1 thread | 121.1 – 152.6 ms (median 122.6) | 1.21 – 1.53 (median 1.23) |

PyTorch is about 11x faster per step on this CPU. The Metal version is scalar
nested `while` loops with per-access range checks; PyTorch uses optimized
matmul kernels. Both finish in under 2 seconds.

## Prerequisites

- A Metal compiler from
  [metal-lang](https://github.com/ParkerrDev/metal-lang) (`metal` or
  `metal-cross`), available on `PATH` or via the `METAL` environment
  variable.
- Python 3 with PyTorch installed (see `requirements.txt`).
- On an ARM64 host with an x86-64-only Metal compiler, a user-mode QEMU
  (`qemu-x86_64-static`) and the `QEMU` environment variable.

## Build and run

From the project root on an ARM Linux machine:

```sh
sh run_bench.sh
```

With the x86-64 Metal compiler on ARM Linux:

```sh
QEMU="$HOME/qemu/root/usr/bin/qemu-x86_64-static" sh run_bench.sh
```

With the metal-lang checkout on x86-64 Linux (native):

```sh
METAL=./metal-cross TARGET=x86_64 QEMU= sh run_bench.sh
```

## Documentation

- `docs/overview.md`
- `docs/build.md`
- `docs/model.md`
- `docs/api.md`
- `issues.md`

## License

MIT. See `LICENSE`.
