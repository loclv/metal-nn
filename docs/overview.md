# Overview

This repository is a Metal port of the core of `goosenn`.

It contains:

- `goosenn.metl`: Metal library procedures and the transformer benchmark.
- `transformer_bench.py`: PyTorch reference with the same model and data.
- `run_bench.sh`: build and run script.
- `issues.md`: known Metal and porting limits.

Metal has no module system, heap, or runtime autograd. For that reason, this
port uses fixed-size global arrays and a hand-written backward pass.
