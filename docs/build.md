# Build and run

## Prerequisites

- A Metal compiler from
  [metal-lang](https://github.com/ParkerrDev/metal-lang).
- Python 3 with PyTorch (see `requirements.txt`).
- On an ARM64 host with an x86-64-only compiler, `qemu-x86_64-static`.

## Quick run

```sh
sh run_bench.sh
```

## Environment variables

- `METAL`: compiler path. Default: `metal-cross`.
- `QEMU`: user-mode emulator path. Default: empty.
- `TARGET`: target architecture. Default: `aarch64`.
- `PYTHON`: Python executable. Default: `python3`.

## Examples

ARM64 Linux host:

```sh
sh run_bench.sh
```

ARM Linux VM with an x86-64 compiler:

```sh
QEMU="$HOME/qemu/root/usr/bin/qemu-x86_64-static" sh run_bench.sh
```

x86-64 Linux host:

```sh
METAL=./metal-cross TARGET=x86_64 QEMU= sh run_bench.sh
```
