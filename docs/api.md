# Metal API

All procedures are in `goosenn.metl`. Buffers use fixed global offsets.

## Math helpers

- `expf`, `logf`, `tanhf`
- `gelu_f`, `gelu_grad_f`

## Tensor operations (forward)

- `linear_fwd`
- `layernorm_fwd`
- `gelu_fwd`
- `residual_fwd`
- `embedding_fwd`
- `attn_fwd`

## Loss

- `causal_ce`

## Tensor operations (backward)

- `linear_bwd`
- `layernorm_bwd`
- `gelu_bwd`
- `attn_bwd`
- `embedding_bwd`

## Optimizer and buffers

- `zero_grad`
- `zero_dA`
- `copy_dA`
- `adam_step`

## Helpers

- `init_uniform`, `init_const`, `init_model`
- `fixed20`, `micro`
