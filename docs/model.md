# Model

The benchmark trains a small causal language model.

- Vocabulary: 32
- Model dimension: 32
- Feed-forward dimension: 64
- Attention heads: 2
- Batch size: 4
- Sequence length: 16
- Parameters: 9600
- Steps: 100
- Learning rate: 0.003

Architecture:

1. Token embedding.
2. One causal pre-norm Transformer block.
3. Tied output projection.
4. Causal language modeling loss.
5. Adam optimizer.

Both implementations use tanh GELU and the same deterministic weight
initialization.
