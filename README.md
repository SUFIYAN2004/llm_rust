# Looped Decoder-Only Transformer in Pure Rust (`gpt_rs`)

A character-level decoder-only Transformer written from scratch in pure Rust without external ML crates, trained and evaluated on **TinyShakespeare** in Google Colab using `rustc -O`.

## Architecture

The final training script (`gpt_rs/train_entry_loop_exit_gpt.rs`) uses a 3-stage decoder layout with **Pre-Norm** residual connections (`state + sublayer(ln(state))`), **Causal Multi-Head Attention (MHA)**, **GELU Feed-Forward Networks (FFN)**, and **Adam** with linear learning-rate decay:

1. **Embeddings:** Token embedding table plus sinusoidal positional encodings over context length `T`.
2. **Entry Block (1 pass):** Initial contextual feature extraction.
3. **Looped Middle Block (`loop_iters = 3` passes):** Reuses shared block weights across 3 sequential iterations per forward pass, pops iteration caches in reverse order during backpropagation, accumulates gradients, and scales accumulated gradients by `1.0 / loop_iters`.
4. **Exit Block (1 pass):** Final refinement before projecting to vocabulary logits.

## Results (TinyShakespeare)

### Scaled 3-Stage Run (`d_model = 64`, `block_size = 32`, `loop_iters = 3`, `1500` steps, `lr: 2e-3 -> 2e-4`)
* **Baseline (untrained):** Train Est `4.1785` | Val Est `4.1771`
* **Step 600:** Train Est `2.2800` | Val Est `2.2732`
* **Step 1500:** Train Est `2.0701` | Val Est `2.1219`
* **Checkpoint:** `gpt_rs/weights_d64_t32.bin` (`LPGT0001` binary format with save/load verification)

## Build and Run in Colab

```bash
!rustc gpt_rs/train_entry_loop_exit_gpt.rs -O && ./train_entry_loop_exit_gpt
