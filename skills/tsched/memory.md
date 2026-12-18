# Estimating `--mem` (GPU memory per GPU)

Rules of thumb for the peak memory **per GPU**. `P` is parameters in billions. Add 10–20% on
top, plus room for activations, which depend on batch size × sequence length. When in doubt,
run a short smoke test and read the peak from `tsched status ID` or
`torch.cuda.max_memory_allocated()`.

## Per parameter

| Setup | Bytes per parameter | 7B model |
|---|---|---|
| Inference, bf16/fp16 | 2 | ~14G + KV cache |
| Inference, 8-bit | 1 | ~7G + KV cache |
| Inference, 4-bit | ~0.6 | ~4–5G + KV cache |
| LoRA fine-tune, bf16 base | ~2 (+ small adapter states) | ~16–20G with activations |
| QLoRA (4-bit base) | ~0.6 (+ adapters) | ~8–12G with activations |
| Full fine-tune, AdamW, mixed precision | ~16 (weights, grads, fp32 master, 2 Adam states) | ~112G + activations |
| Full fine-tune, 8-bit Adam | ~10 | ~70G + activations |

## Multi-GPU
- **DDP:** every GPU holds the full model, so the per-GPU memory is the same as on one GPU.
- **FSDP / DeepSpeed ZeRO-3:** weights, gradients and optimizer states are split. Per GPU,
  this is about `16 × P / N` GB for N GPUs, plus activations and a few GB of buffers.
- **ZeRO-2:** splits gradients and optimizer states only. Per GPU, about `2P + 14P / N` GB.

## Activations
- These grow with batch size × sequence length × hidden size × layers.
- Gradient checkpointing cuts them by several times, at about 30% more compute.
- For speech or vision models (Whisper, wav2vec2, ViT), activations often dominate. Measure
  them with a short run.

## Fit on our GPUs
<!-- EDIT FOR YOUR CLUSTER: the memory of each machine's GPUs. -->
- **`gpu-a`:** `<e.g. 80G per GPU>`.
- **`gpu-b`:** `<e.g. 24G per GPU>`. Free memory is often lower because of other people's
  services.
<!-- END EDIT -->
- `tsched gpus` shows the real sizes and what is in use now.
- tsched also keeps headroom (4G by default) free on top of your `--mem`. So `--mem 20G`
  fits a 24G GPU only when nobody else is using it, and anything over 20G needs a bigger
  card.
