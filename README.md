# Ergo-Weight-Edit - make Amazon Ergo uncensored with a small weight edit

Makes Amazon Ergo (1.1T total / 55B active) uncensored by applying OpenUncensored's refusal edit to your own Ergo weights.
It is a small weight edit, not a LoRA adapter: for 39 attention output matrices (`wo`, blocks 14-52) it removes a 2-dimensional
"refusal direction":   W' = W - s * Q @ (Q^T @ W)   (Q = 8192x2 orthonormal, s = 4.0), computed in float64, rounded once to BF16.
Experts are untouched, so it works on any Ergo build that keeps `wo` in its original BF16.

## Files
- `edit.pt` - the edit (2.5 MB), from https://huggingface.co/OpenUncensored/Ergo-Uncensored ; SHA-256 in `edit.pt.sha256`
- `apply_ergo_uncensored_edit.py` - for Ergo weights as BF16 safetensors (rewrites the files that hold the 39 tensors)
- `apply_ergo_uncensored_inplace.py` - for kindlingai's exlr8 build (`dense/exlr8-dense-NNN.safetensors`): overwrites only the
  `wo` bytes in place (keeps the 64 KiB alignment), updates the hashes/ sidecars, backs up the original bytes first
- `SOURCE-README-OpenUncensored.md` - the method and results as published by OpenUncensored

## Use (needs python3, torch, safetensors)
    python3 apply_ergo_uncensored_edit.py edit.pt /path/to/ergo-bf16-safetensors --dry-run   # check the 39 tensors are found
    python3 apply_ergo_uncensored_edit.py edit.pt /path/to/ergo-bf16-safetensors
  If your files name the tensors differently, add e.g.
    --rename 'layers.{i}.attention.wo.weight=model.layers.{i}.self_attn.o_proj.weight'
  exlr8 build:
    python3 apply_ergo_uncensored_inplace.py edit.pt /path/to/exlr8-model /path/to/backup-dir --dry-run   (then without --dry-run)
Keep a copy of the original files. The model then loads and runs exactly like before, just without the refusals.

## Licenses
- `edit.pt` is a modification of Amazon Ergo by OpenUncensored, distributed under the **Amazon Ergo Open-Weights License**
  (`LICENSE-Amazon-Ergo.md`, included as that license requires).
- The two apply scripts and this README: MIT License.
