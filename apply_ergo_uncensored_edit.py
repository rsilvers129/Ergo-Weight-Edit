#!/usr/bin/env python3
"""Apply OpenUncensored's Ergo refusal edit (edit.pt) to Ergo weights stored as BF16 safetensors.

Source of the edit: https://huggingface.co/OpenUncensored/Ergo-Uncensored  (file: edit.pt, ~2.5 MB; method in its README)
For each of 39 tensors (attention output projection `wo`, blocks 14-52) edit.pt holds Q (8192x2, orthonormal) and a
strength s (4.0):   W' = W - s * Q @ (Q^T @ W)   computed in float64, rounded once to BF16.
Experts are untouched, so this works on any build that keeps `wo` in its original BF16 (e.g. kindlingai's exlr8 `dense/`).

Usage:
  apply_ergo_uncensored_edit.py edit.pt DIR_WITH_SAFETENSORS [--rename 'layers.{i}.attention.wo.weight=NEW_PATTERN'] [--dry-run]
Tensor names in edit.pt look like `layers.14.attention.wo.weight`; use --rename if your files name them differently
(e.g. --rename 'layers.{i}.attention.wo.weight=model.layers.{i}.self_attn.o_proj.weight'). Files are rewritten in place,
one at a time; keep a copy of the originals. Needs: torch, safetensors.
"""
import argparse, glob, os, re, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("edit"); ap.add_argument("dir")
ap.add_argument("--rename", default=None, help="SRC_PATTERN=DST_PATTERN with {i} for the block number")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

edit = torch.load(a.edit, map_location="cpu", weights_only=True)
def target(name):
    if not a.rename:
        return name
    src, dst = a.rename.split("=", 1)
    m = re.fullmatch(re.escape(src).replace(r"\{i\}", r"(\d+)"), name)
    return dst.replace("{i}", m.group(1)) if m else name
want = {target(k): v for k, v in edit.items()}
print(f"edit.pt: {len(want)} tensors")

done = set()
for path in sorted(glob.glob(os.path.join(a.dir, "**", "*.safetensors"), recursive=True)):
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        hit = [k for k in keys if k in want]
        if not hit:
            continue
        meta = f.metadata()
        tensors = {k: f.get_tensor(k) for k in keys}
    for k in hit:
        W = tensors[k]
        if W.dtype != torch.bfloat16:
            sys.exit(f"{k} in {path} is {W.dtype}, not bfloat16 - this build re-quantized wo; apply before quantizing")
        Q = want[k]["Q"].to(torch.float64); s = float(want[k]["s"])
        if Q.shape[0] != W.shape[0]:
            sys.exit(f"{k}: Q rows {Q.shape[0]} != W rows {W.shape[0]}")
        W64 = W.to(torch.float64)
        tensors[k] = (W64 - s * Q @ (Q.T @ W64)).to(torch.bfloat16)
        done.add(k)
        print(f"  {os.path.basename(path)}: {k} {tuple(W.shape)} s={s}")
    if not a.dry_run:
        tmp = path + ".tmp"
        save_file(tensors, tmp, metadata=meta)
        os.replace(tmp, path)

missing = sorted(set(want) - done)
print(f"applied {len(done)} of {len(want)}" + ("" if not missing else f"; NOT FOUND: {missing[:3]}..."))
sys.exit(1 if missing else 0)
