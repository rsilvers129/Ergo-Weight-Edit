#!/usr/bin/env python3
"""Apply OpenUncensored's Ergo refusal edit (edit.pt) IN PLACE to kindlingai's exlr8 build (dense/exlr8-dense-NNN.safetensors).

exlr8 keeps attention `wo` in original BF16, one file per layer (tensor name `attention.wo.weight`, layer = NNN), with 64 KiB
alignment padding. Re-saving the file would break the alignment, so this overwrites only the wo bytes at their offset.
W' = W - s * Q @ (Q^T @ W), computed in float64, rounded once to BF16 (same math as apply_ergo_uncensored_edit.py).
The SHA-256 sidecar in hashes/ for each changed file is updated, and the original bytes are saved to BACKUP_DIR first.

Usage: apply_ergo_uncensored_inplace.py edit.pt MODEL_DIR BACKUP_DIR [--dry-run]
"""
import hashlib, json, os, re, struct, sys
import torch

edit_p, model, backup = sys.argv[1:4]
dry = "--dry-run" in sys.argv
edit = torch.load(edit_p, map_location="cpu", weights_only=True)
os.makedirs(backup, exist_ok=True)
done = 0
for name, e in sorted(edit.items(), key=lambda kv: int(re.search(r"\.(\d+)\.", kv[0]).group(1))):
    L = int(re.search(r"layers\.(\d+)\.attention\.wo\.weight", name).group(1))
    path = f"{model}/dense/exlr8-dense-{L:03d}.safetensors"
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    info = hdr["attention.wo.weight"]
    assert info["dtype"] == "BF16", info
    a, b = info["data_offsets"]; off = 8 + n + a
    with open(path, "r+b") as f:
        f.seek(off); raw = f.read(b - a)
        W = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(info["shape"])
        Q = e["Q"].to(torch.float64); s = float(e["s"])
        assert Q.shape[0] == W.shape[0], (Q.shape, W.shape)
        W64 = W.to(torch.float64)
        new = (W64 - s * Q @ (Q.T @ W64)).to(torch.bfloat16).contiguous()
        nb = new.view(torch.uint8).numpy().tobytes()
        assert len(nb) == len(raw)
        bk = f"{backup}/layer{L:03d}.wo.bf16"
        if not os.path.exists(bk):
            open(bk, "wb").write(raw)
        if not dry:
            f.seek(off); f.write(nb)
    if not dry:
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        rel = os.path.relpath(path, model)
        side = f"{model}/hashes/{rel}.sha256"
        if os.path.exists(side):
            old = open(side).read().split()
            open(side, "w").write(h + ("  " + old[1] if len(old) > 1 else "") + "\n")
        sums = f"{model}/hashes/SHA256SUMS"
        if os.path.exists(sums):
            txt = open(sums).read()
            txt = re.sub(r"^[0-9a-f]{64}(\s+\*?" + re.escape(rel) + r")$", h + r"\1", txt, flags=re.M)
            open(sums, "w").write(txt)
    done += 1
    print(f"layer {L}: wo {tuple(W.shape)} s={s} {'(dry run)' if dry else 'patched'}", flush=True)
print(f"applied {done} of {len(edit)}")
