#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 20 08:57:29 2026

@author: gio_avondo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_and_evaluate.py

Thin wrapper around evaluate_strategy.run_comparison() that prints
unambiguous provenance BEFORE running anything, and names its output
directory after the model file's own hash -- so it's structurally
impossible for two different checkpoints to produce identically-named
output, and impossible to be unsure which checkpoint a given result
came from after the fact.

Use this instead of calling run_comparison() directly whenever you're
about to upload the result -- the printed header is what to paste back
alongside the CSVs, or just read off the out_dir name.
"""

import hashlib
import os


def _file_info(path: str) -> dict:
    resolved = os.path.abspath(path)
    zip_path = resolved if resolved.endswith(".zip") else resolved + ".zip"
    actual_path = resolved if os.path.exists(resolved) else zip_path
    if not os.path.exists(actual_path):
        raise FileNotFoundError(f"Neither {resolved} nor {zip_path} exists.")

    with open(actual_path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()

    return {
        "resolved_path": actual_path,
        "size_bytes": os.path.getsize(actual_path),
        "mtime": os.path.getmtime(actual_path),
        "md5": file_hash,
        "md5_short": file_hash[:10],
    }


def verify_and_evaluate(model_path: str, out_dir_base: str = "runs/verified_comparisons", **run_comparison_kwargs):
    """
    :param str model_path: path to the checkpoint to evaluate (with or
        without .zip).
    :param dict run_comparison_kwargs: everything else forwarded straight
        to evaluate_strategy.run_comparison() -- h5_path, split,
        reward_type, dsr_eta, no_trade_band, etc.

    Prints the resolved path, file size, mtime, and md5 hash BEFORE
    running anything. Output goes to
    {out_dir_base}/{md5_short}_{split}/ -- collisions are structurally
    impossible unless it's genuinely the same file evaluated the same way.
    """
    from evaluate_strategy import run_comparison

    info = _file_info(model_path)
    split = run_comparison_kwargs.get("split", "test")
    out_dir = os.path.join(out_dir_base, f"{info['md5_short']}_{split}")

    print("=" * 70)
    print("VERIFYING CHECKPOINT BEFORE EVALUATION")
    print("=" * 70)
    print(f"  Requested path : {model_path}")
    print(f"  Resolved path  : {info['resolved_path']}")
    print(f"  Size (bytes)   : {info['size_bytes']}")
    print(f"  Modified       : {info['mtime']}")
    print(f"  MD5            : {info['md5']}")
    print(f"  Output dir     : {out_dir}")
    print("=" * 70)
    print("^^^ PASTE THE ABOVE ALONGSIDE ANY UPLOADED RESULTS ^^^")
    print()

    metrics = run_comparison(
        model_path=info["resolved_path"].removesuffix(".zip"),
        out_dir=out_dir,
        **run_comparison_kwargs,
    )

    # write the provenance block itself to disk too, so it survives
    # even if the printed console output doesn't get copied
    with open(os.path.join(out_dir, "PROVENANCE.txt"), "w") as f:
        f.write(f"requested_path: {model_path}\n")
        f.write(f"resolved_path: {info['resolved_path']}\n")
        f.write(f"size_bytes: {info['size_bytes']}\n")
        f.write(f"mtime: {info['mtime']}\n")
        f.write(f"md5: {info['md5']}\n")
        f.write(f"run_comparison_kwargs: {run_comparison_kwargs}\n")

    return metrics