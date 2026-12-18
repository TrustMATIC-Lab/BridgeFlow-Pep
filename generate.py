#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Benchmark Inference Entrypoint for BridgeFlow-Pep & Pre-Decode VAHR Screening.

Modes:
  - vahr (default): Hybrid 350 ODE + 150 Co-Evolutionary Flow-SDE latent pool -> VAHR Top-100 selective decode
  - ode:            Unfiltered BridgeFlow-Pep Base (100 deterministic ODE trajectories)
  - sde:            Unfiltered BridgeFlow-Pep Base (100 annealed Flow-SDE trajectories)
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch
from tqdm import tqdm

from data.bioparse.writer.complex_to_pdb import complex_to_pdb
from data.peptide import PeptideDataset
import models  # noqa: F401
from utils.checkpoint_utils import load_bridgeflow_model
from utils.generation_io import (
    atomic_dump_json,
    format_target_id,
    move_to,
    overwrite_complex_pdb,
    repeat_single_batch_inputs,
    stable_seed,
)
from utils.random_seed import setup_seed
from vahr import (
    DEFAULT_ODE_SAMPLE_OPT,
    DEFAULT_SDE_SAMPLE_OPT,
    decode_selected_latents,
    sample_latent_pool,
    vahr_hybrid_select,
)


def parse_args():
    parser = argparse.ArgumentParser(description="BridgeFlow-Pep benchmark generation & VAHR screening")
    parser.add_argument("--dataset", type=str, required=True, help="Processed mmap directory (e.g. ./datasets/peptide/LNR/processed)")
    parser.add_argument("--config", type=str, default="", help="Optional YAML inference config (e.g. configs/inference/bridgeflow_vahr.yaml)")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/bridgeflow_pep.pt", help="Path to BridgeFlow-Pep checkpoint")
    parser.add_argument("--save_dir", type=str, required=True, help="Output directory for generated PDBs and results.jsonl")
    parser.add_argument("--mode", type=str, default="vahr", choices=["vahr", "ode", "sde"], help="Sampling & screening mode")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID (-1 for CPU)")
    parser.add_argument("--seed", type=int, default=9, help="Random seed (paper formal evaluations use seed=9)")

    # Pool / budget parameters
    parser.add_argument("--n_select", type=int, default=100, help="Number of final decoded candidates per target")
    parser.add_argument("--n_ode", type=int, default=350, help="Number of deterministic ODE trajectories in VAHR hybrid pool")
    parser.add_argument("--n_sde", type=int, default=150, help="Number of annealed Flow-SDE trajectories in VAHR hybrid pool")
    parser.add_argument("--batch_size", type=int, default=25, help="Batch size for full-atom IterVAE decoding / base sampling")
    parser.add_argument("--latent_bs", type=int, default=70, help="Batch size for pre-decode latent trajectory sampling")

    # VAHR hyperparameters (locked on pepbench_valid)
    parser.add_argument("--w_pack", type=float, default=0.30, help="Weight of interface packing & contact rank in VAHR Stage B")
    parser.add_argument("--pool_frac", type=float, default=0.60, help="Fraction of trajectories retained by VAHR Stage A gate")
    parser.add_argument("--direct_frac", type=float, default=0.65, help="Fraction of candidates chosen directly before cluster round-robin")
    parser.add_argument("--n_clusters", type=int, default=12, help="Number of hierarchical conformer clusters in VAHR Stage B")

    # Optional target subset filter for quick verification / debugging
    parser.add_argument("--targets", type=str, nargs="*", default=None, help="Optional list of target IDs to run (default: all)")
    parser.add_argument("--seed_tag", type=str, default="auto", help="Deterministic seed namespace ('auto', 'lnr93', 'bench2', or custom)")
    args = parser.parse_args()
    if args.config:
        with open(args.config, "r") as cf:
            cfg = yaml.safe_load(cf) or {}
        cli_tokens = set(sys.argv[1:])
        def _set_if_not_cli(attr: str, val):
            if val is not None and f"--{attr}" not in cli_tokens and not any(t.startswith(f"--{attr}=") for t in cli_tokens):
                setattr(args, attr, val)
        for k in ("mode", "seed", "n_select", "n_ode", "n_sde", "batch_size", "latent_bs"):
            _set_if_not_cli(k, cfg.get(k))
        pool_cfg = cfg.get("pool") or {}
        for k in ("n_ode", "n_sde", "n_select"):
            _set_if_not_cli(k, pool_cfg.get(k))
        vahr_cfg = cfg.get("vahr") or {}
        for k in ("w_pack", "pool_frac", "direct_frac", "n_clusters"):
            _set_if_not_cli(k, vahr_cfg.get(k))
        args._ode_opt_override = cfg.get("ode_sample_opt") or {}
        args._sde_opt_override = cfg.get("sde_sample_opt") or {}
    else:
        args._ode_opt_override = {}
        args._sde_opt_override = {}
    return args


def _resolve_seed_tags(dataset_path: str, mode: str, seed_tag: str):
    # Preserve exact deterministic RNG namespaces used in the manuscript's seed=9 benchmark runs.
    if seed_tag != "auto":
        return f"{seed_tag}_ode", f"{seed_tag}_sde", seed_tag
    ds_lower = dataset_path.lower()
    if "timesplit" in ds_lower or "bench2" in ds_lower:
        return "bench2_vahr2_ode", "bench2_vahr2_sde", "anchorflow_base"
    return "lnr93_vahr2_ode", "lnr93_vahr2_sde", "anchorflow"


@torch.no_grad()
def main():
    args = parse_args()
    torch.set_num_threads(2)
    t0 = time.time()

    device = torch.device("cpu" if args.gpu == -1 or not torch.cuda.is_available() else f"cuda:{args.gpu}")
    out_dir = Path(args.save_dir)
    for sub in ["references", "candidates", "ready", "latent_timing"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    ds = PeptideDataset(args.dataset)
    target_filter = {t.lower().strip(".pdb") for t in args.targets} if args.targets else None
    ode_tag, sde_tag, base_tag = _resolve_seed_tags(args.dataset, args.mode, args.seed_tag)

    method_label = {
        "vahr": "BridgeFlow-Pep+VAHR",
        "ode": "BridgeFlow-Pep-Base-ODE",
        "sde": "BridgeFlow-Pep-Base-SDE",
    }[args.mode]

    model = None
    all_records = []
    processed_targets = 0

    indices = []
    for idx in range(len(ds)):
        tid = format_target_id(ds.get_summary(idx).id)
        if target_filter is None or tid.lower() in target_filter:
            indices.append(idx)

    if not indices:
        raise ValueError(f"No matching targets found in {args.dataset} for filter {args.targets}")

    pbar = tqdm(indices, desc=f"{method_label} (seed={args.seed})", mininterval=2.0)
    for idx in pbar:
        summary = deepcopy(ds.get_summary(idx))
        tid = format_target_id(summary.id)
        summary.id = tid
        summary.ref_pdb = str((out_dir / "references" / f"{tid}_ref.pdb").resolve())
        ready_file = out_dir / "ready" / f"{tid}.json"

        if ready_file.exists():
            saved = json.loads(ready_file.read_text()).get("items", [])
            if len(saved) == args.n_select:
                all_records.extend(saved)
                processed_targets += 1
                continue

        if model is None:
            model = load_bridgeflow_model(args.ckpt, device=device)

        raw_cplx = ds.get_raw_data(idx)
        if not os.path.exists(summary.ref_pdb):
            complex_to_pdb(raw_cplx, summary.ref_pdb, summary.target_chain_ids + summary.ligand_chain_ids)

        single_batch = move_to(ds.collate_fn([ds[idx]]), device)

        ode_opt = {**DEFAULT_ODE_SAMPLE_OPT, **args._ode_opt_override}
        sde_opt = {**DEFAULT_SDE_SAMPLE_OPT, **args._sde_opt_override}

        if args.mode == "vahr":
            t_lat0 = time.time()
            setup_seed(stable_seed(ode_tag, args.seed, tid))
            sigs_ode, coords_ode, lats_ode = sample_latent_pool(
                model, single_batch, ode_opt,
                n_total=args.n_ode, bs_init=args.latent_bs, last_L=20,
            )
            setup_seed(stable_seed(sde_tag, args.seed, tid))
            sigs_sde, coords_sde, lats_sde = sample_latent_pool(
                model, single_batch, sde_opt,
                n_total=args.n_sde, bs_init=max(args.latent_bs, 75), last_L=32,
            )
            t_lat = time.time() - t_lat0

            t_sel0 = time.time()
            all_lats = lats_ode + lats_sde
            sel_idx, sel_scores = vahr_hybrid_select(
                sigs_ode,
                sigs_sde,
                coords_ode + coords_sde,
                k_select=args.n_select,
                w_pack=args.w_pack,
                pool_frac=args.pool_frac,
                direct_frac=args.direct_frac,
                n_clusters=args.n_clusters,
            )
            t_sel = time.time() - t_sel0
            n_sde_picked = sum(1 for i in sel_idx if i >= len(lats_ode))

            t_dec0 = time.time()
            records = decode_selected_latents(
                model=model,
                selected_latents=[all_lats[i] for i in sel_idx],
                raw_cplx=raw_cplx,
                summary=summary,
                cand_dir=out_dir / "candidates" / tid,
                vahr_scores=sel_scores,
                seed=args.seed,
                method_name=method_label,
                bs_init=args.batch_size,
                device=device,
            )
            t_dec = time.time() - t_dec0

            atomic_dump_json(
                out_dir / "latent_timing" / f"{tid}.json",
                {
                    "id": tid,
                    "pool_size": args.n_ode + args.n_sde,
                    "selected_k": len(records),
                    "latent_sample_s": round(t_lat, 3),
                    "vahr_select_s": round(t_sel, 4),
                    "decode_s": round(t_dec, 3),
                    "sde_selected": n_sde_picked,
                },
            )
            del all_lats, lats_ode, lats_sde
        else:
            sample_opt = dict(ode_opt if args.mode == "ode" else sde_opt)
            tag = base_tag if args.mode == "ode" else sde_tag
            setup_seed(stable_seed(tag, args.seed, tid))

            target_cand_dir = out_dir / "candidates" / tid
            target_cand_dir.mkdir(parents=True, exist_ok=True)
            records = []
            produced = 0
            bs = max(1, int(args.batch_size))
            while produced < args.n_select:
                cur = min(bs, args.n_select - produced)
                repeated, _ = repeat_single_batch_inputs(single_batch, cur)
                try:
                    decoded = model.sample(**repeated, sample_opt=dict(sample_opt))
                except torch.cuda.OutOfMemoryError:
                    del repeated
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    continue
                if len(decoded) == 5:
                    decoded = (*decoded, [[None for _ in seq] for seq in decoded[0]])
                for slot in range(cur):
                    n = produced + slot
                    pdb_out = str((target_cand_dir / f"{n}.pdb").resolve())
                    rec = overwrite_complex_pdb(
                        deepcopy(raw_cplx), deepcopy(summary),
                        *[part[slot] for part in decoded], pdb_out, check_validity=False,
                    )
                    rec.update(n=n, seed=args.seed, method=method_label)
                    records.append(rec)
                produced += cur
                del repeated, decoded

        atomic_dump_json(ready_file, {"id": tid, "seed": args.seed, "items": records})
        all_records.extend(records)
        processed_targets += 1
        del single_batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results_jsonl = out_dir / "results.jsonl"
    with results_jsonl.open("w") as fout:
        for r in all_records:
            fout.write(json.dumps(r) + "\n")

    atomic_dump_json(
        out_dir / "generation_complete.json",
        {
            "method": method_label,
            "mode": args.mode,
            "seed": args.seed,
            "checkpoint": args.ckpt,
            "dataset": args.dataset,
            "targets": processed_targets,
            "candidates": len(all_records),
            "seconds": round(time.time() - t0, 2),
        },
    )
    print(f"[{method_label}] Generated {len(all_records)} candidates across {processed_targets} targets in {time.time() - t0:.1f}s -> {results_jsonl}")


if __name__ == "__main__":
    main()
