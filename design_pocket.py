#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-target de novo full-atom peptide binder design from a raw complex PDB file
using BridgeFlow-Pep coupled with pre-decode VAHR trajectory screening.

Example:
  python design_pocket.py \
    --pdb examples/9j5e.pdb \
    --receptor_chains A \
    --peptide_chain B \
    --ckpt checkpoints/bridgeflow_pep.pt \
    --save_dir results/demo_9j5e
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

from data.base import Summary, transform_data
from data.bioparse import VOCAB
from data.bioparse.interface import compute_pocket
from data.bioparse.parser.pdb_to_complex import pdb_to_complex
from data.bioparse.writer.complex_to_pdb import complex_to_pdb
import models  # noqa: F401
from utils.checkpoint_utils import load_bridgeflow_model
from utils.generation_io import atomic_dump_json, move_to, stable_seed
from utils.random_seed import setup_seed
from vahr import (
    DEFAULT_ODE_SAMPLE_OPT,
    DEFAULT_SDE_SAMPLE_OPT,
    decode_selected_latents,
    sample_latent_pool,
    vahr_hybrid_select,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Single-target de novo peptide design with BridgeFlow-Pep + VAHR")
    parser.add_argument("--pdb", type=str, required=True, help="Input protein-peptide complex PDB defining the binding pocket")
    parser.add_argument("--receptor_chains", type=str, nargs="+", required=True, help="Receptor chain ID(s), e.g. A")
    parser.add_argument("--peptide_chain", type=str, required=True, help="Reference peptide chain ID defining pocket & length, e.g. B")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/bridgeflow_pep.pt", help="BridgeFlow-Pep checkpoint (.pt)")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to write prioritized full-atom complex PDBs")
    parser.add_argument("--pocket_cutoff", type=float, default=10.0, help="Receptor pocket extraction cutoff in Angstroms (default: 10.0)")
    parser.add_argument("--n_ode", type=int, default=350, help="Number of ODE trajectories in pre-decode pool")
    parser.add_argument("--n_sde", type=int, default=150, help="Number of annealed Flow-SDE trajectories in pre-decode pool")
    parser.add_argument("--top_k", type=int, default=100, help="Number of VAHR-prioritized candidates to decode to full-atom PDBs")
    parser.add_argument("--batch_size", type=int, default=25, help="Batch size for selective full-atom decoding")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID (-1 for CPU)")
    parser.add_argument("--seed", type=int, default=9, help="Random seed")
    return parser.parse_args()


def _prepare_single_pdb_input(pdb_path: str, rec_chains, pep_chain: str, pocket_th: float, ref_out_path: str):
    tid = Path(pdb_path).stem
    selected_chains = list(rec_chains) + [pep_chain]
    cplx = pdb_to_complex(pdb_path, selected_chains=selected_chains, remove_het=True)

    pocket_block_raw, _ = compute_pocket(cplx, list(rec_chains), [pep_chain], dist_th=pocket_th)
    pocket_block_ids = [(chain, tuple(block_id)) for chain, block_id in pocket_block_raw]
    pep_block_ids = [(pep_chain, block.id) for block in cplx[pep_chain]]
    if len(pocket_block_ids) == 0:
        raise ValueError(f"No pocket residues found within {pocket_th} A between {rec_chains} and {pep_chain} in {pdb_path}")
    if len(pep_block_ids) == 0:
        raise ValueError(f"Peptide chain '{pep_chain}' has 0 resolved residues in {pdb_path}")

    ref_seq = "".join([VOCAB.abrv_to_symbol(block.name) for block in cplx[pep_chain].blocks])
    generate_mask = [0 for _ in pocket_block_ids] + [1 for _ in pep_block_ids]
    center_mask = [1 for _ in pocket_block_ids] + [0 for _ in pep_block_ids]

    os.makedirs(os.path.dirname(ref_out_path), exist_ok=True)
    complex_to_pdb(cplx, ref_out_path, selected_chains)

    summary = Summary(
        id=tid,
        ref_pdb=ref_out_path,
        ref_seq=ref_seq,
        target_chain_ids=list(rec_chains),
        ligand_chain_ids=[pep_chain],
        select_indexes=pocket_block_ids + pep_block_ids,
        generate_mask=generate_mask,
        center_mask=center_mask,
    )

    data = transform_data(cplx, summary.select_indexes)
    data["generate_mask"] = torch.tensor(summary.generate_mask, dtype=torch.bool)
    data["center_mask"] = torch.tensor(summary.center_mask, dtype=torch.bool)
    gen_mask = data["generate_mask"]
    pep_pos = data["position_ids"][gen_mask]
    data["position_ids"][gen_mask] = pep_pos - pep_pos.min() + 1
    data["lengths"] = torch.tensor([data["lengths"]], dtype=torch.long)
    return cplx, summary, data


@torch.no_grad()
def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device("cpu" if args.gpu == -1 or not torch.cuda.is_available() else f"cuda:{args.gpu}")

    out_dir = Path(args.save_dir)
    ref_dir = out_dir / "references"
    cand_dir = out_dir / "candidates"
    ref_dir.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)

    tid = Path(args.pdb).stem
    ref_pdb = str((ref_dir / f"{tid}_ref.pdb").resolve())
    raw_cplx, summary, single_batch_cpu = _prepare_single_pdb_input(
        args.pdb, args.receptor_chains, args.peptide_chain, args.pocket_cutoff, ref_pdb,
    )
    single_batch = move_to(single_batch_cpu, device)

    print(
        f"[BridgeFlow-Pep] Target={tid} | Pocket={sum(summary.center_mask)} residues | "
        f"Peptide length={sum(summary.generate_mask)} aa | Pool={args.n_ode} ODE + {args.n_sde} SDE -> Top-{args.top_k}"
    )
    model = load_bridgeflow_model(args.ckpt, device=device)

    t_lat0 = time.time()
    setup_seed(stable_seed("design_ode", args.seed, tid))
    sigs_ode, coords_ode, lats_ode = sample_latent_pool(model, single_batch, DEFAULT_ODE_SAMPLE_OPT, n_total=args.n_ode, bs_init=70, last_L=20)
    setup_seed(stable_seed("design_sde", args.seed, tid))
    sigs_sde, coords_sde, lats_sde = sample_latent_pool(model, single_batch, DEFAULT_SDE_SAMPLE_OPT, n_total=args.n_sde, bs_init=75, last_L=32)
    t_lat = time.time() - t_lat0

    t_sel0 = time.time()
    all_lats = lats_ode + lats_sde
    sel_idx, sel_scores = vahr_hybrid_select(
        sigs_ode, sigs_sde, coords_ode + coords_sde, k_select=args.top_k,
    )
    t_sel = time.time() - t_sel0

    t_dec0 = time.time()
    records = decode_selected_latents(
        model=model,
        selected_latents=[all_lats[i] for i in sel_idx],
        raw_cplx=raw_cplx,
        summary=summary,
        cand_dir=cand_dir / tid,
        vahr_scores=sel_scores,
        seed=args.seed,
        method_name="BridgeFlow-Pep+VAHR",
        bs_init=args.batch_size,
        device=device,
    )
    t_dec = time.time() - t_dec0

    results_jsonl = out_dir / "results.jsonl"
    with results_jsonl.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    ranked_csv = out_dir / "ranked_candidates.csv"
    with ranked_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "candidate_id", "vahr_score", "sequence", "regime", "pdb_path"])
        for rank_i, (orig_i, rec) in enumerate(zip(sel_idx, records), start=1):
            regime = "Flow-SDE" if orig_i >= len(lats_ode) else "ODE"
            writer.writerow([rank_i, rec["n"], f"{rec['pmetric']:.6f}", rec["gen_seq"], regime, rec["gen_pdb"]])

    atomic_dump_json(
        out_dir / "design_summary.json",
        {
            "target_id": tid,
            "reference_sequence": summary.ref_seq,
            "pocket_residues": int(sum(summary.center_mask)),
            "peptide_length": int(sum(summary.generate_mask)),
            "pool_ode": args.n_ode,
            "pool_sde": args.n_sde,
            "decoded_top_k": len(records),
            "sde_in_top_k": int(sum(1 for i in sel_idx if i >= len(lats_ode))),
            "latent_sample_s": round(t_lat, 3),
            "vahr_select_s": round(t_sel, 4),
            "decode_s": round(t_dec, 3),
            "total_s": round(time.time() - t0, 3),
        },
    )
    print(
        f"[Done] Decoded Top-{len(records)} candidates in {time.time() - t0:.1f}s "
        f"(latent={t_lat:.1f}s, VAHR={t_sel:.3f}s, decode={t_dec:.1f}s) -> {ranked_csv}"
    )


if __name__ == "__main__":
    main()
