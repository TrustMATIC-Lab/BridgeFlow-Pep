#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared I/O, deterministic seeding, batch repetition, and PDB writing helpers
for BridgeFlow-Pep inference and evaluation.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Tuple

from rdkit import Chem
import torch

from data.base import Summary
from data.bioparse import Complex
from models.LDM.data_utils import OverwriteTask


def atomic_dump_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4]
    return int.from_bytes(digest, "little") % 2147483646 + 1


def move_to(obj, device):
    if torch.is_tensor(obj):
        return obj.detach().to(device)
    if isinstance(obj, dict):
        return {k: move_to(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(move_to(v, device) for v in obj)
    if isinstance(obj, list):
        return [move_to(v, device) for v in obj]
    return obj


def format_target_id(raw_id: str) -> str:
    s = raw_id.split("|")[0]
    return s[:-4] if s.endswith(".pdb") else s.strip(".pdb")


def repeat_single_batch_inputs(batch: Dict[str, torch.Tensor], repeat_times: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """
    Repeat a batch_size=1 collated input `repeat_times` times for batched GPU sampling.
    """
    if repeat_times <= 0:
        raise ValueError(f"repeat_times must be positive, got {repeat_times}")
    lengths = batch["lengths"]
    if lengths.numel() != 1:
        raise ValueError("repeat_single_batch_inputs expects batch_size=1.")

    block_lengths = batch["block_lengths"]
    atom_num = int(block_lengths.sum().item())
    block_num = int(block_lengths.numel())

    repeated = {}
    for key, value in batch.items():
        if not torch.is_tensor(value):
            repeated[key] = value
            continue
        if key == "bonds":
            bond_parts = []
            for i in range(repeat_times):
                cur = value.clone()
                atom_offset = i * atom_num
                cur[:, 0] += atom_offset
                cur[:, 1] += atom_offset
                bond_parts.append(cur)
            repeated[key] = torch.cat(bond_parts, dim=0)
        elif key in {"lengths", "block_lengths", "S", "position_ids", "chain_ids", "generate_mask", "center_mask", "is_aa"}:
            repeated[key] = value.repeat(repeat_times)
        elif key in {"X", "A"}:
            repeated[key] = value.repeat((repeat_times,) + (1,) * (value.dim() - 1))
        else:
            repeated[key] = value if value.dim() == 0 else value.repeat((repeat_times,) + (1,) * (value.dim() - 1))

    return repeated, {"atom_num": atom_num, "block_num": block_num}


def overwrite_complex_pdb(
    cplx: Complex,
    summary: Summary,
    S: list,
    X: list,
    A: list,
    ll: list,
    bonds: tuple,
    intra_bonds: list,
    out_path: str,
    check_validity: bool = False,
    expect_atom_num=None,
):
    """
    Write decoded peptide full-atom coordinates/types back into the full receptor complex PDB.
    """
    task = OverwriteTask(
        cplx=cplx,
        select_indexes=summary.select_indexes,
        generate_mask=summary.generate_mask,
        target_chain_ids=summary.target_chain_ids,
        ligand_chain_ids=summary.ligand_chain_ids,
        S=S,
        X=X,
        A=A,
        ll=ll,
        inter_bonds=bonds,
        intra_bonds=intra_bonds,
        out_path=out_path,
    )
    cplx_out, gen_mol, overwrite_indexes = task.get_overwritten_results(
        check_validity=check_validity,
        expect_atom_num=expect_atom_num,
    )
    if cplx_out is None or gen_mol is None:
        return None

    return {
        "id": summary.id,
        "pmetric": task.get_total_likelihood(),
        "smiles": Chem.MolToSmiles(gen_mol),
        "gen_seq": task.get_generated_seq(),
        "target_chains_ids": summary.target_chain_ids,
        "ligand_chains_ids": summary.ligand_chain_ids,
        "gen_block_idx": overwrite_indexes,
        "gen_pdb": os.path.abspath(out_path),
        "ref_pdb": os.path.abspath(summary.ref_pdb),
    }
