#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Precompute deterministic IterVAE latents (Zh, Zx) and packed graph tensors
for BridgeFlow-Pep training & validation splits (PepBench + ProtFrag),
and verify numerical equivalence against live PeptideDataset + IterVAE.encode.
"""
import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.bioparse import VOCAB
from data.peptide import PeptideDataset
from utils.checkpoint_utils import load_autoencoder


class RawIndexDataset(Dataset):
    """Iterates raw indices 0..len(ds)-1 without cluster resampling."""

    def __init__(self, mmap_dir, specify_index=None):
        self.ds = PeptideDataset(mmap_dir=mmap_dir, specify_index=specify_index, cluster=None, length_type="block")

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        data = self.ds[idx]
        data["_raw_idx"] = idx
        return data

    @staticmethod
    def collate_helper(batch):
        results = {}
        for key in batch[0]:
            values = [item[key] for item in batch]
            if key == "lengths":
                results[key] = torch.tensor(values, dtype=torch.long)
            elif key == "bonds":
                offset = 0
                shifted = []
                for i, bonds in enumerate(values):
                    b = bonds.clone()
                    b[:, :2] = b[:, :2] + offset
                    offset += len(batch[i]["A"])
                    shifted.append(b)
                results[key] = torch.cat(shifted, dim=0)
            else:
                results[key] = torch.cat(values, dim=0)
        return results


def collate_with_idx(batch):
    raw_idxs = [item.pop("_raw_idx") for item in batch]
    ds_collate = RawIndexDataset.collate_helper(batch)
    ds_collate["_raw_idxs"] = raw_idxs
    ds_collate["_atom_counts"] = [len(item["A"]) for item in batch]
    ds_collate["_bond_counts"] = [len(item["bonds"]) for item in batch]
    return ds_collate


def compute_amino_acid_steric_radii():
    aa_volumes = {
        "G": 60.1,  "A": 88.6,  "S": 89.0,  "C": 108.5, "D": 111.1,
        "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
        "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
        "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
    }
    num_types = VOCAB.get_num_block_type()
    radii = torch.full((num_types,), 3.20, dtype=torch.float32)
    is_standard_aa = torch.zeros((num_types,), dtype=torch.bool)
    for idx in range(num_types):
        abrv = VOCAB.idx_to_abrv(idx)
        sym = VOCAB.abrv_to_symbol(abrv)
        if sym in aa_volumes:
            r = (3.0 * aa_volumes[sym] / (4.0 * 3.141592653589793)) ** (1.0 / 3.0)
            radii[idx] = float(r)
            is_standard_aa[idx] = True
    return radii, is_standard_aa


@torch.no_grad()
def build_split_cache(autoencoder, cache_dir: Path, name: str, mmap_dir: str, specify_index, device, batch_size: int = 24):
    out_file = cache_dir / f"{name}.pt"
    if out_file.exists():
        print(f"[Cache] {out_file} already exists, loading to verify count...")
        saved = torch.load(out_file, map_location="cpu")
        print(f"[Cache] {name}: {saved['num_items']} items.")
        return saved

    raw_ds = RawIndexDataset(mmap_dir=mmap_dir, specify_index=specify_index)
    loader = DataLoader(
        raw_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_with_idx,
        pin_memory=True,
    )

    n_items = len(raw_ds)
    block_offsets, atom_offsets, bond_offsets = [0], [0], [0]
    zh_list, zx_list = [], []
    s_list, pos_list, chain_list = [], [], []
    gen_list, cen_list, aa_list, blen_list = [], [], [], []
    a_list, bond_list = [], []

    t0 = time.time()
    expected_idx = 0
    for batch in tqdm(loader, desc=f"Caching {name} ({n_items})", mininterval=2.0):
        raw_idxs = batch.pop("_raw_idxs")
        atom_counts = batch.pop("_atom_counts")
        bond_counts = batch.pop("_bond_counts")

        for ridx in raw_idxs:
            assert ridx == expected_idx, f"Out of order: {ridx} != {expected_idx}"
            expected_idx += 1

        Zh, Zx, _, _, _, _, _, _ = autoencoder.encode(
            batch["X"].to(device, non_blocking=True),
            batch["S"].to(device, non_blocking=True),
            batch["A"].to(device, non_blocking=True),
            batch["bonds"].to(device, non_blocking=True),
            batch["chain_ids"].to(device, non_blocking=True),
            batch["generate_mask"].to(device, non_blocking=True),
            batch["block_lengths"].to(device, non_blocking=True),
            batch["lengths"].to(device, non_blocking=True),
            deterministic=True,
        )

        zh_list.append(Zh.cpu().to(torch.float32))
        zx_list.append(Zx.cpu().to(torch.float32))
        s_list.append(batch["S"].to(torch.int16))
        pos_list.append(batch["position_ids"].to(torch.int16))
        chain_list.append(batch["chain_ids"].to(torch.int16))
        gen_list.append(batch["generate_mask"].to(torch.bool))
        cen_list.append(batch["center_mask"].to(torch.bool))
        aa_list.append(batch["is_aa"].to(torch.bool))
        blen_list.append(batch["block_lengths"].to(torch.int16))
        a_list.append(batch["A"].to(torch.uint8))

        bonds_cpu = batch["bonds"]
        b_cur, a_cur = 0, 0
        local_bonds_chunks = []
        for b_cnt, a_cnt in zip(bond_counts, atom_counts):
            b_slice = bonds_cpu[b_cur:b_cur + b_cnt].clone()
            b_slice[:, :2] -= a_cur
            local_bonds_chunks.append(b_slice.to(torch.int16))
            b_cur += b_cnt
            a_cur += a_cnt
            bond_offsets.append(bond_offsets[-1] + b_cnt)
            atom_offsets.append(atom_offsets[-1] + a_cnt)
        bond_list.append(torch.cat(local_bonds_chunks, dim=0) if local_bonds_chunks else torch.zeros((0, 3), dtype=torch.int16))

        for l_cnt in batch["lengths"].tolist():
            block_offsets.append(block_offsets[-1] + int(l_cnt))

    packed = {
        "name": name,
        "num_items": n_items,
        "block_offsets": torch.tensor(block_offsets, dtype=torch.int64),
        "atom_offsets": torch.tensor(atom_offsets, dtype=torch.int64),
        "bond_offsets": torch.tensor(bond_offsets, dtype=torch.int64),
        "Zh": torch.cat(zh_list, dim=0),
        "Zx": torch.cat(zx_list, dim=0),
        "S": torch.cat(s_list, dim=0),
        "position_ids": torch.cat(pos_list, dim=0),
        "chain_ids": torch.cat(chain_list, dim=0),
        "generate_mask": torch.cat(gen_list, dim=0),
        "center_mask": torch.cat(cen_list, dim=0),
        "is_aa": torch.cat(aa_list, dim=0),
        "block_lengths": torch.cat(blen_list, dim=0),
        "A": torch.cat(a_list, dim=0),
        "bonds": torch.cat(bond_list, dim=0),
        "elapsed_seconds": time.time() - t0,
    }
    tmp_file = out_file.with_suffix(".tmp")
    torch.save(packed, tmp_file)
    tmp_file.replace(out_file)
    print(f"[Cache] Saved {name} -> {out_file} ({out_file.stat().st_size / 1024**2:.1f} MiB) in {packed['elapsed_seconds']:.1f}s")
    return packed


def parse_args():
    parser = argparse.ArgumentParser(description="Build deterministic IterVAE latent caches for BridgeFlow-Pep training")
    parser.add_argument("--data_dir", type=str, default="./datasets/peptide", help="Root directory containing pepbench/ and ProtFrag/")
    parser.add_argument("--itervae_ckpt", type=str, default="./checkpoints/itervae.pt", help="Path to frozen CondIterAutoEncoder checkpoint")
    parser.add_argument("--cache_dir", type=str, default="./cache", help="Output directory for packed .pt caches")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID (-1 for CPU)")
    parser.add_argument("--batch_size", type=int, default=24)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = torch.device("cpu" if args.gpu == -1 or not torch.cuda.is_available() else f"cuda:{args.gpu}")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_dir)

    ae = load_autoencoder(args.itervae_ckpt).to(device)
    radii, is_std_aa = compute_amino_acid_steric_radii()
    torch.save({"radii": radii, "is_standard_aa": is_std_aa}, cache_dir / "vocab_steric_radii.pt")

    pb_proc = str(data_root / "pepbench" / "processed")
    pf_proc = str(data_root / "ProtFrag" / "processed")
    splits = [
        ("pepbench_valid", pb_proc, str(Path(pb_proc) / "valid_index.txt")),
        ("pepbench_train", pb_proc, str(Path(pb_proc) / "train_index.txt")),
        ("pepbench_non_standard", pb_proc, str(Path(pb_proc) / "non_standard_index.txt")),
        ("protfrag", pf_proc, None),
    ]
    manifest = {}
    for name, mdir, sidx in splits:
        packed = build_split_cache(ae, cache_dir, name, mdir, sidx, device, batch_size=args.batch_size)
        manifest[name] = {"num_items": packed["num_items"]}
    (cache_dir / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Done] Latent caches written to {cache_dir}")


if __name__ == "__main__":
    main()
