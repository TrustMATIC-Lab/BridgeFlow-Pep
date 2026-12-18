#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fast RAM-backed PeptideDataset reading precomputed IterVAE deterministic latents (Zh, Zx)
and exact block/atom/bond tensors. Preserves ClusterResampler and DynamicBatchWrapper semantics 100%.
"""
from typing import Optional
import torch
from utils import register as R
from .resample import ClusterResampler


@R.register("CachedPeptideDataset")
class CachedPeptideDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        cache_path: str,
        cluster: Optional[str] = None,
        length_type: str = "block",
    ) -> None:
        super().__init__()
        self.cache_path = cache_path
        self.packed = torch.load(cache_path, map_location="cpu")
        self.num_items = int(self.packed["num_items"])
        self.block_offsets = self.packed["block_offsets"]
        self.atom_offsets = self.packed["atom_offsets"]
        self.bond_offsets = self.packed["bond_offsets"]

        # Precompute block lengths per item for O(1) DynamicBatchWrapper packing
        self._block_lens = (self.block_offsets[1:] - self.block_offsets[:-1]).tolist()
        self._atom_lens = (self.atom_offsets[1:] - self.atom_offsets[:-1]).tolist()

        self.resampler = ClusterResampler(cluster) if cluster else None
        self.length_type = length_type
        self.dynamic_idxs = list(range(self.num_items))
        self.update_epoch()

    def __len__(self):
        return self.num_items

    def update_epoch(self):
        if self.resampler is not None:
            self.dynamic_idxs = self.resampler(self.num_items)

    def get_len(self, idx: int):
        raw_idx = self.dynamic_idxs[idx]
        if self.length_type == "block":
            return self._block_lens[raw_idx]
        elif self.length_type == "atom":
            return self._atom_lens[raw_idx]
        raise NotImplementedError(f"Unsupported length_type: {self.length_type}")

    def __getitem__(self, idx: int):
        i = self.dynamic_idxs[idx]
        b0, b1 = int(self.block_offsets[i]), int(self.block_offsets[i + 1])
        a0, a1 = int(self.atom_offsets[i]), int(self.atom_offsets[i + 1])
        e0, e1 = int(self.bond_offsets[i]), int(self.bond_offsets[i + 1])

        return {
            "Zh": self.packed["Zh"][b0:b1],
            "Zx": self.packed["Zx"][b0:b1],
            "S": self.packed["S"][b0:b1].long(),
            "position_ids": self.packed["position_ids"][b0:b1].long(),
            "chain_ids": self.packed["chain_ids"][b0:b1].long(),
            "generate_mask": self.packed["generate_mask"][b0:b1],
            "center_mask": self.packed["center_mask"][b0:b1],
            "is_aa": self.packed["is_aa"][b0:b1],
            "block_lengths": self.packed["block_lengths"][b0:b1].long(),
            "A": self.packed["A"][a0:a1].long(),
            "bonds": self.packed["bonds"][e0:e1].long(),
            "lengths": b1 - b0,
        }

    @staticmethod
    def collate_fn(batch):
        results = {}
        for key in batch[0]:
            values = [item[key] for item in batch]
            if key == "lengths":
                results[key] = torch.tensor(values, dtype=torch.long)
            elif key == "bonds":
                offset = 0
                shifted = []
                for item_idx, bonds in enumerate(values):
                    if bonds.numel() > 0:
                        b = bonds.clone()
                        b[:, :2] += offset
                        shifted.append(b)
                    else:
                        shifted.append(bonds)
                    offset += len(batch[item_idx]["A"])
                results[key] = torch.cat(shifted, dim=0)
            else:
                results[key] = torch.cat(values, dim=0)
        return results
