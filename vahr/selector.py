#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Two-Stage Velocity-Aware Hallucination Rejection (VAHR) Selector and
OOM-Safe Selective Full-Atom IterVAE Decoding.
"""
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
import torch

from utils.generation_io import overwrite_complex_pdb, repeat_single_batch_inputs
from .signals import compute_latent_signals_batch

DEFAULT_ODE_SAMPLE_OPT: Dict[str, object] = {
    "num_steps": 100,
    "solver": "euler",
    "unmask_mode": "purity",
    "seq_temp": 0.80,
    "vae_seq_fusion_weight": 0.75,
}

DEFAULT_SDE_SAMPLE_OPT: Dict[str, object] = {
    "num_steps": 100,
    "solver": "euler",
    "unmask_mode": "purity",
    "seq_temp": 0.80,
    "stochastic_eta": 0.45,
    "remask_eta": 0.20,
    "time_grid": "dense_end",
    "vae_seq_fusion_weight": 0.75,
}


def slice_single_latent(dpack: dict, slot: int, atom_num: int, block_num: int) -> dict:
    a0, a1 = slot * atom_num, (slot + 1) * atom_num
    b0, b1 = slot * block_num, (slot + 1) * block_num
    bonds = dpack["bonds"]
    bmask = (bonds[:, 0] >= a0) & (bonds[:, 0] < a1) & (bonds[:, 1] >= a0) & (bonds[:, 1] < a1)
    lbonds = bonds[bmask].clone()
    lbonds[:, 0] -= a0
    lbonds[:, 1] -= a0
    return {
        "X": dpack["X"][a0:a1].detach().cpu(),
        "S": dpack["S"][b0:b1].detach().cpu(),
        "A": dpack["A"][a0:a1].detach().cpu(),
        "bonds": lbonds.detach().cpu(),
        "position_ids": dpack["position_ids"][b0:b1].detach().cpu(),
        "chain_ids": dpack["chain_ids"][b0:b1].detach().cpu(),
        "generate_mask": dpack["generate_mask"][b0:b1].detach().cpu(),
        "block_lengths": dpack["block_lengths"][b0:b1].detach().cpu(),
        "lengths": dpack["lengths"][slot:slot + 1].detach().cpu(),
        "is_aa": dpack["is_aa"][b0:b1].detach().cpu(),
        "H_gen": dpack["H_gen"][b0:b1].detach().cpu(),
        "X_unnorm": dpack["X_unnorm"][b0:b1].detach().cpu(),
        "S_joint_logits": dpack["S_joint_logits"][b0:b1].detach().cpu(),
    }


def collate_latents_to_device(items: List[dict], device: torch.device) -> dict:
    atom_offset = 0
    bonds_all = []
    for it in items:
        if it["bonds"].numel() > 0:
            b = it["bonds"].clone()
            b[:, :2] += atom_offset
            bonds_all.append(b)
        else:
            bonds_all.append(it["bonds"])
        atom_offset += it["A"].shape[0]
    keys = [
        "X", "S", "A", "position_ids", "chain_ids", "generate_mask",
        "block_lengths", "lengths", "is_aa", "H_gen", "X_unnorm", "S_joint_logits",
    ]
    out = {k: torch.cat([it[k] for it in items], dim=0).to(device) for k in keys}
    out["bonds"] = torch.cat(bonds_all, dim=0).to(device)
    return out


def vahr_hybrid_select(
    sigs_ode: List[dict],
    sigs_sde: List[dict],
    coords_all: List[np.ndarray],
    k_select: int = 100,
    w_pack: float = 0.30,
    pool_frac: float = 0.60,
    direct_frac: float = 0.65,
    n_clusters: int = 12,
) -> Tuple[List[int], List[float]]:
    """
    Two-stage training-free VAHR pre-decode trajectory screening:
      - Stage A (Dynamical Hallucination Gate): Ranks late-stage second-order velocity curvature
        `s_vel_curv` (0.55) and endpoint drift `s_x1_drift` (0.45) within ODE and Flow-SDE pools,
        penalizes severe latent steric/chain violations, and retains the top `pool_frac` stable pool.
      - Stage B (Interface Packing & Cluster-Stratified Selection): Combines trajectory stability with
        Chothia-radius interface packing (`s_pack_ene`, 0.70) and learned hotspot contact
        scoring (`s_contact_pen`, 0.30), selecting `direct_frac` directly for blind Top-K enrichment
        and `1 - direct_frac` via hierarchical conformer cluster round-robin for structural diversity.
    """
    n_ode = len(sigs_ode)
    n_sde = len(sigs_sde)
    all_sigs = list(sigs_ode) + list(sigs_sde)
    N = len(all_sigs)
    if N == 0:
        return [], []
    k_select = min(k_select, N)

    rank_parts_curv = []
    rank_parts_x1d = []
    if n_ode > 0:
        rank_parts_curv.append(rankdata([s["s_vel_curv"] for s in sigs_ode], method="average") / n_ode)
        rank_parts_x1d.append(rankdata([s["s_x1_drift"] for s in sigs_ode], method="average") / n_ode)
    if n_sde > 0:
        rank_parts_curv.append(rankdata([s["s_vel_curv"] for s in sigs_sde], method="average") / n_sde)
        rank_parts_x1d.append(rankdata([s["s_x1_drift"] for s in sigs_sde], method="average") / n_sde)

    rcurv = np.concatenate(rank_parts_curv)
    rx1d = np.concatenate(rank_parts_x1d)
    rpack = rankdata([s["s_pack_ene"] for s in all_sigs], method="average") / N
    rcont = rankdata([s["s_contact_pen"] for s in all_sigs], method="average") / N
    clash_v = np.array([s["s_clash_lat"] for s in all_sigs])
    chain_v = np.array([s["s_chain_viol"] for s in all_sigs])

    r_geo = 0.55 * rcurv + 0.45 * rx1d
    r_gate = r_geo + (clash_v > 0.025).astype(float) * 2.0 + (chain_v > 0.015).astype(float) * 2.0
    m_keep = min(N, max(k_select + 5, int(round(N * pool_frac))))
    stable_pool = np.argsort(r_gate)[:m_keep]

    r_aff = 0.70 * rpack + 0.30 * rcont
    q_all = (1.0 - w_pack) * r_geo + w_pack * r_aff
    stable_sorted = sorted(stable_pool.tolist(), key=lambda i: q_all[i])

    n_dir = min(len(stable_sorted), int(round(k_select * direct_frac)))
    selected = list(stable_sorted[:n_dir])
    chosen = set(selected)

    if len(selected) < k_select and len(stable_pool) > 1:
        arr = np.asarray([coords_all[i] for i in stable_pool], dtype=np.float64)
        diff = arr[:, None, :, :] - arr[None, :, :, :]
        rmsd_mat = np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))
        np.fill_diagonal(rmsd_mat, 0.0)
        Z = linkage(squareform(rmsd_mat, checks=False), method="average")
        cids = fcluster(Z, t=min(n_clusters, len(stable_pool)), criterion="maxclust")
        buckets = {}
        for li, cid in enumerate(cids):
            oi = int(stable_pool[li])
            if oi not in chosen:
                buckets.setdefault(int(cid), []).append(oi)
        for cid in buckets:
            buckets[cid].sort(key=lambda idx: q_all[idx])
        scids = sorted(buckets.keys(), key=lambda cid: q_all[buckets[cid][0]])
        ptr = {c: 0 for c in scids}
        while len(selected) < k_select:
            added = False
            for cid in scids:
                if ptr[cid] < len(buckets[cid]):
                    selected.append(buckets[cid][ptr[cid]])
                    ptr[cid] += 1
                    added = True
                    if len(selected) == k_select:
                        break
            if not added:
                break

    selected.sort(key=lambda idx: q_all[idx])
    return selected, [float(q_all[idx]) for idx in selected]


@torch.no_grad()
def sample_latent_pool(
    model,
    single_batch: dict,
    sample_opt: dict,
    n_total: int,
    bs_init: int = 70,
    last_L: int = 20,
):
    if n_total <= 0:
        return [], [], []
    atom_num = int(single_batch["block_lengths"].sum().item())
    block_num = int(single_batch["block_lengths"].numel())
    sigs_all, coords_all, lats_all = [], [], []
    produced = 0
    bs_cur = max(1, int(bs_init))
    while produced < n_total:
        cur = min(bs_cur, n_total - produced)
        repeated, _ = repeat_single_batch_inputs(single_batch, cur)
        try:
            sigs, lcoords, dpack = compute_latent_signals_batch(model, repeated, sample_opt, last_L=last_L)
        except torch.cuda.OutOfMemoryError:
            del repeated
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if bs_cur == 1:
                raise
            bs_cur = max(1, bs_cur // 2)
            continue
        for slot in range(cur):
            sigs_all.append(sigs[slot])
            coords_all.append(lcoords[slot])
            lats_all.append(slice_single_latent(dpack, slot, atom_num, block_num))
        produced += cur
        del repeated, dpack
    return sigs_all, coords_all, lats_all


@torch.no_grad()
def decode_selected_latents(
    model,
    selected_latents: List[dict],
    raw_cplx,
    summary,
    cand_dir: Path,
    vahr_scores: List[float],
    seed: int = 9,
    method_name: str = "BridgeFlow-Pep+VAHR",
    bs_init: int = 25,
    n_iter: int = 10,
    device: Optional[torch.device] = None,
) -> List[dict]:
    cand_dir = Path(cand_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = next(model.parameters()).device
    records = []
    K = len(selected_latents)
    done = 0
    bs_cur = max(1, int(bs_init))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    while done < K:
        cur = min(bs_cur, K - done)
        batch_lat = collate_latents_to_device(selected_latents[done:done + cur], device=device)
        try:
            decoded = model.autoencoder.generate(
                X=batch_lat["X"],
                S=batch_lat["S"],
                A=batch_lat["A"],
                bonds=batch_lat["bonds"],
                position_ids=batch_lat["position_ids"],
                chain_ids=batch_lat["chain_ids"],
                generate_mask=batch_lat["generate_mask"],
                block_lengths=batch_lat["block_lengths"],
                lengths=batch_lat["lengths"],
                is_aa=batch_lat["is_aa"],
                given_latent=(batch_lat["H_gen"], batch_lat["X_unnorm"], batch_lat["S_joint_logits"], None),
                n_iter=n_iter,
                topo_generate_mask=batch_lat["generate_mask"],
                discrete_type=True,
            )
        except torch.cuda.OutOfMemoryError:
            del batch_lat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if bs_cur == 1:
                raise
            bs_cur = max(1, bs_cur // 2)
            continue
        if len(decoded) == 5:
            decoded = (*decoded, [[None for _ in seq] for seq in decoded[0]])
        for slot in range(cur):
            n = done + slot
            pdb_out = str((cand_dir / f"{n}.pdb").resolve())
            pieces = [part[slot] for part in decoded]
            rec = overwrite_complex_pdb(deepcopy(raw_cplx), deepcopy(summary), *pieces, pdb_out, check_validity=False)
            rec["pmetric"] = float(vahr_scores[n])
            rec["n"] = n
            rec["seed"] = int(seed)
            rec["method"] = method_name
            records.append(rec)
        done += cur
        del batch_lat, decoded
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records
