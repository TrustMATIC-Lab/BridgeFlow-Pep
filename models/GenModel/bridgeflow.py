#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BridgeFlow-Pep: Physics-Aware Multimodal Latent Flow Matching with
Size-Aware Anisotropic Interface Physics (AIP) and Dual-Consistency Sequence Fusion.
"""
import math
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean

from data.bioparse import VOCAB
from utils.checkpoint_utils import DEFAULT_ITERVAE_CONFIG, load_autoencoder
from utils.gnn_utils import length_to_batch_id, std_conserve_scatter_mean, variadic_meshgrid
from utils.nn_utils import SinusoidalPositionEmbedding, SinusoidalTimeEmbeddings
from utils.oom_decorator import oom_decorator
import utils.register as R

from ..IterVAE.model import CondIterAutoEncoder
from ..modules.create_net import create_net
from ..modules.nn import GINEConv, MLP


def _default_steric_radii(num_types: int) -> torch.Tensor:
    aa_volumes = {
        "G": 60.1,  "A": 88.6,  "S": 89.0,  "C": 108.5, "D": 111.1,
        "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
        "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
        "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
    }
    radii = torch.full((num_types,), 3.20, dtype=torch.float32)
    for idx in range(num_types):
        abrv = VOCAB.idx_to_abrv(idx)
        sym = VOCAB.abrv_to_symbol(abrv)
        if sym in aa_volumes:
            radii[idx] = float((3.0 * aa_volumes[sym] / (4.0 * math.pi)) ** (1.0 / 3.0))
    return radii


class BridgeFlowNet(nn.Module):
    """
    SE(3)-equivariant multimodal network taking (H_t, X_t, S_t, cond_embedding, t)
    and outputting:
      - u_H: [N, latent_size] semantic velocity (zero on pocket)
      - u_X: [N, 3] SO(3)-equivariant, translation-invariant spatial velocity (zero on pocket)
      - S_logits: [N, num_type] clean residue / block type logits
      - node_h: [N, hidden_size] invariant node representation for interface contact head
    """

    def __init__(
        self,
        latent_size: int,
        hidden_size: int = 512,
        encoder_type: str = "EPT",
        encoder_opt: Optional[dict] = None,
        num_type: int = VOCAB.get_num_block_type(),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.latent_size = latent_size
        self.hidden_size = hidden_size
        self.num_type = num_type
        self.mask_token_id = num_type
        self.encoder_type = encoder_type
        self.dropout_rate = float(dropout)

        encoder_opt = dict(encoder_opt or {})
        encoder_opt.setdefault("n_layers", 6)
        encoder_opt.setdefault("n_rbf", 64)
        encoder_opt.setdefault("cutoff", 3.0)
        encoder_opt.setdefault("n_head", 8)
        encoder_opt.setdefault("use_edge_feat", True)
        encoder_opt.setdefault("pre_norm", True)
        encoder_opt.setdefault("vector_act", "layernorm")
        self.encoder_opt = dict(encoder_opt)

        edge_embed_size = hidden_size // 4
        self.time_embedding = SinusoidalTimeEmbeddings(hidden_size)
        self.type_embedding = nn.Embedding(num_type + 1, hidden_size)
        self.role_embedding = nn.Embedding(2, hidden_size)  # 0 = fixed pocket, 1 = generated peptide
        self.edge_embedding = nn.Embedding(2, edge_embed_size)

        self.input_mlp = MLP(
            latent_size + hidden_size * 3,
            hidden_size,
            hidden_size,
            3,
            dropout=dropout,
        )
        self.encoder = create_net(encoder_type, hidden_size, edge_embed_size, encoder_opt)

        self.h_vel_head = nn.Sequential(
            nn.Linear(hidden_size + latent_size, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, latent_size),
        )

        self.s_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_type),
        )

        self.contact_head = nn.Sequential(
            nn.Linear(hidden_size * 2 + 1, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(
        self,
        H_t: torch.Tensor,
        X_t: torch.Tensor,
        S_t: torch.Tensor,
        cond_embedding: torch.Tensor,
        edges: torch.Tensor,
        edge_types: torch.Tensor,
        generate_mask: torch.Tensor,
        batch_ids: torch.Tensor,
        t_node: torch.Tensor,
    ):
        t_emb = self.time_embedding(t_node)
        s_emb = self.type_embedding(S_t.clamp(min=0, max=self.mask_token_id))
        role_emb = self.role_embedding(generate_mask.long())

        in_feat = torch.cat([H_t, cond_embedding, t_emb, s_emb + role_emb], dim=-1)
        in_feat = self.input_mlp(in_feat)
        edge_emb = self.edge_embedding(edge_types)
        block_ids = torch.arange(in_feat.shape[0], device=in_feat.device)

        node_h, next_X = self.encoder(in_feat, X_t, block_ids, batch_ids, edges, edge_emb)

        u_X = next_X - X_t
        u_H = self.h_vel_head(torch.cat([node_h, H_t], dim=-1)) - H_t
        S_logits = self.s_head(node_h)

        gen_mask_col = generate_mask[:, None]
        u_X = torch.where(gen_mask_col, u_X, torch.zeros_like(u_X))
        u_H = torch.where(gen_mask_col, u_H, torch.zeros_like(u_H))

        return u_H, u_X, S_logits, node_h


class BridgeFlowGenerator(nn.Module):
    def __init__(
        self,
        latent_size: int,
        hidden_size: int = 512,
        encoder_type: str = "EPT",
        encoder_opt: Optional[dict] = None,
        dropout: float = 0.0,
        coord_std: float = 10.0,
        aip_weight: float = 0.5,
        chain_weight: float = 0.25,
        inter_dist_weight: float = 0.45,
        steric_clash_weight: float = 0.30,
        contact_bce_weight: float = 0.15,
        hotspot_boost: float = 2.5,
        steric_scale: float = 0.68,
        steric_radii_path: Optional[str] = None,
        stratified_t: bool = True,
    ):
        super().__init__()
        self.num_type = VOCAB.get_num_block_type()
        self.mask_token_id = self.num_type
        self.coord_std = float(coord_std)
        self.aip_weight = float(aip_weight)
        self.chain_weight = float(chain_weight)
        self.inter_dist_weight = float(inter_dist_weight)
        self.steric_clash_weight = float(steric_clash_weight)
        self.contact_bce_weight = float(contact_bce_weight)
        self.hotspot_boost = float(hotspot_boost)
        self.steric_scale = float(steric_scale)
        self.stratified_t = bool(stratified_t)

        self.net = BridgeFlowNet(
            latent_size=latent_size,
            hidden_size=hidden_size,
            encoder_type=encoder_type,
            encoder_opt=encoder_opt,
            num_type=self.num_type,
            dropout=dropout,
        )

        if steric_radii_path and os.path.exists(steric_radii_path):
            saved = torch.load(steric_radii_path, map_location="cpu")
            radii = saved["radii"].float()
        else:
            radii = _default_steric_radii(self.num_type)
        self.register_buffer("steric_radii", radii)
        self.register_buffer("aa_mask_bool", torch.tensor(VOCAB.aa_mask, dtype=torch.bool))

    @torch.no_grad()
    def _get_edges(self, chain_ids: torch.Tensor, batch_ids: torch.Tensor, lengths: torch.Tensor):
        idx = torch.arange(batch_ids.shape[0], device=batch_ids.device)
        row, col = variadic_meshgrid(input1=idx, size1=lengths, input2=idx, size2=lengths)
        is_intra = chain_ids[row] == chain_ids[col]
        is_inter = ~is_intra
        intra_edges = torch.stack([row[is_intra], col[is_intra]], dim=0)
        inter_edges = torch.stack([row[is_inter], col[is_inter]], dim=0)
        edges = torch.cat([intra_edges, inter_edges], dim=-1)
        edge_types = torch.cat(
            [torch.zeros_like(intra_edges[0]), torch.ones_like(inter_edges[0])], dim=0
        )
        return edges, edge_types

    def _sample_timesteps(self, batch_size: int, device: torch.device, deterministic_eval: bool = False):
        if deterministic_eval:
            u = (torch.arange(batch_size, device=device, dtype=torch.float32) + 0.5) / batch_size
            return u
        if self.stratified_t and batch_size > 1:
            offsets = torch.arange(batch_size, device=device, dtype=torch.float32)
            u = (offsets + torch.rand(batch_size, device=device)) / batch_size
            perm = torch.randperm(batch_size, device=device)
            return u[perm]
        return torch.rand(batch_size, device=device)

    def _compute_aip_loss(
        self,
        X_1: torch.Tensor,
        X1_hat: torch.Tensor,
        S_1: torch.Tensor,
        S_logits: torch.Tensor,
        node_h: torch.Tensor,
        position_ids: torch.Tensor,
        chain_ids: torch.Tensor,
        generate_mask: torch.Tensor,
        edges: torch.Tensor,
        t_node: torch.Tensor,
    ):
        """
        Size-Aware Anisotropic Interface Physics (AIP) Loss on predicted clean endpoints (in Angstroms).
        """
        zero = X_1.new_tensor(0.0)
        row, col = edges[0], edges[1]
        pair_mask = generate_mask[row] & (row != col)
        if not pair_mask.any():
            return zero, zero, zero, zero

        i = row[pair_mask]
        j = col[pair_mask]

        R_pred = X1_hat * self.coord_std
        R_gt = X_1 * self.coord_std

        diff_pred = R_pred[i] - R_pred[j]
        diff_gt = R_gt[i] - R_gt[j]
        d_pred = torch.sqrt((diff_pred * diff_pred).sum(dim=-1) + 1e-8)
        d_gt = torch.sqrt((diff_gt * diff_gt).sum(dim=-1) + 1e-8)

        w_t = 0.15 + 0.85 * (t_node[i] ** 2)

        same_chain = chain_ids[i] == chain_ids[j]
        pos_diff = (position_ids[i] - position_ids[j]).abs()
        is_adj_pep = same_chain & generate_mask[j] & (pos_diff == 1)

        if is_adj_pep.any():
            chain_err = F.smooth_l1_loss(d_pred[is_adj_pep], d_gt[is_adj_pep], beta=0.5, reduction="none")
            loss_chain = (chain_err * w_t[is_adj_pep]).mean()
        else:
            loss_chain = zero

        is_local = d_gt < 10.0
        if is_local.any():
            is_pocket_j = ~generate_mask[j]
            is_hotspot = is_pocket_j & (d_gt < 8.0)
            pair_w = torch.where(is_hotspot, self.hotspot_boost, 1.0) * w_t
            dist_err = F.smooth_l1_loss(d_pred[is_local], d_gt[is_local], beta=0.5, reduction="none")
            loss_dist = (dist_err * pair_w[is_local]).sum() / (pair_w[is_local].sum() + 1e-8)
        else:
            loss_dist = zero

        is_cross_cand = (~generate_mask[j]) & (d_gt < 16.0)
        if is_cross_cand.any():
            ci, cj = i[is_cross_cand], j[is_cross_cand]
            c_in = torch.cat([node_h[ci], node_h[cj], (d_pred[is_cross_cand] / 10.0).unsqueeze(-1)], dim=-1)
            c_logits = self.net.contact_head(c_in).squeeze(-1)
            c_target = (d_gt[is_cross_cand] < 8.0).float()
            pos_w = X_1.new_tensor(2.0)
            loss_contact = F.binary_cross_entropy_with_logits(c_logits, c_target, pos_weight=pos_w)
        else:
            loss_contact = zero

        non_adj = ~(same_chain & (pos_diff <= 1))
        clash_scope = non_adj & ((d_gt < 12.0) | (d_pred < 6.0))
        if clash_scope.any():
            S_probs = F.softmax(S_logits, dim=-1)
            r_pep = torch.matmul(S_probs, self.steric_radii)
            r_poc = self.steric_radii[S_1.clamp(min=0, max=self.num_type - 1)]
            r_eff = torch.where(generate_mask, r_pep, r_poc)

            si, sj = i[clash_scope], j[clash_scope]
            d_safe = torch.minimum(
                self.steric_scale * (r_eff[si] + r_eff[sj]),
                d_gt[clash_scope] - 0.25,
            ).clamp(min=2.8)
            viol = F.relu(d_safe - d_pred[clash_scope])
            loss_clash = ((viol * viol) * w_t[clash_scope]).mean()
        else:
            loss_clash = zero

        return loss_chain, loss_dist, loss_clash, loss_contact

    def forward(
        self,
        H_1: torch.Tensor,
        X_1: torch.Tensor,
        S_1: torch.Tensor,
        cond_embedding: torch.Tensor,
        position_ids: torch.Tensor,
        chain_ids: torch.Tensor,
        generate_mask: torch.Tensor,
        lengths: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ):
        device = H_1.device
        batch_ids = length_to_batch_id(lengths)
        batch_size = int(batch_ids.max().item()) + 1

        if t is None:
            t_batch = self._sample_timesteps(batch_size, device, deterministic_eval=not self.training)
        else:
            t_batch = t.view(-1)

        t_node = t_batch[batch_ids]
        t_col = t_node[:, None]
        gen_col = generate_mask[:, None]

        X_0 = torch.randn_like(X_1)
        H_0 = torch.randn_like(H_1)
        X_t = torch.where(gen_col, (1.0 - t_col) * X_0 + t_col * X_1, X_1)
        H_t = torch.where(gen_col, (1.0 - t_col) * H_0 + t_col * H_1, H_1)
        uX_target = X_1 - X_0
        uH_target = H_1 - H_0

        keep_clean = torch.rand_like(t_node) < t_node
        S_pep_noisy = torch.where(keep_clean, S_1, torch.full_like(S_1, self.mask_token_id))
        S_t = torch.where(generate_mask, S_pep_noisy, S_1)

        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)
        uH_pred, uX_pred, S_logits, node_h = self.net(
            H_t, X_t, S_t, cond_embedding, edges, edge_types, generate_mask, batch_ids, t_node
        )

        X1_hat = X_t + (1.0 - t_col) * uX_pred

        loss_X = ((uX_pred[generate_mask] - uX_target[generate_mask]) ** 2).sum(dim=-1).mean()
        loss_H = ((uH_pred[generate_mask] - uH_target[generate_mask]) ** 2).sum(dim=-1).mean()

        is_masked_pep = generate_mask & (S_t == self.mask_token_id)
        ce_all = F.cross_entropy(S_logits[generate_mask], S_1[generate_mask], reduction="none")
        pep_weights = torch.where(is_masked_pep[generate_mask], 1.0, 0.25)
        loss_S = (ce_all * pep_weights).sum() / (pep_weights.sum() + 1e-8)

        loss_chain, loss_dist, loss_clash, loss_contact = self._compute_aip_loss(
            X_1=X_1,
            X1_hat=X1_hat,
            S_1=S_1,
            S_logits=S_logits,
            node_h=node_h,
            position_ids=position_ids,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            edges=edges,
            t_node=t_node,
        )

        loss_aip = (
            self.aip_weight
            * (
                self.chain_weight * loss_chain
                + self.inter_dist_weight * loss_dist
                + self.steric_clash_weight * loss_clash
            )
            + self.contact_bce_weight * loss_contact
        )

        return {
            "X": loss_X,
            "H": loss_H,
            "X_plus_H": loss_X + loss_H,
            "S": loss_S,
            "AIP": loss_aip,
            "chain": loss_chain,
            "inter_dist": loss_dist,
            "clash": loss_clash,
            "contact": loss_contact,
        }

    def _mask_aa_logits(self, S_logits: torch.Tensor, is_aa: torch.Tensor) -> torch.Tensor:
        non_aa_mask = (~self.aa_mask_bool)[None, :] & is_aa[:, None]
        return S_logits.masked_fill(non_aa_mask, float("-inf"))

    @torch.no_grad()
    def sample(
        self,
        H_ctx: torch.Tensor,
        X_ctx: torch.Tensor,
        S_ctx: torch.Tensor,
        cond_embedding: torch.Tensor,
        chain_ids: torch.Tensor,
        generate_mask: torch.Tensor,
        lengths: torch.Tensor,
        is_aa: torch.Tensor,
        num_steps: int = 100,
        solver: str = "euler",
        unmask_mode: str = "purity",
        seq_temp: float = 1.0,
        purity_noise: float = 0.05,
        remask_eta: float = 0.0,
        unmask_start: float = 0.0,
        unmask_power: float = 1.0,
        final_masked_s: bool = False,
        stochastic_eta: float = 0.0,
        sde_t_min: float = 0.15,
        sde_t_max: float = 0.78,
        time_grid: str = "uniform",
        return_intermediates: bool = False,
        pbar: bool = False,
    ):
        """
        Co-evolutionary multimodal latent flow sampling (supports deterministic ODE and annealed Flow-SDE).
        """
        device = H_ctx.device
        batch_ids = length_to_batch_id(lengths)
        batch_size = int(batch_ids.max().item()) + 1
        gen_col = generate_mask[:, None]

        X_t = torch.where(gen_col, torch.randn_like(X_ctx), X_ctx)
        H_t = torch.where(gen_col, torch.randn_like(H_ctx), H_ctx)
        S_t = torch.where(generate_mask, torch.full_like(S_ctx, self.mask_token_id), S_ctx)

        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)
        if time_grid == "dense_end" and num_steps >= 40:
            n1 = int(round(num_steps * 0.60))
            n2 = num_steps - n1
            t_part1 = torch.linspace(0.0, 0.75, n1 + 1, device=device)[:-1]
            t_part2 = torch.linspace(0.75, 1.0, n2 + 1, device=device)
            times = torch.cat([t_part1, t_part2], dim=0)
        else:
            times = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        traj = [] if return_intermediates else None

        pep_counts = torch.bincount(batch_ids[generate_mask], minlength=batch_size)

        last_S_logits = None
        for k in range(num_steps):
            t = times[k]
            s = times[k + 1]
            dt = s - t
            t_node = t.expand(batch_ids.shape[0])

            u_H, u_X, S_logits, node_h = self.net(
                H_t, X_t, S_t, cond_embedding, edges, edge_types, generate_mask, batch_ids, t_node
            )

            if solver == "heun" and k < num_steps - 1:
                X_mid = torch.where(gen_col, X_t + dt * u_X, X_ctx)
                H_mid = torch.where(gen_col, H_t + dt * u_H, H_ctx)
                s_node = s.expand(batch_ids.shape[0])
                u_H2, u_X2, S_logits2, _ = self.net(
                    H_mid, X_mid, S_t, cond_embedding, edges, edge_types, generate_mask, batch_ids, s_node
                )
                X_next = X_t + 0.5 * dt * (u_X + u_X2)
                H_next = H_t + 0.5 * dt * (u_H + u_H2)
                S_logits = 0.5 * (S_logits + S_logits2)
            else:
                X_next = X_t + dt * u_X
                H_next = H_t + dt * u_H

            X_1_hat = torch.where(gen_col, X_t + (1.0 - t) * u_X, X_ctx)
            H_1_hat = torch.where(gen_col, H_t + (1.0 - t) * u_H, H_ctx)
            t_val = float(t.item())
            if stochastic_eta > 0.0 and (sde_t_min <= t_val <= sde_t_max) and k < num_steps - 1:
                rho = min(0.95, float(stochastic_eta) * math.sqrt(float(dt.item())))
                c_keep = math.sqrt(max(0.0, 1.0 - rho * rho))
                X_0_tilde = c_keep * (X_t - t * u_X) + rho * torch.randn_like(X_t)
                H_0_tilde = c_keep * (H_t - t * u_H) + rho * torch.randn_like(H_t)
                X_next = (1.0 - s) * X_0_tilde + s * X_1_hat
                H_next = (1.0 - s) * H_0_tilde + s * H_1_hat
            X_t = torch.where(gen_col, X_next, X_ctx)
            H_t = torch.where(gen_col, H_next, H_ctx)

            masked_logits = self._mask_aa_logits(S_logits, is_aa)
            last_S_logits = masked_logits
            probs = F.softmax(masked_logits / max(seq_temp, 1e-4), dim=-1)

            if unmask_mode == "none":
                pass
            elif k == num_steps - 1:
                S_pep_final = torch.argmax(probs, dim=-1)
                S_t = torch.where(generate_mask, S_pep_final, S_ctx)
            elif unmask_mode == "purity":
                s_val = float(s.item())
                if s_val <= unmask_start:
                    sched_frac = 0.0
                else:
                    sched_frac = ((s_val - unmask_start) / max(1.0 - unmask_start, 1e-6)) ** unmask_power
                max_prob, _ = probs.max(dim=-1)
                purity = max_prob + purity_noise * torch.rand_like(max_prob)
                S_new = S_t.clone()
                for b in range(batch_size):
                    n_pep = int(pep_counts[b].item())
                    if n_pep == 0:
                        continue
                    target_unmasked = int(round(n_pep * sched_frac))
                    pep_idx = torch.nonzero((batch_ids == b) & generate_mask, as_tuple=False).squeeze(-1)
                    if remask_eta > 0.0 and (sde_t_min <= t_val <= sde_t_max):
                        unmasked_local = S_new[pep_idx] != self.mask_token_id
                        remask_draw = torch.rand_like(unmasked_local, dtype=torch.float32) < (remask_eta * float(dt.item()))
                        S_new[pep_idx[unmasked_local & remask_draw]] = self.mask_token_id
                    cur_unmasked = int((S_new[pep_idx] != self.mask_token_id).sum().item())
                    need = target_unmasked - cur_unmasked
                    if need > 0:
                        still_masked = pep_idx[S_new[pep_idx] == self.mask_token_id]
                        if still_masked.numel() > 0:
                            k_pick = min(need, still_masked.numel())
                            top_local = torch.topk(purity[still_masked], k=k_pick, largest=True).indices
                            chosen = still_masked[top_local]
                            sampled_cls = torch.multinomial(probs[chosen], num_samples=1).squeeze(-1)
                            S_new[chosen] = sampled_cls
                S_t = torch.where(generate_mask, S_new, S_ctx)
            else:
                if float(s.item()) > unmask_start:
                    t_eff = max(0.0, (float(t.item()) - unmask_start) / max(1.0 - unmask_start, 1e-6))
                    s_eff = min(1.0, (float(s.item()) - unmask_start) / max(1.0 - unmask_start, 1e-6))
                    p_unmask = min(1.0, max(0.0, (s_eff - t_eff) / max(1.0 - t_eff, 1e-6)))
                    is_masked = generate_mask & (S_t == self.mask_token_id)
                    do_unmask = is_masked & (torch.rand_like(t_node) < p_unmask)
                    if do_unmask.any():
                        chosen_idx = torch.nonzero(do_unmask, as_tuple=False).squeeze(-1)
                        sampled_cls = torch.multinomial(probs[chosen_idx], num_samples=1).squeeze(-1)
                        S_t = S_t.clone()
                        S_t[chosen_idx] = sampled_cls

            if return_intermediates:
                step_rec = {
                    "t": float(s.item()),
                    "X_t": X_t.detach().cpu(),
                    "H_t": H_t.detach().cpu(),
                    "X1_hat": X_1_hat.detach().cpu(),
                    "H1_hat": H_1_hat.detach().cpu(),
                    "u_X": u_X.detach().cpu(),
                    "S_t": S_t.detach().cpu(),
                }
                if k == num_steps - 1:
                    step_rec["node_h"] = node_h.detach()
                traj.append(step_rec)

        if final_masked_s or unmask_mode == "none":
            S_all_mask = torch.where(generate_mask, torch.full_like(S_ctx, self.mask_token_id), S_ctx)
            t_final = H_t.new_full((batch_ids.shape[0],), 0.90)
            _, _, S_clean_logits, _ = self.net(
                H_t, X_t, S_all_mask, cond_embedding, edges, edge_types, generate_mask, batch_ids, t_final
            )
            last_S_logits = self._mask_aa_logits(S_clean_logits, is_aa)

        if return_intermediates:
            return X_t, H_t, last_S_logits, traj
        return X_t, H_t, last_S_logits, None


@R.register("BridgeFlowMolDesign")
class BridgeFlowMolDesign(nn.Module):
    def __init__(
        self,
        autoencoder_ckpt: Optional[str] = None,
        autoencoder_config: Optional[Dict[str, Any]] = None,
        latent_deterministic: bool = True,
        hidden_size: int = 512,
        h_loss_weight: float = 1.0,
        s_loss_weight: float = 0.25,
        std: float = 10.0,
        is_aa_corrupt_ratio: float = 0.1,
        vae_seq_fusion_weight: float = 0.5,
        generator_opt: Optional[dict] = None,
    ):
        super().__init__()
        self.latent_deterministic = latent_deterministic
        self.hidden_size = int(hidden_size)
        self.h_loss_weight = float(h_loss_weight)
        self.s_loss_weight = float(s_loss_weight)
        self.is_aa_corrupt_ratio = float(is_aa_corrupt_ratio)
        self.vae_seq_fusion_weight = float(vae_seq_fusion_weight)
        self.register_buffer("std", torch.tensor(float(std), dtype=torch.float32))

        self._autoencoder_config = dict(autoencoder_config or DEFAULT_ITERVAE_CONFIG)
        if autoencoder_ckpt is not None:
            self.autoencoder: CondIterAutoEncoder = load_autoencoder(autoencoder_ckpt, map_location="cpu")
        else:
            self.autoencoder = CondIterAutoEncoder(**self._autoencoder_config)
            for param in self.autoencoder.parameters():
                param.requires_grad = False
            self.autoencoder.eval()

        latent_size = self.autoencoder.latent_size
        self.bond_embed = nn.Embedding(5, hidden_size)
        self.atom_embed = nn.Embedding(VOCAB.get_num_atom_type(), hidden_size)
        self.topo_gnn = GINEConv(hidden_size, hidden_size, hidden_size, hidden_size)
        self.position_encoding = SinusoidalPositionEmbedding(hidden_size)
        self.is_aa_embed = nn.Embedding(2, hidden_size)
        self.cond_mlp = MLP(
            input_size=3 * hidden_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            n_layers=3,
            dropout=0.1,
        )

        generator_opt = dict(generator_opt or {})
        generator_opt.setdefault("coord_std", float(std))
        self._generator_opt = {k: v for k, v in generator_opt.items() if k != "steric_radii_path"}
        self.gen = BridgeFlowGenerator(
            latent_size=latent_size,
            hidden_size=hidden_size,
            **generator_opt,
        )

    def get_export_config(self) -> Dict[str, Any]:
        return {
            "autoencoder_ckpt": None,
            "autoencoder_config": dict(getattr(self, "_autoencoder_config", DEFAULT_ITERVAE_CONFIG)),
            "latent_deterministic": bool(self.latent_deterministic),
            "hidden_size": int(getattr(self, "hidden_size", self.gen.net.hidden_size)),
            "h_loss_weight": float(self.h_loss_weight),
            "s_loss_weight": float(self.s_loss_weight),
            "std": float(self.std.item()),
            "is_aa_corrupt_ratio": float(self.is_aa_corrupt_ratio),
            "vae_seq_fusion_weight": float(self.vae_seq_fusion_weight),
            "generator_opt": {
                "encoder_type": getattr(self.gen.net, "encoder_type", "EPT"),
                "encoder_opt": dict(getattr(self.gen.net, "encoder_opt", {
                    "n_layers": 6,
                    "n_rbf": 64,
                    "cutoff": 3.0,
                    "n_head": 8,
                    "use_edge_feat": True,
                    "pre_norm": True,
                    "efficient": False,
                    "vector_act": "layernorm",
                })),
                "dropout": float(getattr(self.gen.net, "dropout_rate", 0.05)),
                "coord_std": float(self.gen.coord_std),
                "aip_weight": float(self.gen.aip_weight),
                "chain_weight": float(self.gen.chain_weight),
                "inter_dist_weight": float(self.gen.inter_dist_weight),
                "steric_clash_weight": float(self.gen.steric_clash_weight),
                "contact_bce_weight": float(self.gen.contact_bce_weight),
                "hotspot_boost": float(self.gen.hotspot_boost),
                "steric_scale": float(self.gen.steric_scale),
                "stratified_t": bool(self.gen.stratified_t),
            },
        }

    def topo_embedding(self, A, bonds, block_ids, generate_mask):
        ctx_mask = ~generate_mask[block_ids]
        if bonds.numel() > 0:
            bond_select_mask = ctx_mask[bonds[:, 0]] & ctx_mask[bonds[:, 1]]
            bonds_ctx = bonds[bond_select_mask]
        else:
            bonds_ctx = bonds.view(0, 3)
        edge_attr = self.bond_embed(bonds_ctx[:, 2])
        H = self.atom_embed(A)
        topo_emb = self.topo_gnn(H, bonds_ctx[:, :2].T, edge_attr)
        topo_emb = std_conserve_scatter_mean(topo_emb, block_ids, dim=0)
        topo_emb = torch.where(generate_mask[:, None], torch.zeros_like(topo_emb), topo_emb)
        return topo_emb

    def _normalize_position(self, X, batch_ids, center_mask):
        centers = scatter_mean(X[center_mask], batch_ids[center_mask], dim=0, dim_size=int(batch_ids.max().item()) + 1)
        centers = centers[batch_ids]
        return (X - centers) / self.std, centers

    def _unnormalize_position(self, X_norm, centers):
        return X_norm * self.std + centers

    def _build_cond_embedding(self, A, bonds, position_ids, block_lengths, generate_mask, is_aa, corrupt: bool):
        block_ids = length_to_batch_id(block_lengths)
        pos_emb = self.position_encoding(position_ids)
        topo_emb = self.topo_embedding(A, bonds, block_ids, generate_mask)
        if corrupt and self.is_aa_corrupt_ratio > 0:
            corrupt_mask = generate_mask & (torch.rand_like(is_aa, dtype=torch.float32) < self.is_aa_corrupt_ratio)
            is_aa_in = torch.where(corrupt_mask, torch.zeros_like(is_aa), is_aa).long()
        else:
            is_aa_in = is_aa.long()
        aa_emb = self.is_aa_embed(is_aa_in)
        return self.cond_mlp(torch.cat([pos_emb, topo_emb, aa_emb], dim=-1))

    @oom_decorator
    def forward(
        self,
        S,
        A,
        bonds,
        position_ids,
        chain_ids,
        generate_mask,
        center_mask,
        block_lengths,
        lengths,
        is_aa,
        X=None,
        Zh=None,
        Zx=None,
    ):
        if Zh is None or Zx is None:
            with torch.no_grad():
                self.autoencoder.eval()
                Zh, Zx, _, _, _, _, _, _ = self.autoencoder.encode(
                    X, S, A, bonds, chain_ids, generate_mask, block_lengths, lengths, deterministic=self.latent_deterministic
                )

        batch_ids = length_to_batch_id(lengths)
        Zx_norm, _ = self._normalize_position(Zx, batch_ids, center_mask)
        cond_embedding = self._build_cond_embedding(
            A, bonds, position_ids, block_lengths, generate_mask, is_aa, corrupt=self.training
        )

        loss_dict = self.gen(
            H_1=Zh,
            X_1=Zx_norm,
            S_1=S.clone(),
            cond_embedding=cond_embedding,
            position_ids=position_ids,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths,
        )

        loss_dict["total"] = (
            loss_dict["X"]
            + self.h_loss_weight * loss_dict["H"]
            + self.s_loss_weight * loss_dict["S"]
            + loss_dict["AIP"]
        )
        return loss_dict

    @torch.no_grad()
    def _fuse_sequence_logits(
        self,
        H_out: torch.Tensor,
        X_unnorm: torch.Tensor,
        S_flow_logits: torch.Tensor,
        chain_ids: torch.Tensor,
        lengths: torch.Tensor,
        is_aa: torch.Tensor,
        fusion_weight: Optional[float] = None,
    ):
        gamma = self.vae_seq_fusion_weight if fusion_weight is None else float(fusion_weight)
        flow_masked = self.gen._mask_aa_logits(S_flow_logits, is_aa)
        if gamma <= 0.0:
            return flow_masked
        vae_logits = self.autoencoder.decode_block_type(H_out, X_unnorm, chain_ids, lengths)
        vae_masked = self.gen._mask_aa_logits(vae_logits, is_aa)
        if gamma >= 1.0:
            return vae_masked
        log_p_flow = F.log_softmax(flow_masked, dim=-1)
        log_p_vae = F.log_softmax(vae_masked, dim=-1)
        return (1.0 - gamma) * log_p_flow + gamma * log_p_vae

    @torch.no_grad()
    def sample(
        self,
        X,
        S,
        A,
        bonds,
        position_ids,
        chain_ids,
        generate_mask,
        center_mask,
        block_lengths,
        lengths,
        is_aa,
        sample_opt=None,
        return_tensor=False,
    ):
        sample_opt = dict(sample_opt or {})
        latent_det = sample_opt.pop("latent_deterministic", self.latent_deterministic)
        vae_decode_n_iter = sample_opt.pop("vae_decode_n_iter", 10)
        fusion_weight = sample_opt.pop("vae_seq_fusion_weight", self.vae_seq_fusion_weight)
        sample_opt.pop("return_intermediates", None)

        block_ids = length_to_batch_id(block_lengths)

        S_ctx = S.clone()
        S_ctx[generate_mask] = 0
        X_ctx_atoms = X.clone()
        X_ctx_atoms[generate_mask[block_ids]] = 0
        A_ctx_atoms = A.clone()
        A_ctx_atoms[generate_mask[block_ids]] = 0
        ctx_atom_mask = ~generate_mask[block_ids]
        bonds_ctx = bonds[ctx_atom_mask[bonds[:, 0]] & ctx_atom_mask[bonds[:, 1]]]

        self.autoencoder.eval()
        Zh, Zx, _, _, _, _, _, _ = self.autoencoder.encode(
            X_ctx_atoms, S_ctx, A_ctx_atoms, bonds_ctx, chain_ids, generate_mask, block_lengths, lengths, deterministic=latent_det
        )

        batch_ids = length_to_batch_id(lengths)
        Zx_norm, centers = self._normalize_position(Zx, batch_ids, center_mask)
        cond_embedding = self._build_cond_embedding(
            A_ctx_atoms, bonds_ctx, position_ids, block_lengths, generate_mask, is_aa, corrupt=False
        )

        X_gen_norm, H_gen, S_flow_logits, _ = self.gen.sample(
            H_ctx=Zh,
            X_ctx=Zx_norm,
            S_ctx=S_ctx,
            cond_embedding=cond_embedding,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths,
            is_aa=is_aa,
            return_intermediates=False,
            **sample_opt,
        )

        X_gen_norm = torch.where(generate_mask[:, None], X_gen_norm, Zx_norm)
        H_gen = torch.where(generate_mask[:, None], H_gen, Zh)
        X_unnorm = self._unnormalize_position(X_gen_norm, centers)

        S_joint_logits = self._fuse_sequence_logits(
            H_gen, X_unnorm, S_flow_logits, chain_ids, lengths, is_aa, fusion_weight=fusion_weight
        )

        return self.autoencoder.generate(
            X=X_ctx_atoms,
            S=S_ctx,
            A=A_ctx_atoms,
            bonds=bonds_ctx,
            position_ids=position_ids,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            block_lengths=block_lengths,
            lengths=lengths,
            is_aa=is_aa,
            given_latent=(H_gen, X_unnorm, S_joint_logits, None),
            n_iter=vae_decode_n_iter,
            topo_generate_mask=generate_mask,
            discrete_type=True,
        )
