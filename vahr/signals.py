#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-decode latent trajectory diagnostics for Velocity-Aware Hallucination Rejection (VAHR).
Computes late-stage second-order velocity curvature, endpoint self-consistency drift,
Chothia-radius interface packing potential, learned hotspot contact probability,
and latent steric/chain violation gates WITHOUT full-atom IterVAE decoding.
"""
import math
import torch
import torch.nn.functional as F

from utils.gnn_utils import length_to_batch_id

# Canonical heavy-atom burial capacity & physicochemical groups for VOCAB indices 0..20
_AA_HEAVY_SQRT = [
    2.24, 2.00, 2.24, 2.65, 2.83, 2.83, 3.32, 3.74, 3.46, 2.83, 3.16,
    2.83, 3.00, 3.00, 3.00, 2.83, 3.32, 2.45, 2.65, 2.45, 2.65,
]
_AA_HYDRO = {3, 4, 5, 6, 7, 8, 15, 2, 20}   # V, L, I, F, W, Y, M, A, P
_AA_POS = {10, 13, 16}                      # H, K, R
_AA_NEG = {9, 12}                           # D, E


@torch.no_grad()
def compute_latent_signals_batch(model, repeated, sample_opt, last_L: int = 20):
    """
    Run residue-level multimodal flow matching + lightweight block-type & contact heads
    (skipping full-atom IterVAE decoding) and return per-trajectory diagnostic signals
    together with packed latent tensors ready for selective decoding.
    """
    block_ids = length_to_batch_id(repeated["block_lengths"])
    gen_mask = repeated["generate_mask"]
    batch_ids = length_to_batch_id(repeated["lengths"])
    B = int(batch_ids.max().item()) + 1

    S_ctx = repeated["S"].clone()
    S_ctx[gen_mask] = 0
    X_ctx = repeated["X"].clone()
    X_ctx[gen_mask[block_ids]] = 0
    A_ctx = repeated["A"].clone()
    A_ctx[gen_mask[block_ids]] = 0
    ctx_atom = ~gen_mask[block_ids]
    bonds_ctx = repeated["bonds"][ctx_atom[repeated["bonds"][:, 0]] & ctx_atom[repeated["bonds"][:, 1]]]

    model.autoencoder.eval()
    Zh, Zx, _, _, _, _, _, _ = model.autoencoder.encode(
        X_ctx, S_ctx, A_ctx, bonds_ctx, repeated["chain_ids"], gen_mask,
        repeated["block_lengths"], repeated["lengths"], deterministic=model.latent_deterministic,
    )
    Zx_norm, centers = model._normalize_position(Zx, batch_ids, repeated["center_mask"])
    cond_emb = model._build_cond_embedding(
        A_ctx, bonds_ctx, repeated["position_ids"], repeated["block_lengths"], gen_mask, repeated["is_aa"], corrupt=False,
    )

    s_opt = dict(sample_opt)
    fusion_w = s_opt.pop("vae_seq_fusion_weight", model.vae_seq_fusion_weight)
    X_gen_norm, H_gen, S_flow_logits, traj = model.gen.sample(
        H_ctx=Zh, X_ctx=Zx_norm, S_ctx=S_ctx, cond_embedding=cond_emb,
        chain_ids=repeated["chain_ids"], generate_mask=gen_mask,
        lengths=repeated["lengths"], is_aa=repeated["is_aa"],
        return_intermediates=True, **s_opt,
    )

    X_gen_norm = torch.where(gen_mask[:, None], X_gen_norm, Zx_norm)
    H_gen = torch.where(gen_mask[:, None], H_gen, Zh)
    X_unnorm = model._unnormalize_position(X_gen_norm, centers)

    vae_logits = model.autoencoder.decode_block_type(H_gen, X_unnorm, repeated["chain_ids"], repeated["lengths"])
    flow_masked = model.gen._mask_aa_logits(S_flow_logits, repeated["is_aa"])
    vae_masked = model.gen._mask_aa_logits(vae_logits, repeated["is_aa"])

    lp_flow = F.log_softmax(flow_masked, dim=-1)
    lp_vae = F.log_softmax(vae_masked, dim=-1)
    S_joint_logits = (1.0 - fusion_w) * lp_flow + fusion_w * lp_vae
    pred_S = S_joint_logits.argmax(dim=-1)
    pred_S[~gen_mask] = S_ctx[~gen_mask]

    S_all_mask = torch.where(gen_mask, torch.full_like(S_ctx, model.gen.mask_token_id), S_ctx)
    edges, edge_types = model.gen._get_edges(repeated["chain_ids"], batch_ids, repeated["lengths"])
    t_fin = H_gen.new_full((batch_ids.shape[0],), 0.90)
    _, _, S_pose_logits, node_h_fin = model.gen.net(
        H_gen, X_gen_norm, S_all_mask, cond_emb, edges, edge_types, gen_mask, batch_ids, t_fin,
    )
    pose_masked = model.gen._mask_aa_logits(S_pose_logits, repeated["is_aa"])
    lp_pose = F.log_softmax(pose_masked, dim=-1)

    gen_cpu = gen_mask.cpu()
    b_pep_cpu = batch_ids.cpu()[gen_cpu]
    Xt_stack = torch.stack([step["X_t"][gen_cpu] for step in traj], dim=0)
    X1_stack = torch.stack([step["X1_hat"][gen_cpu] for step in traj], dim=0)
    H1_stack = torch.stack([step["H1_hat"][gen_cpu] for step in traj], dim=0)
    uX_stack = torch.stack([step["u_X"][gen_cpu] for step in traj], dim=0)

    radii = model.gen.steric_radii
    signals = []
    latent_coords = []

    for b in range(B):
        m_b_pep = (b_pep_cpu == b)
        m_b_all = (batch_ids == b)
        m_b_gen = m_b_all & gen_mask
        m_b_poc = m_b_all & (~gen_mask)

        xb_traj = Xt_stack[:, m_b_pep, :]
        x1_traj = X1_stack[:, m_b_pep, :]
        h1_traj = H1_stack[:, m_b_pep, :]
        ux_traj = uX_stack[:, m_b_pep, :]

        dX = torch.norm(xb_traj[-last_L:] - xb_traj[-last_L - 1:-1], dim=-1)
        s_old_speed = float(dX.mean(dim=-1).sum().item())

        dX1 = torch.norm(x1_traj[-last_L:] - x1_traj[-last_L - 1:-1], dim=-1)
        s_x1_drift = float(dX1.mean(dim=-1).sum().item())

        dH1 = torch.norm(h1_traj[-last_L:] - h1_traj[-last_L - 1:-1], dim=-1)
        s_h1_drift = float(dH1.mean(dim=-1).sum().item())

        duX = torch.norm(ux_traj[-last_L:] - ux_traj[-last_L - 1:-1], dim=-1)
        s_vel_curv = float(duX.mean(dim=-1).sum().item())

        s_chosen = pred_S[m_b_gen]
        nll_vae = -lp_vae[m_b_gen].gather(dim=-1, index=s_chosen[:, None]).squeeze(-1)
        s_vae_nll = float(nll_vae.mean().item())

        nll_pose = -lp_pose[m_b_gen].gather(dim=-1, index=s_chosen[:, None]).squeeze(-1)
        s_pose_nll = float(nll_pose.mean().item())

        p_pose = lp_pose[m_b_gen].exp()
        p_vae_b = lp_vae[m_b_gen].exp()
        m_prob = 0.5 * (p_pose + p_vae_b).clamp(min=1e-12)
        kl1 = (p_pose * (lp_pose[m_b_gen] - m_prob.log())).sum(dim=-1)
        kl2 = (p_vae_b * (lp_vae[m_b_gen] - m_prob.log())).sum(dim=-1)
        s_js_div = float((0.5 * (kl1 + kl2)).mean().item())

        R_pep = X_unnorm[m_b_gen]
        R_poc = X_unnorm[m_b_poc]
        latent_coords.append(R_pep.detach().cpu().numpy())

        if R_pep.shape[0] > 1:
            adj_d = torch.norm(R_pep[1:] - R_pep[:-1], dim=-1)
            chain_viol = F.relu(adj_d - 5.6) + F.relu(2.9 - adj_d)
            s_chain_viol = float((chain_viol ** 2).mean().item())
        else:
            s_chain_viol = 0.0

        r_pep_vdw = radii[s_chosen.clamp(0, len(radii) - 1)]
        r_poc_vdw = radii[S_ctx[m_b_poc].clamp(0, len(radii) - 1)]
        L_p = R_pep.shape[0]
        if L_p > 2:
            d_pp = torch.cdist(R_pep, R_pep)
            idx_p = torch.arange(L_p, device=R_pep.device)
            non_adj_p = (idx_p[:, None] - idx_p[None, :]).abs() > 1
            safe_pp = 0.72 * (r_pep_vdw[:, None] + r_pep_vdw[None, :])
            viol_in = F.relu(safe_pp - d_pp)[non_adj_p]
            clash_in_lat = float((viol_in ** 2).mean().item())
        else:
            clash_in_lat = 0.0

        if R_poc.shape[0] > 0:
            d_po = torch.cdist(R_pep, R_poc)
            safe_po = 0.72 * (r_pep_vdw[:, None] + r_poc_vdw[None, :])
            viol_out = F.relu(safe_po - d_po)
            clash_out_lat = float((viol_out ** 2).mean().item())
            min_d_poc = d_po.min(dim=-1).values
            anchor_dist = float(min_d_poc.topk(k=min(3, L_p), largest=False).values.mean().item())
        else:
            clash_out_lat = 0.0
            anchor_dist = 0.0

        if R_poc.shape[0] > 0:
            near_mask = d_po < 14.0
            if near_mask.any():
                pi, pj = torch.nonzero(near_mask, as_tuple=True)
                nh_pep = node_h_fin[m_b_gen][pi]
                nh_poc = node_h_fin[m_b_poc][pj]
                c_in = torch.cat([nh_pep, nh_poc, (d_po[pi, pj] / 10.0).unsqueeze(-1)], dim=-1)
                c_prob = torch.sigmoid(model.gen.net.contact_head(c_in).squeeze(-1))
                k_top = min(max(3, L_p), c_prob.numel())
                s_contact_pen = -float(c_prob.topk(k=k_top, largest=True).values.mean().item())
            else:
                s_contact_pen = 0.0
        else:
            s_contact_pen = 0.0

        if L_p > 1:
            rg_val = max(2.5, float(torch.sqrt(((R_pep - R_pep.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean()).item()))
        else:
            rg_val = 2.5
        s_rg_curv = s_vel_curv / rg_val
        s_rg_x1d = s_x1_drift / rg_val

        if R_poc.shape[0] > 0:
            s_pep_cpu = [int(x) for x in s_chosen.detach().cpu().tolist()]
            s_poc_cpu = [int(x) for x in S_ctx[m_b_poc].detach().cpu().tolist()]
            w_heavy = R_pep.new_tensor([_AA_HEAVY_SQRT[x] if 0 <= x < len(_AA_HEAVY_SQRT) else 2.5 for x in s_pep_cpu])
            pep_hy = R_pep.new_tensor([1.0 if x in _AA_HYDRO else 0.0 for x in s_pep_cpu])
            poc_hy = R_pep.new_tensor([1.0 if x in _AA_HYDRO else 0.0 for x in s_poc_cpu])
            pep_ps = R_pep.new_tensor([1.0 if x in _AA_POS else 0.0 for x in s_pep_cpu])
            poc_ps = R_pep.new_tensor([1.0 if x in _AA_POS else 0.0 for x in s_poc_cpu])
            pep_ng = R_pep.new_tensor([1.0 if x in _AA_NEG else 0.0 for x in s_pep_cpu])
            poc_ng = R_pep.new_tensor([1.0 if x in _AA_NEG else 0.0 for x in s_poc_cpu])

            surf_gap = d_po - (r_pep_vdw[:, None] + r_poc_vdw[None, :])
            shell_env = torch.exp(-0.5 * ((surf_gap - 0.35) / 1.35) ** 2) * (surf_gap > -1.35).float()
            chem_w = 1.0 + 0.50 * (pep_hy[:, None] * poc_hy[None, :]) + 0.65 * (pep_ps[:, None] * poc_ng[None, :] + pep_ng[:, None] * poc_ps[None, :])
            rep_wall = 4.0 * (F.relu(-0.75 - surf_gap) ** 2)
            s_pack_ene = float((-(w_heavy[:, None] * chem_w * shell_env).sum() + rep_wall.sum()).item()) / max(1.0, math.sqrt(L_p))
        else:
            s_pack_ene = 0.0

        signals.append({
            "s_old_speed": s_old_speed,
            "s_x1_drift": s_x1_drift,
            "s_h1_drift": s_h1_drift,
            "s_vel_curv": s_vel_curv,
            "s_rg_curv": s_rg_curv,
            "s_rg_x1d": s_rg_x1d,
            "s_pack_ene": s_pack_ene,
            "s_vae_nll": s_vae_nll,
            "s_pose_nll": s_pose_nll,
            "s_js_div": s_js_div,
            "s_chain_viol": s_chain_viol,
            "s_clash_lat": clash_in_lat + clash_out_lat,
            "s_anchor_dist": anchor_dist,
            "s_contact_pen": s_contact_pen,
        })

    decode_pack = {
        "X": X_ctx,
        "S": S_ctx,
        "A": A_ctx,
        "bonds": bonds_ctx,
        "position_ids": repeated["position_ids"],
        "chain_ids": repeated["chain_ids"],
        "generate_mask": gen_mask,
        "block_lengths": repeated["block_lengths"],
        "lengths": repeated["lengths"],
        "is_aa": repeated["is_aa"],
        "H_gen": H_gen,
        "X_unnorm": X_unnorm,
        "S_joint_logits": S_joint_logits,
    }
    return signals, latent_coords, decode_pack
