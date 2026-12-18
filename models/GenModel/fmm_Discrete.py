import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
from tqdm.auto import tqdm

from torch.autograd import grad
from torch_scatter import scatter_mean, scatter_sum

from utils.gnn_utils import variadic_meshgrid, length_to_batch_id
from utils.nn_utils import SinusoidalTimeEmbeddings
from .utils import StatePacker
from .diffusion_scheduler import get_scheduler
from .VelocityModel import DiscreteVelocityNet
from .time_distorter import TimeDistorter
from data.bioparse import VOCAB

def low_trianguler_inv(L):
    # L: [bs, 3, 3]
    L_inv = torch.linalg.solve_triangular(L, torch.eye(3).unsqueeze(0).expand_as(L).to(L.device), upper=False)
    return L_inv


def pair_block_distance_loss(
    t_batch,          # [B] one t per sample
    X_1,              # [N, 3] GT token coords (block centers)
    X_noisy,          # [N, 3] noisy coords at time t
    uX_pred,          # [N, 3] predicted velocity v_theta
    generate_mask,    # [N] apply loss only on these indices
    batch_ids,        # [N] batch id per token (from lengths)
    k=3,              # k nearest GT neighbors j per i (same batch)
    include_ctx_as_neighbors=True,  # allow context tokens as neighbors
):
    """
    One-step rollout to t=0; enforce |x_i - x_j| ≈ |x_i^gt - x_j^gt| for k-NN pairs.
    """
    device = X_1.device
    N = X_1.size(0)
    if N <= 1:
        return X_1.new_tensor(0.0)

    # map batch-level t to each node
    # t_node[n] = t_batch[ batch_ids[n] ]
    if t_batch.ndim == 0:
        t_node = t_batch.expand_as(batch_ids).to(device)
    else:
        t_node = t_batch[batch_ids].to(device)     # [N]
    one_minus_t = (1.0 - t_node).unsqueeze(-1)     # [N,1]

    # one-step rollout to estimate endpoint
    X_pred_final = X_noisy + one_minus_t * uX_pred  # [N,3]

    # kNN on GT within each batch (mask cross-batch and self)
    # distance matrix O(N^2); use blocking/adjacency if N is huge
    with torch.no_grad():
        dist_gt_full = torch.cdist(X_1, X_1)                  # [N,N]
        same_batch = (batch_ids[:, None] == batch_ids[None, :])  # [N,N]

        # mask different batches
        inf = torch.tensor(float('inf'), device=device)
        dist_masked = dist_gt_full.masked_fill(~same_batch, inf)

        # mask diagonal (exclude self)
        dist_masked.fill_diagonal_(inf)

        # tiny batch: skip if a sample has only one token
        k_eff = min(k, N - 1)
        if k_eff <= 0:
            return X_1.new_tensor(0.0)

        # top-k nearest j for each i (same batch)
        knn_idx = dist_masked.topk(k_eff, largest=False, dim=1).indices  # [N,k_eff]

    # restrict i to generate region; j may include context per flag
    i_idx = torch.nonzero(generate_mask, as_tuple=False).squeeze(-1)  # [M]
    if i_idx.numel() == 0:
        return X_1.new_tensor(0.0)

    # optionally restrict neighbors j to generate region
    if not include_ctx_as_neighbors:
        # re-topk after masking non-generate neighbors
        # simple filter variant (clear but not most efficient)
        with torch.no_grad():
            gm = generate_mask.view(1, -1).expand(N, -1)      # [N,N]
            # re-mask non-generate neighbors
            dist_masked2 = dist_masked.masked_fill(~gm, inf)  # keep same_batch & diag mask
            knn_idx = dist_masked2.topk(k_eff, largest=False, dim=1).indices

    # gather neighbor indices j for each i
    j_idx = knn_idx[i_idx]   # [M,k_eff]

    # align predicted vs GT pairwise distances
    Xi_pred = X_pred_final[i_idx].unsqueeze(1)  # [M,1,3]
    Xj_pred = X_pred_final[j_idx]               # [M,k,3]
    d_pred = torch.norm(Xi_pred - Xj_pred, dim=-1)  # [M,k]

    Xi_gt = X_1[i_idx].unsqueeze(1)             # [M,1,3]
    Xj_gt = X_1[j_idx]                          # [M,k,3]
    d_gt  = torch.norm(Xi_gt - Xj_gt, dim=-1)   # [M,k]

    # filter invalid rows where kNN is all inf
    valid = torch.isfinite(d_gt) & torch.isfinite(d_pred)
    if valid.any():
        loss = F.mse_loss(d_pred[valid], d_gt[valid])
    else:
        loss = X_1.new_tensor(0.0, device=X_1.device)
    return loss

class FMMDiscrete(nn.Module):

    def __init__(
        self, 
        latent_size,
        hidden_size,
        trans_pos_type='FlowMatching',
        trans_seq_type='FlowMatching',
        trans_type_type='DeFoG',
        encoder_type='EPT',
        trans_pos_opt={}, 
        trans_seq_opt={},
        trans_type_opt = {},
        encoder_opt={},
        time_distorter_opt={},
        geo_loss_opt={},
        num_block_type = VOCAB.get_num_block_type()
    ):
        super().__init__()
        self.vel_net = DiscreteVelocityNet(latent_size, hidden_size, encoder_type, encoder_opt,num_block_type, trans_type_opt)
        self.trans_x = get_scheduler(trans_pos_type,trans_pos_opt)
        self.trans_h = get_scheduler(trans_seq_type,trans_seq_opt)
        self.trans_type = get_scheduler(trans_type_type,trans_type_opt)
        self.time_distorter = TimeDistorter(
            train_distortion=time_distorter_opt['train_distortion'],
            sample_distortion=time_distorter_opt['sample_distortion'],
            alpha=time_distorter_opt['alpha'],
            beta=time_distorter_opt['beta'],
        )
        self.num_block_type = num_block_type
        self.geo_loss_weight = geo_loss_opt['geo_loss_weight']
        self.geo_alpha = geo_loss_opt['geo_alpha']
        self.k_loss = geo_loss_opt['k_loss']


    @torch.no_grad()
    def _get_edges(self, chain_ids, batch_ids, lengths):
        row, col = variadic_meshgrid(
            input1=torch.arange(batch_ids.shape[0], device=batch_ids.device),
            size1=lengths,
            input2=torch.arange(batch_ids.shape[0], device=batch_ids.device),
            size2=lengths,
        ) # (row, col)
        
        is_ctx = chain_ids[row] == chain_ids[col]
        is_inter = ~is_ctx
        ctx_edges = torch.stack([row[is_ctx], col[is_ctx]], dim=0) # [2, Ec]
        inter_edges = torch.stack([row[is_inter], col[is_inter]], dim=0) # [2, Ei]
        edges = torch.cat([ctx_edges, inter_edges], dim=-1)
        edge_types = torch.cat([torch.zeros_like(ctx_edges[0]), torch.ones_like(inter_edges[0])], dim=0)
        return edges, edge_types
    
    def forward(
            self,
            H_1,                # [Nblock, latent size]
            X_1,                # [Nblock, 3]
            S_1,                # [Nblock]
            cond_embedding,     # [Nblock, hidden size], conditional embedding
            chain_ids,          # [Nblock]
            generate_mask,      # [Nblock]
            lengths,            # [batch size]
            t=None
        ):
        device = H_1.device
        # if L is not None:
        #     L = L / self.std
        batch_ids = length_to_batch_id(lengths)
        batch_size = batch_ids.max() + 1

        if t is None:
            t = self.time_distorter.train_ft(batch_size, device)  # [B]

        t = t.view(-1)

        assert t.shape[0] == batch_size, f"Expected t.shape[0] == batch_size ({batch_size}), but got {t.shape}"
        t_batch = t
        

        X_noisy, uX_target = self.trans_x.forward_add_noise(X_1, generate_mask, batch_ids, t_batch)
        H_noisy, uH_target = self.trans_h.forward_add_noise(H_1, generate_mask, batch_ids, t_batch)
        S_noisy, S_target = self.trans_type.forward_add_noise(S_1, generate_mask, batch_ids, t_batch)

        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)
        beta = t_batch[batch_ids]
        # beta = self.trans_x.get_timestamp(t)[batch_ids]  # [N]
        H_final_pred, X_final_pred, S_pred = self.vel_net(
            H_noisy, X_noisy, S_noisy, cond_embedding, edges, edge_types, generate_mask, batch_ids, beta
        )

        # derive velocity from predicted X_final
        # flow matching: x_t = (1-t)*x_0 + t*x_1
        # velocity v = x_1 - x_0 = (x_1 - x_t)/(1-t)
        t_node = beta.unsqueeze(-1)  # [N, 1]
        one_minus_t = (1.0 - t_node).clamp(min=1e-8)  # avoid division by zero
        uX_pred = (X_final_pred - X_noisy) / one_minus_t  # [N, 3]
        uH_pred = (H_final_pred - H_noisy) / one_minus_t  # [N, 3]

        loss_dict = {}
        loss_S = self.trans_type.get_loss(S_pred,S_target,generate_mask)
        loss_X = self.trans_x.get_loss(uX_pred,uX_target,generate_mask)
        loss_H = self.trans_h.get_loss(uH_pred,uH_target,generate_mask)
        loss_X_geo = pair_block_distance_loss(t_batch, X_1, X_noisy, uX_pred, generate_mask,batch_ids,k=self.k_loss)
        loss_dict['X_geo'] = (loss_X_geo*self.geo_loss_weight*((1.0)**self.geo_alpha)).mean()

        loss_dict['X'] = loss_X
        loss_dict['H'] = loss_H
        loss_dict['S'] = loss_S
        # # equivariant vector feature loss
        # loss_X = F.mse_loss(eps_X_pred[generate_mask], eps_X[generate_mask], reduction='none').sum(dim=-1)  # (Ntgt * n_latent_channel)
        # loss_X = loss_X.sum() / (generate_mask.sum().float() + 1e-8)
        # loss_dict['X'] = loss_X

        # # invariant scalar feature loss
        # loss_H = F.mse_loss(eps_H_pred[generate_mask], eps_H[generate_mask], reduction='none').sum(dim=-1)  # [N]
        # loss_H = loss_H.sum() / (generate_mask.sum().float() + 1e-8)
        # loss_dict['H'] = loss_H

        return loss_dict

    @torch.no_grad()
    def sample(
            self,
            H, X, cond_embedding,
            chain_ids, generate_mask, lengths,
            pbar=False, return_intermediates=False,
            num_steps=100, step_size=None,
            x_prediction=True,
        ): 
        """
            Hybrid continuous (H,X) + discrete (S/type) sampling.
            Continuous: Euler/Heun step; discrete: rate -> step prob -> categorical sample.
            """
        device = H.device
        batch_ids = length_to_batch_id(lengths)
        batch_size = batch_ids.max() + 1
        # init: random generate region, keep context
        X_t = torch.where(generate_mask[:, None].expand_as(X), torch.randn_like(X), X)
        H_t = torch.where(generate_mask[:, None].expand_as(H), torch.randn_like(H), H)
        t_0 = torch.zeros(batch_size, device=device)
        # init types at t=0 (S_1 unknown, sample from noise)
        S_t_onehot,_ = self.trans_type.forward_add_noise(torch.zeros_like(batch_ids, device=device), generate_mask, batch_ids, t_0)


        # time grid
        T = num_steps
        if step_size is None:
            dt = 1.0 / T
        else:
            dt = step_size
            T = int(1.0 / step_size + 1e-6)
        times = torch.linspace(0.0, 1.0, T+1, device=device)

        traj = [] if return_intermediates else None
        iterator = range(T)
        if pbar:
            iterator = tqdm(iterator, desc="Hybrid sampling (cont+disc)")

        # main loop: forward then advance one step
        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)

        for k in iterator[:]:
            t = times[k]; s = times[k+1]
            # optional time distortion:
            t_norm = self.time_distorter.sample_ft(t.view(1,1), self.time_distorter.sample_distortion).view(1)

            t_vec  = t_norm.expand(batch_size).contiguous()        # (B,)

            beta   = t_vec[batch_ids]

            # model forward: continuous velocity + discrete logits
            # keep S representation consistent with training (one-hot vs label):
            if x_prediction:
                H_predict_final, X_predict_final, S_pred_logits = self.vel_net(
                    H_t, X_t, S_t_onehot,
                    cond_embedding, edges, edge_types,
                    generate_mask, batch_ids, beta
                )
                one_minus_t = (1.0 - t).clamp(min=1e-8)
                uX_pred = (X_predict_final - X_t) / one_minus_t
                uH_pred = (H_predict_final - H_t) / one_minus_t
            else:
                uH_pred, uX_pred, S_pred_logits = self.vel_net(
                    H_t, X_t, S_t_onehot,
                    cond_embedding, edges, edge_types,
                    generate_mask, batch_ids, beta
                )

            # continuous Euler step
            X_t = X_t + (s - t) * uX_pred
            H_t = H_t + (s - t) * uH_pred
            # restore context region
            X_t = torch.where(generate_mask[:, None], X_t, X)
            H_t = torch.where(generate_mask[:, None], H_t, H)

            # discrete step

            S_t_onehot, S_t_label,prob_X = self.trans_type.sample_step(
                S_t_onehot,
                S_pred_logits,
                generate_mask,
                batch_ids,
                t_norm,
                num_steps=100,
                E_t=None,
                y_t=None,
                pred_E=None,
                pred_y=None,
            )


            if return_intermediates:
                traj.append((X_t.clone(), H_t.clone(), S_t_label.clone()))
        
        if return_intermediates:
            return traj
        else:
            return {0: (X_t, H_t,prob_X)}


    @torch.no_grad()
    def sample_adaptive(
            self,
            H, X, cond_embedding,
            chain_ids, generate_mask, lengths,
            pbar=False, return_intermediates=False,
            num_steps=100, step_size=None,
            x_prediction=True,
        ): 
        """
            Hybrid continuous (H,X) + discrete (S/type) sampling.
            Continuous: Euler/Heun step; discrete: rate -> step prob -> categorical sample.
            """
        device = H.device
        batch_ids = length_to_batch_id(lengths)
        batch_size = batch_ids.max() + 1
        # init: random generate region, keep context
        X_t = torch.where(generate_mask[:, None].expand_as(X), torch.randn_like(X), X)
        H_t = torch.where(generate_mask[:, None].expand_as(H), torch.randn_like(H), H)
        t_0 = torch.zeros(batch_size, device=device)
        # init types at t=0 (S_1 unknown, sample from noise)
        S_t_onehot,_ = self.trans_type.forward_add_noise(torch.zeros_like(batch_ids, device=device), generate_mask, batch_ids, t_0)


        # time grid
        T = num_steps
        if step_size is None:
            dt = 1.0 / T
        else:
            dt = step_size
            T = int(1.0 / step_size + 1e-6)
        times = torch.linspace(0.0, 1.0, T+1, device=device)

        traj = [] if return_intermediates else None
        iterator = range(T)
        if pbar:
            iterator = tqdm(iterator, desc="Hybrid sampling (cont+disc)")

        # main loop: forward then advance one step
        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)

        for k in iterator:
            t = times[k]; s = times[k+1]
            # optional time distortion:
            t_norm = self.time_distorter.sample_ft(t.view(1,1), self.time_distorter.sample_distortion).view(1)

            t_vec  = t_norm.expand(batch_size).contiguous()        # (B,)

            beta   = t_vec[batch_ids]
            if x_prediction:
                H_predict_final, X_predict_final, S_pred_logits = self.vel_net(
                    H_t, X_t, S_t_onehot, 
                    cond_embedding, edges, edge_types,
                    generate_mask, batch_ids, beta
                )
                one_minus_t = (1.0 - t).clamp(min=1e-8)
                uX_pred = (X_predict_final - X_t) / one_minus_t
                uH_pred = (H_predict_final - H_t) / one_minus_t
            else:
            # model forward: continuous velocity + discrete logits
            # keep S representation consistent with training (one-hot vs label):
                uH_pred, uX_pred, S_pred_logits = self.vel_net(
                    H_t, X_t, S_t_onehot, 
                    cond_embedding, edges, edge_types,
                    generate_mask, batch_ids, beta
                )

            # continuous Euler step
            X_t = X_t + (s - t) * uX_pred
            H_t = H_t + (s - t) * uH_pred
            # restore context region
            X_t = torch.where(generate_mask[:, None], X_t, X)
            H_t = torch.where(generate_mask[:, None], H_t, H)

            # discrete step

            S_t_onehot, S_t_label,prob_X = self.trans_type.sample_step(
                S_t_onehot,
                S_pred_logits,
                generate_mask,
                batch_ids,
                t_norm,
                num_steps=100,
                E_t=None,
                y_t=None,
                pred_E=None,
                pred_y=None,
            )


            if return_intermediates:
                traj.append((X_t.clone(), H_t.clone(), prob_X.clone()))
        
        if return_intermediates:
            return traj
        else:
            return {0: (X_t, H_t,prob_X)} 