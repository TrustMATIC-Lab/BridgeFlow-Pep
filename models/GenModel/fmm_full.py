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
from .VelocityModel import VelocityNet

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


class FullFMM(nn.Module):

    def __init__(
        self, 
        latent_size,
        hidden_size,
        trans_pos_type='FlowMatching',
        trans_seq_type='FlowMatching',
        encoder_type='EPT',
        trans_pos_opt={}, 
        trans_seq_opt={},
        trans_type_opt = {},
        encoder_opt={},
        geo_loss_opt={},
    ):
        super().__init__()
        self.vel_net = VelocityNet(latent_size, hidden_size, encoder_type, encoder_opt)
        self.trans_x = get_scheduler(trans_pos_type,trans_pos_opt)
        self.trans_h = get_scheduler(trans_seq_type,trans_seq_opt)
        self.geo_loss_weight = geo_loss_opt.get('geo_loss_weight', 0.0)
        self.geo_alpha = geo_loss_opt.get('geo_alpha', 1.0)
        self.k_loss = geo_loss_opt.get('k_loss', 3)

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
            t = torch.rand(batch_size, device=device)  # [B]
        t_batch = t

        X_noisy, uX_target, _ = self.trans_x.forward_add_noise(X_1, generate_mask, batch_ids, t_batch)
        H_noisy, uH_target, _ = self.trans_h.forward_add_noise(H_1, generate_mask, batch_ids, t_batch)


        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)
        beta = t_batch[batch_ids]
        # beta = self.trans_x.get_timestamp(t)[batch_ids]  # [N]
        uH_pred, uX_pred= self.vel_net(
            H_noisy, X_noisy,  cond_embedding, edges, edge_types, generate_mask, batch_ids, beta
        )

        loss_dict = {}

        loss_X = self.trans_x.get_loss(uX_pred,uX_target,generate_mask)
        loss_H = self.trans_h.get_loss(uH_pred,uH_target,generate_mask)
        loss_X_geo = pair_block_distance_loss(t_batch, X_1, X_noisy, uX_pred, generate_mask,batch_ids,k=self.k_loss)
        loss_dict['X_geo'] = (loss_X_geo*self.geo_loss_weight*((beta)**self.geo_alpha)).mean()
        loss_dict['X'] = loss_X
        loss_dict['H'] = loss_H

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
            H,
            X,
            cond_embedding,
            chain_ids,
            generate_mask,
            lengths,
            pbar=False,
            return_intermediates=False,
            # energy_func=None,
            # energy_lambda=0.01,
        ):
        """
        Args:
            H: contextual hidden states, (N, latent_size)
            X: contextual atomic coordinates, (N, 14, 3)
            L: cholesky decomposition of the covariance matrix \Sigma=LL^T, (bs, 3, 3)
            energy_func: guide diffusion towards lower energy landscape
        """
        batch_ids = length_to_batch_id(lengths)

        # Set the orientation and position of residues to be predicted to random values
        X_rand = torch.randn_like(X) # [N, 3]
        X_0 = torch.where(generate_mask[:, None].expand_as(X), X_rand, X)

        H_rand = torch.randn_like(H)
        H_0 = torch.where(generate_mask[:, None].expand_as(H), H_rand, H)

        packer = StatePacker(H.shape[1], X.shape[1])
        z0 = packer.pack(H_0, X_0)
        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)
        # velocity field for scheduler.solve_ode
        def velocity_model(x: torch.Tensor, t: torch.Tensor, **extras):
            H_t, X_t = packer.unpack(x)
            t_batch = t.repeat(len(batch_ids))
            # expand scalar t to per-node time (use t_batch[batch_ids] if needed)
            uH, uX = self.vel_net(
                H_t, X_t, cond_embedding, edges, edge_types,
                generate_mask, batch_ids, t_batch
            )
            return packer.pack(uH, uX)


        zT = self.trans_x.solve_ode(
            velocity_model=velocity_model,
            x_init=z0,
            step_size=0.01,
            return_intermediates=return_intermediates,
        )
        

        if return_intermediates:
            traj = []
            for z in zT:
                Ht, Xt = packer.unpack(z)
                # fill non-generate region from context for visualization
                Xt = torch.where(generate_mask[:, None], Xt, X)
                Ht = torch.where(generate_mask[:, None], Ht, H)
                traj.append((Xt, Ht))
            return traj
        else:
            H1, X1 = packer.unpack(zT)
            X1 = torch.where(generate_mask[:, None], X1, X)
            H1 = torch.where(generate_mask[:, None], H1, H)
            return {0: (X1, H1)}
        
