#!/usr/bin/python
# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
from torch_scatter import scatter_mean

from data.bioparse import VOCAB

import utils.register as R
from utils.oom_decorator import oom_decorator
from utils.nn_utils import SinusoidalPositionEmbedding
from utils.gnn_utils import length_to_batch_id, std_conserve_scatter_mean
from ._base import BaseMolDesign
from .fmm_full import FullFMM
from .fmm_Discrete import FMMDiscrete
from ..IterVAE.model import CondIterAutoEncoder
from ..modules.nn import GINEConv, MLP

def build_generator(
    *, latent_size: int, hidden_size: int, generator_cfg: dict
):
    """
    Build generator (DPM or FMM) from config with a unified interface:
      - forward(H_1, X_1, cond_embedding, chain_ids, generate_mask, lengths [, t]) -> loss_dict
      - sample(H, X, cond_embedding, chain_ids, generate_mask, lengths, **kw) -> backward-compatible return
    """
    gtype = (generator_cfg or {}).get('type', 'dpm').lower()
    opts = (generator_cfg or {}).get('opts', {}) or {}


    if gtype == 'fmm':
        # continuous flow matching (FullFMM in fmm_full.py)
        return FullFMM(
            latent_size=latent_size,
            hidden_size=hidden_size,
            **opts
        )
    elif gtype == 'fmm_discrete':
        return FMMDiscrete(
            latent_size=latent_size,
            hidden_size=hidden_size,
            **opts
        )
    else:
        raise ValueError(f"Unknown generator type: {gtype}. Expected 'dpm' or 'fmm'.")


@R.register('FMMMolDesign')
class FMMMolDesign(BaseMolDesign):

    def __init__(
            self,
            autoencoder_ckpt,
            latent_deterministic,
            hidden_size,
            h_loss_weight=None,
            s_loss_weight=None,
            std=10.0,
            is_aa_corrupt_ratio=0.1,
            generator_cfg = {},
        ):
        super().__init__(autoencoder_ckpt)
        self.latent_deterministic = latent_deterministic
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('medium')
        self.autoencoder: CondIterAutoEncoder = torch.load(autoencoder_ckpt, map_location='cpu')
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        self.autoencoder.eval()

        latent_size = self.autoencoder.latent_size
            # topo embedding
        self.bond_embed = nn.Embedding(5, hidden_size) # [None, single, double, triple, aromatic]
        self.atom_embed = nn.Embedding(VOCAB.get_num_atom_type(), hidden_size)
        self.topo_gnn = GINEConv(hidden_size, hidden_size, hidden_size, hidden_size)

        self.position_encoding = SinusoidalPositionEmbedding(hidden_size)
        self.is_aa_embed = nn.Embedding(2, hidden_size) # is or is not standard amino acid

        # condition embedding MLP
        self.cond_mlp = MLP(
            input_size=3 * hidden_size, # [position, topo, is_aa]
            hidden_size=hidden_size,
            output_size=hidden_size,
            n_layers=3,
            dropout=0.1
        )

        self.gen = build_generator(
            latent_size=latent_size,
            hidden_size=hidden_size,
            generator_cfg=generator_cfg
        )


        if h_loss_weight is None:
            self.h_loss_weight = 3 / latent_size  # make loss_X and loss_H about the same size
        else:
            self.h_loss_weight = h_loss_weight
        if s_loss_weight is None:
            self.s_loss_weight = 1
        else:
            self.s_loss_weight = s_loss_weight
        self.register_buffer('std', torch.tensor(std, dtype=torch.float))
        self.is_aa_corrupt_ratio = is_aa_corrupt_ratio

    @oom_decorator
    def forward(
            self,
            X,              # [Natom, 3], atom coordinates     
            S,              # [Nblock], block types
            A,              # [Natom], atom types
            bonds,          # [Nbonds, 3], chemical bonds, src-dst-type (single: 1, double: 2, triple: 3)
            position_ids,   # [Nblock], block position ids
            chain_ids,      # [Nblock], split different chains
            generate_mask,  # [Nblock], 1 for generation, 0 for context
            center_mask,    # [Nblock], 1 for used to calculate complex center of mass
            block_lengths,  # [Nblock], number of atoms in each block
            lengths,        # [batch_size]
            is_aa,          # [Nblock], 1 for amino acid (for determining the X_mask in inverse folding)
        ):
        '''
            L: [bs, 3, 3], cholesky decomposition of the covariance matrix \Sigma = LL^T
        '''

        # encode latent_H_0 (N*d) and latent_X_0 (N*3)
        with torch.no_grad():
            self.autoencoder.eval()
            # encoding
            Zh, Zx, _, _, _, _, _, _ = self.autoencoder.encode(
                X, S, A, bonds, chain_ids, generate_mask, block_lengths, lengths, deterministic=self.latent_deterministic
            ) # [Nblock, d_latent], [Nblock, 3]
        S_1 = S.clone()
        position_embedding = self.position_encoding(position_ids)

        # normalize
        batch_ids = length_to_batch_id(lengths)
        Zx, centers = self._normalize_position(Zx, batch_ids, center_mask)

        topo_embedding = self.topo_embedding(A, bonds, length_to_batch_id(block_lengths), generate_mask)

        # is aa embedding (sample 50% for generation part)
        corrupt_mask = generate_mask & (torch.rand_like(is_aa, dtype=torch.float) < self.is_aa_corrupt_ratio)
        is_aa_embedding = self.is_aa_embed(
            torch.where(corrupt_mask, torch.zeros_like(is_aa), is_aa).long()
        )

        # condition embedding
        cond_embedding = self.cond_mlp(torch.cat([position_embedding, topo_embedding, is_aa_embedding], dim=-1))

        loss_dict = self.gen.forward(
            H_1=Zh,
            X_1=Zx,
            S_1=S_1,
            cond_embedding=cond_embedding,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths
        )

        # loss
        loss_dict['total'] = loss_dict['H'] * self.h_loss_weight + loss_dict['X']+ loss_dict['S']*self.s_loss_weight+loss_dict['X_geo']

        return loss_dict


    @torch.no_grad()
    def sample(
            self,
            X,              # [Natom, 3], atom coordinates     
            S,              # [Nblock], block types
            A,              # [Natom], atom types
            bonds,          # [Nbonds, 3], chemical bonds, src-dst-type (single: 1, double: 2, triple: 3)
            position_ids,   # [Nblock], block position ids
            chain_ids,      # [Nblock], split different chains
            generate_mask,  # [Nblock], 1 for generation, 0 for context
            center_mask,    # [Nblock], 1 for calculating complex mass center
            block_lengths,  # [Nblock], number of atoms in each block
            lengths,        # [batch_size]
            is_aa,          # [Nblock], 1 for amino acid (for determining the X_mask in inverse folding)
            sample_opt={
                'pbar': False,
                'return_intermediates': False,
                # 'energy_func': None,
                # 'energy_lambda': 0.0,
            },
            return_tensor=False,
        ):
        self.latent_deterministic = sample_opt.pop('latent_deterministic', False)
        vae_decode_n_iter = sample_opt.pop('vae_decode_n_iter', 10)

        block_ids = length_to_batch_id(block_lengths)

        # ensure there is no data leakage
        S[generate_mask] = 0
        X[generate_mask[block_ids]] = 0
        A[generate_mask[block_ids]] = 0
        ctx_atom_mask = ~generate_mask[block_ids]
        bonds = bonds[ctx_atom_mask[bonds[:, 0]] & ctx_atom_mask[bonds[:, 1]]]

        # encoding context
        self.autoencoder.eval()
        Zh, Zx, _, _, _, _, _, _ = self.autoencoder.encode(
            X, S, A, bonds, chain_ids, generate_mask, block_lengths, lengths, deterministic=self.latent_deterministic
        ) # [Nblock, d_latent], [Nblock, 3]

        # if 'energy_func' in sample_opt:
        #     if sample_opt['energy_func'] is None:
        #         pass
        #     elif sample_opt['energy_func'] == 'default':
        #         sample_opt['energy_func'] = self.latent_geometry_guidance
        #     # otherwise this should be a function
        

        # normalize
        batch_ids = length_to_batch_id(lengths)
        Zx, centers = self._normalize_position(Zx, batch_ids, center_mask)

        # topo embedding for structure prediction
        topo_embedding = self.topo_embedding(A, bonds, length_to_batch_id(block_lengths), generate_mask)
        
        # position embedding
        position_embedding = self.position_encoding(position_ids)

        # is aa embedding
        is_aa_embedding = self.is_aa_embed(is_aa.long())
        
        # condition embedding
        cond_embedding = self.cond_mlp(torch.cat([position_embedding, topo_embedding, is_aa_embedding], dim=-1))
        
        traj = self.gen.sample(
            H=Zh,
            X=Zx,
            cond_embedding=cond_embedding,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths,
            **sample_opt
        )
        X_0, H_0, S_pred_logits = traj[0]
        X_0 = torch.where(generate_mask[:, None].expand_as(X_0), X_0, Zx)
        H_0 = torch.where(generate_mask[:, None].expand_as(H_0), H_0, Zh)

        # unnormalize
        X_0 = self._unnormalize_position(X_0, centers, batch_ids)
        if self.gen.trans_type.cfg['transition'] == 'absorbing':
            S_pred_logits = S_pred_logits[:, :-1]
        # autodecoder decode
        return self.autoencoder.generate(
            X=X, S=S, A=A, bonds=bonds, position_ids=position_ids,
            chain_ids=chain_ids, generate_mask=generate_mask, block_lengths=block_lengths,
            lengths=lengths, is_aa=is_aa, given_latent=(H_0, X_0,S_pred_logits,None),
            n_iter=vae_decode_n_iter, topo_generate_mask=generate_mask
        )
    @torch.no_grad()
    def sample_traj(
            self,
            X,              # [Natom, 3], atom coordinates     
            S,              # [Nblock], block types
            A,              # [Natom], atom types
            bonds,          # [Nbonds, 3], chemical bonds, src-dst-type (single: 1, double: 2, triple: 3)
            position_ids,   # [Nblock], block position ids
            chain_ids,      # [Nblock], split different chains
            generate_mask,  # [Nblock], 1 for generation, 0 for context
            center_mask,    # [Nblock], 1 for calculating complex mass center
            block_lengths,  # [Nblock], number of atoms in each block
            lengths,        # [batch_size]
            is_aa,          # [Nblock], 1 for amino acid (for determining the X_mask in inverse folding)
            sample_opt={
                'pbar': False,
                'return_intermediates': False,
                # 'energy_func': None,
                # 'energy_lambda': 0.0,
            },
            return_tensor=False,
        ):
        self.latent_deterministic = sample_opt.pop('latent_deterministic', False)
        vae_decode_n_iter = sample_opt.pop('vae_decode_n_iter', 10)

        block_ids = length_to_batch_id(block_lengths)

        # ensure there is no data leakage
        S[generate_mask] = 0
        X[generate_mask[block_ids]] = 0
        A[generate_mask[block_ids]] = 0
        ctx_atom_mask = ~generate_mask[block_ids]
        bonds = bonds[ctx_atom_mask[bonds[:, 0]] & ctx_atom_mask[bonds[:, 1]]]

        # encoding context
        self.autoencoder.eval()
        Zh, Zx, _, _, _, _, _, _ = self.autoencoder.encode(
            X, S, A, bonds, chain_ids, generate_mask, block_lengths, lengths, deterministic=self.latent_deterministic
        ) # [Nblock, d_latent], [Nblock, 3]

        # if 'energy_func' in sample_opt:
        #     if sample_opt['energy_func'] is None:
        #         pass
        #     elif sample_opt['energy_func'] == 'default':
        #         sample_opt['energy_func'] = self.latent_geometry_guidance
        #     # otherwise this should be a function
        

        # normalize
        batch_ids = length_to_batch_id(lengths)
        Zx, centers = self._normalize_position(Zx, batch_ids, center_mask)

        # topo embedding for structure prediction
        topo_embedding = self.topo_embedding(A, bonds, length_to_batch_id(block_lengths), generate_mask)
        
        # position embedding
        position_embedding = self.position_encoding(position_ids)

        # is aa embedding
        is_aa_embedding = self.is_aa_embed(is_aa.long())
        
        # condition embedding
        cond_embedding = self.cond_mlp(torch.cat([position_embedding, topo_embedding, is_aa_embedding], dim=-1))
        
        traj = self.gen.sample(
            H=Zh,
            X=Zx,
            cond_embedding=cond_embedding,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths,
            **sample_opt
        )

        if sample_opt.get("return_intermediates", False):
            traj_out = []
            for (Xt, Ht, St) in traj:
                X_unnorm = self._unnormalize_position(
                    torch.where(generate_mask[:, None], Xt, Zx),
                    centers,
                    batch_ids
                )
                H_cur = torch.where(generate_mask[:, None], Ht, Zh)
                S_cur = St
                traj_out.append((X_unnorm, H_cur, S_cur))
            return traj_out
        else:
            return traj[0]
    @torch.no_grad()
    def sample_traj_for_generate(
            self,
            X,              # [Natom, 3], atom coordinates     
            S,              # [Nblock], block types
            A,              # [Natom], atom types
            bonds,          # [Nbonds, 3], chemical bonds, src-dst-type (single: 1, double: 2, triple: 3)
            position_ids,   # [Nblock], block position ids
            chain_ids,      # [Nblock], split different chains
            generate_mask,  # [Nblock], 1 for generation, 0 for context
            center_mask,    # [Nblock], 1 for calculating complex mass center
            block_lengths,  # [Nblock], number of atoms in each block
            lengths,        # [batch_size]
            is_aa,          # [Nblock], 1 for amino acid (for determining the X_mask in inverse folding)
            sample_opt={
                'pbar': False,
                'return_intermediates': False,
                # 'energy_func': None,
                # 'energy_lambda': 0.0,
            },
            return_tensor=False,
        ):
        self.latent_deterministic = sample_opt.pop('latent_deterministic', False)
        vae_decode_n_iter = sample_opt.pop('vae_decode_n_iter', 10)

        block_ids = length_to_batch_id(block_lengths)

        # ensure there is no data leakage
        S[generate_mask] = 0
        X[generate_mask[block_ids]] = 0
        A[generate_mask[block_ids]] = 0
        ctx_atom_mask = ~generate_mask[block_ids]
        bonds = bonds[ctx_atom_mask[bonds[:, 0]] & ctx_atom_mask[bonds[:, 1]]]

        # encoding context
        self.autoencoder.eval()
        Zh, Zx, _, _, _, _, _, _ = self.autoencoder.encode(
            X, S, A, bonds, chain_ids, generate_mask, block_lengths, lengths, deterministic=self.latent_deterministic
        ) # [Nblock, d_latent], [Nblock, 3]

        # if 'energy_func' in sample_opt:
        #     if sample_opt['energy_func'] is None:
        #         pass
        #     elif sample_opt['energy_func'] == 'default':
        #         sample_opt['energy_func'] = self.latent_geometry_guidance
        #     # otherwise this should be a function
        

        # normalize
        batch_ids = length_to_batch_id(lengths)
        Zx, centers = self._normalize_position(Zx, batch_ids, center_mask)

        # topo embedding for structure prediction
        topo_embedding = self.topo_embedding(A, bonds, length_to_batch_id(block_lengths), generate_mask)
        
        # position embedding
        position_embedding = self.position_encoding(position_ids)

        # is aa embedding
        is_aa_embedding = self.is_aa_embed(is_aa.long())
        
        # condition embedding
        cond_embedding = self.cond_mlp(torch.cat([position_embedding, topo_embedding, is_aa_embedding], dim=-1))
        
        traj = self.gen.sample_adaptive(
            H=Zh,
            X=Zx,
            cond_embedding=cond_embedding,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths,
            **sample_opt
        )
        X_0, H_0, S_pred_logits = traj[-1]
        X_0 = torch.where(generate_mask[:, None].expand_as(X_0), X_0, Zx)
        H_0 = torch.where(generate_mask[:, None].expand_as(H_0), H_0, Zh)

        # unnormalize
        X_0 = self._unnormalize_position(X_0, centers, batch_ids)
        if self.gen.trans_type.cfg['transition'] == 'absorbing':
            S_pred_logits = S_pred_logits[:, :-1]

        if sample_opt.get("return_intermediates", False):
            traj_out = []
            for (Xt, Ht, X_prob) in traj:
                X_unnorm = self._unnormalize_position(
                    torch.where(generate_mask[:, None], Xt, Zx),
                    centers,
                    batch_ids
                )
                H_cur = torch.where(generate_mask[:, None], Ht, Zh)
                
                traj_out.append((X_unnorm, H_cur, X_prob))

            return {
                "traj_out": traj_out,
                "autoencoder_inputs": {
                    "X": X,
                    "S": S,
                    "A": A,
                    "bonds": bonds,
                    "position_ids": position_ids,
                    "chain_ids": chain_ids,
                    "generate_mask": generate_mask,
                    "block_lengths": block_lengths,
                    "lengths": lengths,
                    "is_aa": is_aa,
                    "vae_decode_n_iter": vae_decode_n_iter,
                    "given_latent": (H_0, X_0,S_pred_logits,None)
                },

            }
        else:
            return {
                "traj": traj[0],
                "autoencoder_inputs": {
                    "X": X,
                    "S": S,
                    "A": A,
                    "bonds": bonds,
                    "position_ids": position_ids,
                    "chain_ids": chain_ids,
                    "generate_mask": generate_mask,
                    "block_lengths": block_lengths,
                    "lengths": lengths,
                    "is_aa": is_aa,
                    "vae_decode_n_iter": vae_decode_n_iter,
                    "given_latent": (H_0, X_0,S_pred_logits,None)
                },

            }


        #             return self.autoencoder.generate(
        #     X=X, S=S, A=A, bonds=bonds, position_ids=position_ids,
        #     chain_ids=chain_ids, generate_mask=generate_mask, block_lengths=block_lengths,
        #     lengths=lengths, is_aa=is_aa, given_latent=(H_0, X_0,S_pred_logits,None),
        #     n_iter=vae_decode_n_iter, topo_generate_mask=generate_mask
        # )