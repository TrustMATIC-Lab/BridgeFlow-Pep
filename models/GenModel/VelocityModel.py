from torch import nn
from torch import torch
from utils.nn_utils import SinusoidalTimeEmbeddings
from ..modules.nn import MLP
from ..modules.create_net import create_net
from data.bioparse import VOCAB
class VelocityNet(nn.Module):

    def __init__(
            self,
            input_size,
            hidden_size,
            encoder_type='EPT',
            opt={ 'n_layers': 3 }
        ):
        super().__init__()
        
        edge_embed_size = hidden_size // 4
        self.input_mlp = MLP(
            input_size + hidden_size * 2, # latent variable, cond embedding, time embedding
            hidden_size, hidden_size, 3
        )
        self.encoder = create_net(encoder_type, hidden_size, edge_embed_size, opt)
        self.hidden2input = nn.Linear(hidden_size, input_size)
        self.edge_embedding = nn.Embedding(2, edge_embed_size)
        self.time_embedding = SinusoidalTimeEmbeddings(hidden_size)

    def forward(
            self,
            H_noisy,
            X_noisy,
            cond_embedding,
            edges,
            edge_types,
            generate_mask,
            batch_ids,
            beta,
        ):
        """
        Args:
            H_noisy: (N, hidden_size)
            X_noisy: (N, 3)
            generate_mask: (N)
            batch_ids: (N)
            beta: (N)
        Returns:
            eps_H: (N, hidden_size)
            eps_X: (N, 3)
        """
        t_embed = self.time_embedding(beta)
        in_feat = torch.cat([H_noisy, cond_embedding, t_embed], dim=-1)
        in_feat = self.input_mlp(in_feat)
        edge_embed = self.edge_embedding(edge_types)
        block_ids = torch.arange(in_feat.shape[0], device=in_feat.device)
        
        u_H, u_X = self.encoder(in_feat, X_noisy, block_ids, batch_ids, edges, edge_embed)
        u_H = self.hidden2input(u_H)
        u_X = torch.where(generate_mask[:, None].expand_as(u_X), u_X, torch.zeros_like(u_X)) 
        u_H = torch.where(generate_mask[:, None].expand_as(u_H), u_H, torch.zeros_like(u_H))
        return u_H, u_X


class DiscreteVelocityNet(nn.Module):

    def __init__(
            self,
            input_size,
            hidden_size,
            encoder_type='EPT',
            opt={ 'n_layers': 3 },
            num_type=VOCAB.get_num_block_type(),
            trans_type_opt={}
        ):
        super().__init__()
        self.num_type = num_type
        edge_embed_size = hidden_size // 4
        # Extract dropout from opt, default to 0.0 if not provided
        dropout = opt.get('dropout', 0.0)
        
        self.input_mlp = MLP(
            input_size + hidden_size * 3, # latent variable, cond embedding, time embedding
            hidden_size, hidden_size, 3,
            dropout=dropout
        )
        if trans_type_opt['cfg']['transition'] == 'absorbing':
            self.type_embedding = nn.Embedding(num_type + 1, hidden_size)
            self.S_predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_type+1),
        )
        else:
            self.type_embedding = nn.Embedding(num_type, hidden_size)
            self.S_predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_type),
        )
        self.encoder = create_net(encoder_type, hidden_size, edge_embed_size, opt)
        self.hidden2input = nn.Linear(hidden_size, input_size)
        self.edge_embedding = nn.Embedding(2, edge_embed_size)
        self.time_embedding = SinusoidalTimeEmbeddings(hidden_size)


    def forward(
            self,
            H_noisy,
            X_noisy,
            S_noisy,
            cond_embedding,
            edges,
            edge_types,
            generate_mask,
            batch_ids,
            beta,
        ):
        """
        Args:
            H_noisy: (N, hidden_size)
            X_noisy: (N, 3)
            generate_mask: (N)
            batch_ids: (N)
            beta: (N)
        Returns:
            u_H: (N, hidden_size) - velocity for H
            X_final: (N, 3) - final position (changed from u_X which was velocity)
            S_pred: (N, num_type) - predicted type logits
        """
        
        t_embed = self.time_embedding(beta)
        if S_noisy.dim() > 1:
            S_noisy = S_noisy.argmax(dim=-1)
        S_noisy = self.type_embedding(S_noisy)

        in_feat = torch.cat([H_noisy, cond_embedding, t_embed, S_noisy], dim=-1)
        in_feat = self.input_mlp(in_feat)
        edge_embed = self.edge_embedding(edge_types)
        block_ids = torch.arange(in_feat.shape[0], device=in_feat.device)
        

        
        u_H, X_final = self.encoder(in_feat, X_noisy, block_ids, batch_ids, edges, edge_embed)
        S_pred = self.S_predictor(u_H)
        u_H = self.hidden2input(u_H)
        u_H = torch.where(generate_mask[:, None].expand_as(u_H), u_H, torch.zeros_like(u_H))
        X_final = torch.where(generate_mask[:, None].expand_as(X_final), X_final, torch.zeros_like(X_final)) 
        
        
        return u_H, X_final, S_pred
