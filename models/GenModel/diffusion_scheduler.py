#score-based generative model scheduler
from torch import nn
import torch 
import numpy as np 
from torch_scatter import scatter_add, scatter_mean
from torch.nn import functional as F
import sys
import os
from typing import Callable, Optional, Sequence, Tuple, Union
from torch import Tensor
from torchdiffeq import odeint
from .utils import TrainLossDiscrete,PlaceHolder
from .utils import NoiseDistribution
# from ...utils import register_from_numpy
def register_from_numpy(x):
    x = torch.from_numpy(x).float()
    x = nn.Parameter(x, requires_grad=False)
    return x
import utils
from .utils import expand_tensor_like
import matplotlib.pyplot as plt
import imageio
import os
from tqdm import tqdm
from torch import optim
from abc import ABC, abstractmethod

from .utils import RateMatrixDesigner,sample_discrete_features
from .utils import p_xt_g_x1

def get_scheduler(type,opt):
    if type == 'Diffusion':
        return VPScheduler(**opt)
    elif type == 'FlowMatching':
        return CondOTScheduler(**opt)
    elif type == 'UniMoMo':
        return UniMoMoScheduler(**opt)
    elif type =='DeFoG':
        return DeFoGScheduler(**opt)
    else:
        raise NotImplementedError(f'transition type {type} not implemented')


class BaseDiffusionScheduler(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward_add_noise(self, *args, **kwargs):
        raise NotImplementedError()

    @abstractmethod
    def backward_denoise(self, *args, **kwargs):
        raise NotImplementedError()

    @abstractmethod
    def get_loss(self, *args, **kwargs):
        raise NotImplementedError()


class BaseFlowScheduler(nn.Module, ABC):
    def __init__(self):
        super().__init__()


class VEScheduler(BaseDiffusionScheduler):
    def __init__(self, num_timestep, sigma_min, sigma_max, type='log') -> None:
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.num_timestep = num_timestep
        if type == 'log':
            sigmas = torch.exp(
                torch.linspace(np.log(self.sigma_min), np.log(self.sigma_max), num_timestep + 1)
            )
        else:
            raise NotImplemented('No such VE Schedule Type')

        self.register_buffer('sigmas', sigmas)


class VPScheduler(BaseDiffusionScheduler):
    def __init__(self, num_timestep, beta_start=1e-7, beta_end=2e-3, type='sigmoid', cosine_s=0.008) -> None:
        super().__init__()
    
        betas = self.init_betas(beta_start, beta_end, num_timestep, type, cosine_s)
        alphas = 1. - betas


        self.betas = register_from_numpy(betas)
        self.alphas = register_from_numpy(alphas)

        alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod = register_from_numpy(alphas_cumprod)


        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])
        self.alphas_cumprod_prev = register_from_numpy(alphas_cumprod_prev)

        self.sqrt_alphas_cumprod = register_from_numpy(np.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = register_from_numpy(np.sqrt(1. - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = register_from_numpy(np.sqrt(1. / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = register_from_numpy(np.sqrt(1. / alphas_cumprod - 1))
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        
        self.posterior_mean_c0_coef = register_from_numpy(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.posterior_mean_ct_coef = register_from_numpy(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))
        self.posterior_var = register_from_numpy(posterior_variance)
        self.posterior_logvar = register_from_numpy(np.log(np.append(self.posterior_var[1], self.posterior_var[1:])))

    def init_betas(self, beta_start, beta_end, num_timestep, type, cosine_s):
        def sigmoid(x):
            return 1 / (np.exp(-x) + 1)

        if type == "quad":
            betas = (
                    np.linspace(
                        beta_start ** 0.5,
                        beta_end ** 0.5,
                        num_timestep,
                        dtype=np.float64,
                    )
                    ** 2
            )
        elif type == "linear":
            betas = np.linspace(
                beta_start, beta_end, num_timestep, dtype=np.float64
            )
        elif type == "const":
            betas = beta_end * np.ones(num_timestep, dtype=np.float64)
        elif type == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
            betas = 1.0 / np.linspace(
                num_timestep, 1, num_timestep, dtype=np.float64
            )
        elif type == "sigmoid":
            betas = np.linspace(-6, 6, num_timestep)
            betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
        elif type == 'cosine':
            s = cosine_s
            steps = num_timestep + 1
            x = np.linspace(0, steps, steps)
            alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1])

            alphas = np.clip(alphas, a_min=0.001, a_max=1.)
            # alphas = np.sqrt(alphas)
            betas = 1. - alphas
            # Use sqrt of this, so the alpha in our paper is the alpha_sqrt from the
            # Gaussian diffusion in Ho et al.
        else:
            raise NotImplementedError(type)
        assert betas.shape == (num_timestep,)     
        return betas
    

class CTNVPScheduler(VPScheduler):
    def __init__(self, num_timestep, beta_start=1e-7, beta_end=2e-3, type='sigmoid', cosine_s=0.008) -> None:
        super().__init__(num_timestep, beta_start, beta_end, type, cosine_s)
     # when the type is score, the output of network is '-eps', so that x_pred / sigma = score
        
    def forward_add_noise(self, x, t, batch_idx, gen_flag, noise=None, zero_center=False):
        mask_generate = gen_flag

        if noise is None:
            noise = torch.randn_like(x)
        if zero_center:
            com_noise = scatter_mean(noise, batch_idx, dim=0)[batch_idx]
            pos_noise = noise - scatter_mean(noise, batch_idx, dim=0)[batch_idx]
        
        a = self.alphas_cumprod.index_select(0, t)
        a_expand = a[batch_idx].unsqueeze(-1)

        x_noisy = a_expand.sqrt() * x + (1. - a_expand).sqrt() * noise
        
        if zero_center:
            return torch.where(mask_generate.unsqueeze(-1), x_noisy, x), pos_noise, com_noise
        
        return torch.where(mask_generate.unsqueeze(-1), x_noisy, x), noise

    
    def qxs_x0_xt(self, x0, xt, t, batch):
        # Compute the mean of the diffusion posterior q(x_s | x_t, x_0)
        # where s = t-1
        xs_mean = (self.posterior_mean_c0_coef[t][batch][:,None] * x0 + 
                  self.posterior_mean_ct_coef[t][batch][:,None] * xt )
        return xs_mean

    def backward_remove_noise(self, x_pred, x_noisy, t, batch_idx, gen_flag, type='score'):
        mask_generate = gen_flag
        a = self.alphas_cumprod.index_select(0, t)
        a_expand = a[:,None][batch_idx].expand_as(x_noisy)

        b = self.betas.index_select(0, t)
        b_expand = b[:,None][batch_idx].expand_as(x_noisy)

        nonzero_mask = (1 - (t == 0).float())[batch_idx].unsqueeze(-1)
        
        if type == 'score':
            sigma = (1 - a_expand).sqrt()
            score = - x_pred / sigma
            xs_denoised = (x_noisy + b_expand * score) / (1 - b_expand).sqrt() 
            xs_denoised += nonzero_mask * b_expand.sqrt() * torch.randn_like(x_noisy)
 
        else:
            xs_mean = self.qxs_x0_xt(x0=x_pred, xt=x_noisy, t=t, batch=batch_idx)
            pos_log_variance = self.posterior_logvar[t][batch_idx][:,None]
            xs_denoised = xs_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(x_noisy)

        return torch.where(mask_generate.unsqueeze(-1), xs_denoised, x_noisy)
    
    def xs_mean(self, x_pred, x_noisy, t, batch_idx, gen_flag, type='score'):
        mask_generate = gen_flag
        a = self.alphas_cumprod.index_select(0, t)
        a_expand = a[:,None][batch_idx].expand_as(x_noisy)

        b = self.betas.index_select(0, t)
        b_expand = b[:,None][batch_idx].expand_as(x_noisy)
        
        if type == 'score':
            sigma = (1 - a_expand).sqrt()
            score = - x_pred / sigma
            xs_mean = (x_noisy + b_expand * score) / (1 - b_expand).sqrt() 
            
        else:
            xs_mean = self.qxs_x0_xt(x0=x_pred, xt=x_noisy, t=t, batch=batch_idx)
        return torch.where(mask_generate.unsqueeze(-1), xs_mean, x_noisy)


    def get_loss(self, x_pred, x0, xt, t, gen_flag, batch_idx, type='score'):

        if type == 'score':
            a = self.alphas_cumprod.index_select(0, t)[batch_idx]
            a_expand = a[:,None].expand_as(x_pred)
            sigma = (1 - a_expand).sqrt()
            tgt = (x0 - xt) / sigma # score
            pred = x_pred 
        else:
            tgt = x0
            pred = x_pred

        mse = ((pred - tgt) ** 2).sum(-1)

        loss = scatter_mean((mse[gen_flag]), batch_idx[gen_flag], dim=0)
        pos_info = {'x0': x0, 'xt': xt, 'x_pred': x_pred, 'mask_gen': gen_flag}
        return loss.mean(), pos_info
    
    def get_score_loss(self, pred, tgt, t, gen_flag, batch_idx, score_in=False, info_tag=None):
        a = self.alphas_cumprod.index_select(0, t)[batch_idx]
        a_expand = a[:,None].expand_as(pred)
        sigma = (1 - a_expand).sqrt()
        if score_in:
            noise = tgt / sigma
        else:
            noise = tgt
        
        mse = ((pred - noise) ** 2).sum(-1)

        loss = scatter_mean((mse[gen_flag]), batch_idx[gen_flag], dim=0)
        pos_info = {'eps_0': noise, 'eps_pred': pred, 'score_0': noise * sigma, 
                    'score_pred': pred * sigma, 'mask_gen': gen_flag}
        if info_tag is not None:
            pos_info = {k + '_{}'.format(info_tag):v for k,v in pos_info.items()}
        return loss.mean(), pos_info

class UniMoMoScheduler(VPScheduler):
    def __init__(self,num_timestep, beta_start=None, beta_end=None, type='cosine', cosine_s=0.01):
        super().__init__(num_timestep, beta_start, beta_end, type, cosine_s)
        sigmas = torch.zeros_like(self.betas)
        for i in range(1, self.betas.size(0)):
            sigmas[i] = ((1 - self.alphas[i-1]) / (1 - self.alphas[i])) * self.betas[i]
        sigmas = torch.sqrt(sigmas) 
        self.sigmas = sigmas

    def get_timestamp(self, t):
        # use beta as timestamp
        return self.betas[t]

    def forward_add_noise(self, p_0, mask_generate, batch_ids, t):
        """
        Args:
            p_0: [N, ...]
            mask_generate: [N]
            batch_ids: [N]
            t: [batch_size]
        """
        expand_shape = [p_0.shape[0]] + [1 for _ in p_0.shape[1:]]
        mask_generate = mask_generate.view(*expand_shape)

        alpha_bar = self.alphas_cumprod[t][batch_ids] # [N]

        c0 = torch.sqrt(alpha_bar).view(*expand_shape)
        c1 = torch.sqrt(1 - alpha_bar).view(*expand_shape)

        e_rand = torch.randn_like(p_0)  # [N, 14, 3]
        supervise_e_rand = e_rand.clone()
        p_noisy = c0*p_0 + c1*e_rand
        p_noisy = torch.where(mask_generate.expand_as(p_0), p_noisy, p_0)

        return p_noisy, supervise_e_rand

    def backward_denoise(self, p_t, eps_p, mask_generate, batch_ids, t, guidance=None, guidance_weight=1.0):
        expand_shape = [p_t.shape[0]] + [1 for _ in p_t.shape[1:]]
        mask_generate = mask_generate.view(*expand_shape)

        alpha = self.alphas[t].clamp_min(
            self.alphas[-2]
        )[batch_ids]
        alpha_bar = self.alphas_cumprod[t][batch_ids]
        sigma = self.sigmas.to(t.device)
        sigma = sigma[t][batch_ids].view(*expand_shape)

        c0 = ( 1.0 / torch.sqrt(alpha + 1e-8) ).view(*expand_shape)
        c1 = ( (1 - alpha) / torch.sqrt(1 - alpha_bar + 1e-8) ).view(*expand_shape)

        z = torch.where(
            (t > 1).view(*expand_shape).expand_as(p_t),
            torch.randn_like(p_t),
            torch.zeros_like(p_t),
        )

        if guidance is not None:
            eps_p = eps_p - torch.sqrt(1 - alpha_bar).view(*expand_shape) * guidance * guidance_weight

        # if guidance is not None:
        #     p_next = c0 * (p_t - c1 * eps_p) + sigma * z + sigma * sigma * guidance_weight * guidance
        # else:
        #     p_next = c0 * (p_t - c1 * eps_p) + sigma * z
        p_next = c0 * (p_t - c1 * eps_p) + sigma * z
        p_next = torch.where(mask_generate.expand_as(p_t), p_next, p_t)
        return p_next

class CondOTScheduler(BaseFlowScheduler):
    """
    start from the simplest form of CondOT
    
    """
    def __init__(self):
        super().__init__()

    def get_scheduler(self,t):
        alpha_t = t
        sigma_t = (1-t)
        d_alpha_t = torch.ones_like(t)
        d_sigma_t = -torch.ones_like(t)
        return {'alpha_t':alpha_t, 'sigma_t':sigma_t, 'd_alpha_t':d_alpha_t, 'd_sigma_t':d_sigma_t}
    

    @property
    def T(self):
        return 1.

    def forward_add_noise(self,x_0,generate_mask,batch_ids,t):
        out = self.sample_Xt(x_0,generate_mask,batch_ids,t)
        return out[0], out[1]
        


    def sample_Xt(self,x_1,generate_mask,batch_ids,t_batch):  
        sch = self.get_scheduler(t_batch)
        
        # broadcast to node dimension
        alpha_t = sch['alpha_t'][batch_ids]     # [N]
        sigma_t = sch['sigma_t'][batch_ids]     # [N]
        d_alpha_t = sch['d_alpha_t'][batch_ids]   # [N]
        d_sigma_t = sch['d_sigma_t'][batch_ids]   # [N]

        alpha_t = expand_tensor_like(alpha_t, x_1)
        sigma_t = expand_tensor_like(sigma_t, x_1)
        d_alpha_t = expand_tensor_like(d_alpha_t, x_1)
        d_sigma_t = expand_tensor_like(d_sigma_t, x_1)
        generate_mask = expand_tensor_like(generate_mask, x_1)

        x_0 = torch.randn_like(x_1)
        x_t = sigma_t * x_0 + alpha_t * x_1
        x_t = torch.where(generate_mask, x_t, x_1)

        dx_t = d_sigma_t * x_0 + d_alpha_t * x_1
        return x_t,dx_t,x_0
    

    
    def get_loss(self,ut_pred,ut_target,generate_mask):
        ut_pred = ut_pred[generate_mask]
        ut_target = ut_target[generate_mask]
        losses  = F.mse_loss(ut_pred,ut_target)
        return losses


    def solve_ode(self,
        velocity_model:Callable,
        x_init: Tensor,
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([0.0, 1.0]),
        return_intermediates: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Union[Tensor, Sequence[Tensor]]:


        time_grid = time_grid.to(x_init.device)

        def ode_func(t, x):
            return velocity_model(x=x, t=t, **model_extras)

        ode_opts = {"step_size": step_size} if step_size is not None else {}

        with torch.set_grad_enabled(enable_grad):
            # Approximate ODE solution with numerical ODE solver
            sol = odeint(
                ode_func,
                x_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        if return_intermediates:
            return sol
        else:
            return sol[-1]


class DeFoGScheduler(BaseFlowScheduler):
    def __init__(self,cfg):
        super().__init__()
        self.cfg = cfg
        self.noise_dist = NoiseDistribution(cfg['transition'], cfg['dataset_infos'])
        self.limit_dist = self.noise_dist.get_limit_dist()
        self.rate_matrix_designer = RateMatrixDesigner(
            rdb=self.cfg['sample']['rdb'],
            rdb_crit=self.cfg['sample']['rdb_crit'],
            eta=self.cfg['sample']['eta'],
            omega=self.cfg['sample']['omega'],
            limit_dist=self.limit_dist,
        )
        

        self.train_loss = TrainLossDiscrete(
            self.cfg['model']['lambda_train'],
        )
        
        


    def forward_add_noise(self,X_1,generate_mask, batch_ids, t_batch,y= None,E_1 = None):
        """Sample noise and apply it to the data."""
        noise_data = self.apply_noise(X_1,E_1,y,batch_ids,generate_mask,t_batch)
        return noise_data["X_t"],noise_data["X_1"]

    def apply_noise(self, X, E, y, batch_ids, generate_mask, t_batch):
        """Sample noise and apply it to the data."""
        """
        Args:
            X: [N, 3]
            E: [N, N]
            y: [N]
            generate_mask: [N]
            Not mask X, E, y.cause mask here is to make the value masked
        """
        # Sample a timestep t.
        self.train_loss.reset()
        t_float = t_batch[batch_ids]

        # sample random step
        X_1_label = X
        if E is not None:
            E_1_label = torch.argmax(E, dim=-1)
        else:
            E_1_label = None

        prob_X_t, prob_E_t = p_xt_g_x1(
            X1=X_1_label, E1=E_1_label, t=t_float, limit_dist=self.limit_dist, batch_ids=batch_ids
        )

        # step 4 - sample noised data
        sampled_t = sample_discrete_features(
            probX=prob_X_t, probE=prob_E_t, node_mask=None, batch_ids=batch_ids
        )
        noise_dims = self.noise_dist.get_noise_dims()
        X_t = F.one_hot(sampled_t.X, num_classes=noise_dims["X"])
        if sampled_t.E is not None:
            E_t = F.one_hot(sampled_t.E, num_classes=noise_dims["E"])
        else:
            E_t = None


        # step 5 - create the PlaceHolder
        # z_t = utils.PlaceHolder(X=X_t, E=E_t, y=y).type_as(X_t).mask(generate_mask)
        z_t = PlaceHolder(X=X_t, E=E_t, y=y).type_as(X_t)

        noisy_data = {
            "t": t_float,
            "X_t": z_t.X,
            "E_t": z_t.E,
            "y_t": z_t.y,
            "X_1": X,
            "generate_mask": generate_mask,
        }

        return noisy_data

    def get_loss(self,x_pred,x_target,generate_mask):
        x_pred = x_pred[generate_mask]
        x_target = x_target[generate_mask]
        loss = self.train_loss(
            masked_pred_X=x_pred,
            masked_pred_E=None,
            pred_y=None,
            true_X=x_target,
            true_E=None,
            true_y=None,
            log=False,
        )
        return loss

    @torch.no_grad()
    def sample_step(
        self,
        X_t,
        pred_X,
        generate_mask,
        batch_ids,
        t_batch,
        num_steps=100,
        E_t=None,
        y_t=None,
        pred_E=None,
        pred_y=None,
    ):

        # Sample noise  -- z has size (n_samples, n_nodes, n_features)
    
        step_size = 1 / num_steps
        t_norm = t_batch
        s_norm = t_batch+step_size

        # using round for precision

        # Sample z_s
        sampled_s, discrete_sampled_s,prob_X = self.sample_p_zs_given_zt(
            t_norm,
            s_norm,
            X_t,
            E_t,
            y_t,
            pred_X,
            pred_E,       
            pred_y,
            node_mask=generate_mask,
            batch_ids=batch_ids
        )

        return sampled_s.X, discrete_sampled_s.X,prob_X


    def sample_p_zs_given_zt(
        self,
        t,
        s,
        X_t,
        E_t,
        y_t,
        pred_X,
        pred_E,
        pred_y,
        node_mask=None,
        batch_ids=None,
        # , condition
    ):
        """Samples from zs ~ p(zs | zt). Only used during sampling.
        if last_step, return the graph prediction as well"""

        dt = (s - t)[0]

        # Neural net predictions
        noisy_data = {
            "X_t": X_t,
            "E_t": E_t,
            "y_t": y_t,
            "t": t,
            "node_mask": node_mask,
        }

        # extra_data = self.compute_extra_data(noisy_data)
        # pred = self.forward(noisy_data, extra_data, node_mask)
        # Normalize predictions
        pred_X = F.softmax(pred_X, dim=-1)  # n, d0
        if pred_E is not None:
            pred_E = F.softmax(pred_E, dim=-1)  # n, n, d0
        else:
            pred_E = None
        limit_x = self.limit_dist.X
        limit_e = self.limit_dist.E

        G_1_pred = pred_X, pred_E
        G_t = X_t, E_t

        R_t_X, R_t_E = self.rate_matrix_designer.compute_graph_rate_matrix(
            t,
            node_mask,
            G_t,
            G_1_pred,
            batch_ids
        )

        prob_X, prob_E = self.compute_step_probs(
            R_t_X, R_t_E, X_t, E_t, dt, limit_x, limit_e
        )

        if s[0] == 1.0:
            prob_X, prob_E = pred_X, pred_E

        sampled_s = sample_discrete_features(
            prob_X, prob_E, node_mask=node_mask
        )

        X_s = F.one_hot(sampled_s.X, num_classes=len(limit_x)).float()
        if E_t is not None:
            E_s = F.one_hot(sampled_s.E, num_classes=len(limit_e)).float()
        else:
            E_s = None

        if E_s is not None:
            assert (E_s == torch.transpose(E_s, 1, 2)).all()
            assert (X_t.shape == X_s.shape) and (E_t.shape == E_s.shape)
        else:
            assert (X_t.shape == X_s.shape)

        y_to_save = y_t

        out_one_hot = PlaceHolder(X=X_s, E=E_s, y=y_to_save)
        out_discrete = PlaceHolder(X=X_s, E=E_s, y=y_to_save)
        ref = X_t if X_t is not None else E_t
        out_one_hot = out_one_hot.mask(node_mask).type_as(ref)
        out_discrete = out_discrete.mask(node_mask, collapse=True).type_as(ref)

        return out_one_hot, out_discrete,prob_X

    def compute_step_probs(self, R_t_X, R_t_E, X_t, E_t, dt, limit_x, limit_e):
        step_probs_X = R_t_X * dt  # type: ignore # (B, D, S)
        if R_t_E is not None:
            step_probs_E = R_t_E * dt  # (B, D, S)
        else:
            step_probs_E = None

        # Calculate the on-diagnoal step probabilities
        # 1) Zero out the diagonal entries
        # assert (E_t.argmax(-1) < 4).all()
        step_probs_X.scatter_(-1, X_t.argmax(-1)[ :, None], 0.0)
        if R_t_E is not None:
            step_probs_E.scatter_(-1, E_t.argmax(-1)[ :, :, None], 0.0)

        # 2) Calculate the diagonal entries such that the probability row sums to 1
        step_probs_X.scatter_(
            -1,
            X_t.argmax(-1)[ :, None],
            (1.0 - step_probs_X.sum(dim=-1, keepdim=True)).clamp(min=0.0),
        )
        if R_t_E is not None:
            step_probs_E.scatter_(
                -1,
                E_t.argmax(-1)[ :, :, None],
                (1.0 - step_probs_E.sum(dim=-1, keepdim=True)).clamp(min=0.0),
            )

        # step 2 - merge to the original formulation
        prob_X = step_probs_X.clone()
        if R_t_E is not None:
            prob_E = step_probs_E.clone()
        else:
            prob_E = None

        return prob_X, prob_E


def make_multimodal_target_dist(K: int, peaks=None, widths=None, baseline=0.03, seed=0):
    """
    Build a multi-modal categorical distribution p_target in R^K
    peaks: peak category indices, e.g. [K*0.25, K*0.7]
    widths: width scale for each peak
    """
    torch.manual_seed(seed)
    xs = torch.arange(K).float()
    if peaks is None:
        peaks = [int(0.22 * K), int(0.58 * K), int(0.85 * K)]
    if widths is None:
        widths = [K / 18, K / 12, K / 10]
    mix = torch.zeros(K)
    for c, w in zip(peaks, widths):
        mix += torch.exp(-0.5 * ((xs - c) / (w + 1e-6)) ** 2)
    mix += baseline
    probs = mix / mix.sum()
    return probs  # (K,)

def sample_labels_from_dist(probs: torch.Tensor, n: int) -> torch.Tensor:
    """
    Sample n class labels from a categorical distribution
    """
    with torch.no_grad():
        return torch.multinomial(probs, n, replacement=True)

class DiscreteNet(nn.Module):
    """
    Simple MLP: input = one-hot(X_t) + scalar t; output = logits over x1 classes
    """
    def __init__(self, num_classes: int, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x_onehot: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x_onehot: (B,K); t: (B,) or (B,1)
        if t.dim() == 1:
            t = t[:, None]
        h = torch.cat([x_onehot, t], dim=-1)
        return self.net(h)  # (B, K)

# -----------------------------
# toy training and sampling visualization
# -----------------------------
def train_and_visualize(
    K=16,
    train_size=20000,
    batch_size=1024,
    epochs=30000,
    num_steps=100,
    gif_path="discrete_dfm_evolution.gif",
    device=None
):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(gif_path) or ".", exist_ok=True)

    # target multi-modal distribution
    p_target = make_multimodal_target_dist(K=K).to(device)

    # training labels sampled from target distribution
    X1_all = sample_labels_from_dist(p_target, train_size).to(device)  # (N,)

    # -----------------------------
    # minimal DeFoGScheduler config
    # adjust dataset_infos/transition fields to match your project if needed
    # -----------------------------

    cfg = {
        'transition': 'uniform',
        'dataset_infos': {
            'output_dims': {'X': K, 'E': 1,'y': 1},
        },
        'sample': {
            'rdb': 'general',
            'rdb_crit':'dummy',
            'eta': 0,
            'omega': 0,
        },
        'model': {'lambda_train': [0,0]}
    }
    scheduler = DeFoGScheduler(cfg).to(device)

    # model and optimizer
    net = DiscreteNet(num_classes=K, hidden_dim=256).to(device)
    optim_ = torch.optim.Adam(net.parameters(), lr=2e-4, weight_decay=1e-6)

    # training loop
    net.train()
    for ep in tqdm(range(1, epochs + 1)):
        # sample a training batch
        idx = torch.randint(0, train_size, (batch_size,), device=device)
        X1 = X1_all[idx]  # (B,)

        # sample t in [0,1]
        t_batch = torch.rand(batch_size, device=device)
        batch_ids = torch.arange(batch_size, device=device, dtype=torch.long)
        generate_mask = torch.ones(batch_size, device=device, dtype=torch.bool)

        # add noise via scheduler
        X_t, X1_target = scheduler.forward_add_noise(
            X_1=X1,
            generate_mask=generate_mask,
            batch_ids=batch_ids,
            t_batch=t_batch,
            y=None,
            E_1=None
        )
        # X_t: (B,K) one-hot; X1_target: (B,) labels

        # predict x1 logits
        logits = net(X_t.float(), t_batch)  # (B, K)

        # discrete training loss (CE on x1)
        true_onehot = F.one_hot(X1_target.long(), num_classes=K).float()
        loss = scheduler.get_loss(
            x_pred=logits,
            x_target=true_onehot,
            generate_mask=generate_mask
        )

        optim_.zero_grad()
        loss.backward()
        optim_.step()

        if ep % 100 == 0:
            with torch.no_grad():
                pred_acc = (logits.argmax(-1) == X1_target).float().mean().item()
            print(f"[Ep {ep:04d}] loss={loss.item():.4f} | batch acc={pred_acc*100:.2f}%")

    # -----------------------------
    # sampling and GIF export
    # -----------------------------
    net.eval()
    frames = []

    # init from scheduler.limit_dist.X
    limit_probs = scheduler.limit_dist.X.to(device)  # (K,)
    B_vis = 20000  # particles for smoother histogram
    X_t_labels = sample_labels_from_dist(limit_probs, B_vis).to(device)
    X_t_onehot = F.one_hot(X_t_labels, num_classes=K).float()

    # target distribution reference
    target_np = p_target.detach().cpu().numpy()

    for step in range(num_steps):
        cur_t = step / num_steps
        t_batch = torch.full((B_vis,), cur_t, device=device)
        batch_ids = torch.arange(B_vis, device=device, dtype=torch.long)
        node_mask = torch.ones(B_vis, device=device, dtype=torch.bool)

        # logits for scheduler step
        with torch.no_grad():
            logits = net(X_t_onehot, t_batch)    # (B, K)
            # scheduler single step
            X_s_onehot, X_s_discrete, prob_X = scheduler.sample_step(
                X_t=X_t_onehot,
                pred_X=logits,
                generate_mask=node_mask,
                batch_ids=batch_ids,
                t_batch=t_batch,
                num_steps=num_steps,
                E_t=None,
                y_t=None,
                pred_E=None,
                pred_y=None,
            )

        # update state
        X_t_onehot = X_s_onehot  # (B, K) one-hot
        X_t_labels = X_t_onehot.argmax(-1)  # (B,)

        # plot empirical vs target distribution
        hist = torch.bincount(X_t_labels, minlength=K).float() / float(B_vis)
        hist_np = hist.cpu().numpy()

        # optional mean step transition prob
        if prob_X is not None:
            mean_prob_np = prob_X.mean(dim=0).detach().cpu().numpy()
        else:
            mean_prob_np = None

        # render one frame
        fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
        ind = np.arange(K)

        ax.bar(ind - 0.25, hist_np, width=0.25, label="Empirical", alpha=0.85)
        ax.bar(ind, target_np, width=0.25, label="Target", alpha=0.60)
        if mean_prob_np is not None:
            ax.bar(ind + 0.25, mean_prob_np, width=0.25, label="Mean step prob", alpha=0.60)

        ax.set_ylim(0.0, max(0.25, 1.1 * max(hist_np.max(), target_np.max())))
        ax.set_xticks(ind)
        ax.set_xlabel("Category")
        ax.set_ylabel("Probability")
        ax.set_title(f"Discrete DFM Sampling — step {step+1}/{num_steps}, t={cur_t:.2f}")
        ax.legend(frameon=False, ncols=3, loc="upper right")

        fig.canvas.draw()
        frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(frame)
        plt.close(fig)

    # write GIF
    imageio.mimsave(gif_path, frames, duration=0.08)
    print(f"GIF saved to: {gif_path}")

# -----------------------------
# entry point
# -----------------------------
if __name__ == "__main__":
    train_and_visualize( 
        K=25,
        train_size=3000,
        batch_size=2048,
        epochs=30000,
        num_steps=100,
        gif_path="./models/GenModel/test_result/DeFoG_diffusion.gif",
    )

