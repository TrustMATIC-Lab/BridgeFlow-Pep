from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.nn import KLDivLoss
from torchmetrics import Metric

def expand_tensor_like(input_tensor: Tensor, expand_to: Tensor) -> Tensor:
    """`input_tensor` is a 1d vector of length equal to the batch size of `expand_to`,
    expand `input_tensor` to have the same shape as `expand_to` along all remaining dimensions.

    Args:
        input_tensor (Tensor): (batch_size,).
        expand_to (Tensor): (batch_size, ...).

    Returns:
        Tensor: (batch_size, ...).
    """
    assert input_tensor.ndim == 1, "Input tensor must be a 1d vector."
    assert (
        input_tensor.shape[0] == expand_to.shape[0]
    ), f"The first (batch_size) dimension must match. Got shape {input_tensor.shape} and {expand_to.shape}."

    dim_diff = expand_to.ndim - input_tensor.ndim

    t_expanded = input_tensor.clone()
    t_expanded = t_expanded.reshape(-1, *([1] * dim_diff))

    return t_expanded.expand_as(expand_to)


class StatePacker:
    def __init__(self, h_dim: int, x_dim: int = 3):
        self.h_dim = h_dim
        self.x_dim = x_dim

    def pack(self, H: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        return torch.cat([H, X], dim=-1)

    def unpack(self, z: torch.Tensor):
        H = z[:, :self.h_dim]
        X = z[:, self.h_dim:self.h_dim + self.x_dim]
        return H, X


class PlaceHolder:
    def __init__(self, X, E, y):
        self.X = X
        self.E = E
        self.y = y

    def type_as(self, x: torch.Tensor):
        """Changes the device and dtype of X, E, y."""
        self.X = self.X.type_as(x)
        self.E = self.E.type_as(x) if self.E is not None else None
        self.y = self.y.type_as(x) if self.y is not None else None
        return self

    def to_device(self, device):
        """Changes the device and dtype of X, E, y."""
        self.X = self.X.to(device)
        self.E = self.E.to(device)
        self.y = self.y.to(device) if self.y is not None else None
        return self

    def mask(self, node_mask, collapse=False):
        x_mask = node_mask.unsqueeze(-1)  # bs, n, 1
        e_mask1 = x_mask.unsqueeze(2)  # bs, n, 1, 1
        e_mask2 = x_mask.unsqueeze(1)  # bs, 1, n, 1

        if collapse:
            self.X = torch.argmax(self.X, dim=-1)
            if self.E is not None:
                self.E = torch.argmax(self.E, dim=-1)

            self.X[node_mask == 0] = -1
            if self.E is not None:
                self.E[(e_mask1 * e_mask2).squeeze(-1) == 0] = -1
        else:
            self.X = self.X * x_mask
            if self.E is not None:
                self.E = self.E * e_mask1 * e_mask2
                assert torch.allclose(self.E, torch.transpose(self.E, 1, 2))
        return self

    def __repr__(self):
        return (
            f"X: {self.X.shape if type(self.X) == torch.Tensor else self.X} -- "
            + f"E: {self.E.shape if type(self.E) == torch.Tensor else self.E} -- "
            + f"y: {self.y.shape if type(self.y) == torch.Tensor else self.y}"
        )

    def split(self, node_mask):
        """Split a PlaceHolder representing a batch into a list of placeholders representing individual graphs."""
        graph_list = []
        batch_size = self.X.shape[0]
        for i in range(batch_size):
            n = torch.sum(node_mask[i], dim=0)
            x = self.X[i, :n]
            e = self.E[i, :n, :n]
            y = self.y[i] if self.y is not None else None
            graph_list.append(PlaceHolder(X=x, E=e, y=y))
        return graph_list

class CrossEntropyMetric(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total_ce", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor, weight: Tensor = None) -> None:
        """Update state with predictions and targets.
        preds: Predictions from model   (bs * n, d) or (bs * n * n, d)
        target: Ground truth values     (bs * n, d) or (bs * n * n, d)."""
        target = torch.argmax(target, dim=-1)
        if weight is not None:
            output = F.cross_entropy(
                preds,
                target,
                reduction="none",
                weight=None,
            )
            output = (output * weight).sum()
        else:
            output = F.cross_entropy(
                preds,
                target,
                reduction="sum",
                weight=None,
            )
        # output = F.cross_entropy(preds, target, reduction="sum")
        self.total_ce += output
        self.total_samples += preds.size(0)

    def compute(self):
        return self.total_ce / self.total_samples


class KLDMetric(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total_ce", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor, weight: Tensor = None) -> None:
        """Update state with predictions and targets.
        preds: Predictions from model   (bs * n, d) or (bs * n * n, d)
        target: Ground truth values     (bs * n, d) or (bs * n * n, d)."""
        # target = torch.argmax(target, dim=-1)
        if weight is not None:
            output = KLDivLoss(reduction="none")(
                preds,
                target,
            )
            output = (output * weight).sum()
        else:
            output = KLDivLoss(reduction="none")(
                preds,
                target,
            )

        output[output.isnan()] = 0  # zero-out masked places

        output = output.sum()
        # output = F.cross_entropy(preds, target, reduction="sum")
        self.total_ce += output
        self.total_samples += preds.size(0)

    def compute(self):
        return self.total_ce / self.total_samples

class TrainLossDiscrete(nn.Module):
    """Train with Cross entropy"""

    def __init__(self, lambda_train, kld=False):
        super().__init__()
        self.lambda_train = lambda_train
        if not kld:
            self.node_loss = CrossEntropyMetric()
            self.edge_loss = CrossEntropyMetric()
        else:
            self.node_loss = KLDMetric()
            self.edge_loss = KLDMetric()
        self.y_loss = CrossEntropyMetric()

#     def forward(
#         self,
#         masked_pred_X,
#         masked_pred_E,
#         pred_y,
#         true_X,
#         true_E,
#         true_y,
#         log: bool,
#     ):
#         """Compute train metrics
#         masked_pred_X : tensor -- (bs, n, dx)
#         masked_pred_E : tensor -- (bs, n, n, de)
#         pred_y : tensor -- (bs, )
#         true_X : tensor -- (bs, n, dx)
#         true_E : tensor -- (bs, n, n, de)
#         true_y : tensor -- (bs, )
#         log : boolean."""
# # ---------- X ----------
#         true_X = torch.reshape(true_X, (-1, true_X.size(-1)))  # (bs*n, dx)
#         masked_pred_X = torch.reshape(masked_pred_X, (-1, masked_pred_X.size(-1)))  # (bs*n, dx)
#         mask_X = (true_X != 0.0).any(dim=-1)
#         flat_true_X = true_X[mask_X, :]
#         flat_pred_X = masked_pred_X[mask_X, :]
#         loss_X = self.node_loss(flat_pred_X, flat_true_X) if flat_true_X.numel() > 0 else 0.0

#         # edges (optional)
#         if (true_E is None) or (masked_pred_E is None):
#             loss_E = 0.0
#         else:
#             true_E = torch.reshape(true_E, (-1, true_E.size(-1)))              # (bs*n*n, de)
#             masked_pred_E = torch.reshape(masked_pred_E, (-1, masked_pred_E.size(-1)))  # (bs*n*n, de)
#             mask_E = (true_E != 0.0).any(dim=-1)
#             flat_true_E = true_E[mask_E, :]
#             flat_pred_E = masked_pred_E[mask_E, :]
#             loss_E = self.edge_loss(flat_pred_E, flat_true_E) if flat_true_E.numel() > 0 else 0.0

#         # global (y) loss, optional
#         if (true_y is None) or (pred_y is None):
#             loss_y = 0.0
#         else:
#             # skip empty tensors
#             loss_y = self.y_loss(pred_y, true_y) if (isinstance(true_y, torch.Tensor) and true_y.numel() > 0) else 0.0

#         return loss_X + self.lambda_train[0] * loss_E + self.lambda_train[1] * loss_y
    def forward(
        self,
        masked_pred_X,   # [N, dx] logits
        masked_pred_E,   # [N, N, de] or None
        pred_y,
        true_X,          # [N] labels or [N, dx] one-hot
        true_E,          # [N, N] labels / [N, N, de] one-hot / None
        true_y,
        log: bool,
    ):
        # node (X) loss
        # convert true_X to one-hot [N, dx]
        assert masked_pred_X is not None, "masked_pred_X must be provided"
        dx = masked_pred_X.size(-1)
        if true_X is None:
            raise ValueError("true_X must be provided")
        if true_X.dim() == 1 or true_X.size(-1) != dx:
            # label -> one-hot
            true_X = torch.nn.functional.one_hot(true_X.long(), num_classes=dx).float()
        # mask out all-zero rows
        mask_X = (true_X != 0.0).any(dim=-1)  # [N]
        flat_pred_X = masked_pred_X[mask_X, :]          # [N_eff, dx]
        flat_true_X = true_X[mask_X, :]                  # [N_eff, dx]
        loss_X = self.node_loss(flat_pred_X, flat_true_X) if flat_true_X.numel() > 0 else 0.0

        # edge (E) loss, optional
        if (true_E is None) or (masked_pred_E is None):
            loss_E = 0.0
        else:
            de = masked_pred_E.size(-1) if masked_pred_E.dim() == 3 else None
            # convert true_E to one-hot
            if true_E.dim() == 2 and de is not None:
                true_E = torch.nn.functional.one_hot(true_E.long(), num_classes=de).float()
            elif true_E.dim() == 3 and de is None:
                de = true_E.size(-1)
            # flatten for loss computation
            true_E_2d = true_E.view(-1, true_E.size(-1))          # [(N*N), de]
            pred_E_2d = masked_pred_E.view(-1, masked_pred_E.size(-1))  # [(N*N), de]
            mask_E = (true_E_2d != 0.0).any(dim=-1)               # [(N*N)]
            flat_true_E = true_E_2d[mask_E, :]
            flat_pred_E = pred_E_2d[mask_E, :]
            loss_E = self.edge_loss(flat_pred_E, flat_true_E) if flat_true_E.numel() > 0 else 0.0

        # global (y) loss, optional
        if (true_y is None) or (pred_y is None):
            loss_y = 0.0
        else:
            # metric handles pred_y/true_y shape internally
            loss_y = self.y_loss(pred_y, true_y) if (isinstance(true_y, torch.Tensor) and true_y.numel() > 0) else 0.0

        return loss_X + self.lambda_train[0] * loss_E + self.lambda_train[1] * loss_y
    def reset(self):
        for metric in [self.node_loss, self.edge_loss, self.y_loss]:
            metric.reset()

    def log_epoch_metrics(self):
        epoch_node_loss = (
            self.node_loss.compute() if self.node_loss.total_samples > 0 else -1
        )
        epoch_edge_loss = (
            self.edge_loss.compute() if self.edge_loss.total_samples > 0 else -1
        )
        epoch_y_loss = (
            self.y_loss.compute() if self.y_loss.total_samples > 0 else -1
        )

        to_log = {
            "train_epoch/x_CE": epoch_node_loss,
            "train_epoch/E_CE": epoch_edge_loss,
            "train_epoch/y_CE": epoch_y_loss,
        }
        if wandb.run:
            wandb.log(to_log, commit=False)

        return to_log


class NoiseDistribution:

    def __init__(self, model_transition, dataset_infos):

        self.x_num_classes = dataset_infos['output_dims']["X"]
        self.e_num_classes = dataset_infos['output_dims']["E"]
        self.y_num_classes = dataset_infos['output_dims']["y"]
        self.x_added_classes = 0
        self.e_added_classes = 0
        self.y_added_classes = 0
        self.transition = model_transition

        if model_transition == "uniform":
            x_limit = torch.ones(self.x_num_classes) / self.x_num_classes
            e_limit = torch.ones(self.e_num_classes) / self.e_num_classes

        elif model_transition == "absorbfirst":
            x_limit = torch.zeros(self.x_num_classes)
            x_limit[0] = 1
            e_limit = torch.zeros(self.e_num_classes)
            e_limit[0] = 1

        elif model_transition == "argmax":
            node_types = dataset_infos.node_types.float()
            x_marginals = node_types / torch.sum(node_types)

            edge_types = dataset_infos.edge_types.float()
            e_marginals = edge_types / torch.sum(edge_types)

            x_max_dim = torch.argmax(x_marginals)
            e_max_dim = torch.argmax(e_marginals)
            x_limit = torch.zeros(self.x_num_classes)
            x_limit[x_max_dim] = 1
            e_limit = torch.zeros(self.e_num_classes)
            e_limit[e_max_dim] = 1

        elif model_transition == "absorbing":
            # only add virtual classes when there are several
            if self.x_num_classes > 1:
                # if self.x_num_classes >= 1:
                self.x_num_classes += 1
                self.x_added_classes = 1
            if self.e_num_classes > 1:
                self.e_num_classes += 1
                self.e_added_classes = 1

            x_limit = torch.zeros(self.x_num_classes)
            x_limit[-1] = 1
            e_limit = torch.zeros(self.e_num_classes)
            e_limit[-1] = 1

        elif model_transition == "marginal":

            node_types = dataset_infos.node_types.float()
            x_limit = node_types / torch.sum(node_types)

            edge_types = dataset_infos.edge_types.float()
            e_limit = edge_types / torch.sum(edge_types)

        elif model_transition == "edge_marginal":
            x_limit = torch.ones(self.x_num_classes) / self.x_num_classes

            edge_types = dataset_infos.edge_types.float()
            e_limit = edge_types / torch.sum(edge_types)

        elif model_transition == "node_marginal":
            e_limit = torch.ones(self.e_num_classes) / self.e_num_classes

            node_types = dataset_infos.node_types.float()
            x_limit = node_types / torch.sum(node_types)

        else:
            raise ValueError(f"Unknown transition model: {model_transition}")

        y_limit = torch.ones(self.y_num_classes) / self.y_num_classes  # typically dummy
        print(
            f"Limit distribution of the classes | Nodes: {x_limit} | Edges: {e_limit}"
        )
        self.limit_dist = PlaceHolder(X=x_limit, E=e_limit, y=y_limit)

    def update_input_output_dims(self, input_dims):
        input_dims["X"] += self.x_added_classes
        input_dims["E"] += self.e_added_classes
        input_dims["y"] += self.y_added_classes

    def update_dataset_infos(self, dataset_infos):
        if hasattr(dataset_infos, "atom_decoder"):
            dataset_infos.atom_decoder = (
                dataset_infos.atom_decoder + ["Y"] * self.x_added_classes
            )

    def get_limit_dist(self):
        return self.limit_dist

    def get_noise_dims(self):
        return {
            "X": len(self.limit_dist.X),
            "E": len(self.limit_dist.E),
            "y": len(self.limit_dist.E),
        }

    def ignore_virtual_classes(self, X, E, y=None):
        if self.transition == "absorbing":
            new_X = X[..., : -self.x_added_classes]
            new_E = E[..., : -self.e_added_classes]
            new_y = y[..., : -self.y_added_classes] if y is not None else None
            return new_X, new_E, new_y
        else:
            return X, E, y

    def add_virtual_classes(self, X, E, y=None):
        x_virtual = torch.zeros_like(X[..., :1]).repeat(1, 1, self.x_added_classes)
        new_X = torch.cat([X, x_virtual], dim=-1)

        e_virtual = torch.zeros_like(E[..., :1]).repeat(1, 1, 1, self.e_added_classes)
        new_E = torch.cat([E, e_virtual], dim=-1)

        if y is not None:
            y_virtual = torch.zeros_like(y[..., :1]).repeat(1, self.y_added_classes)
            new_y = torch.cat([y, y_virtual], dim=-1)
        else:
            new_y = None

        return new_X, new_E, new_y

class RateMatrixDesigner:

    def __init__(self, rdb, rdb_crit, eta, omega, limit_dist):

        self.omega = omega  # target guidance
        self.eta = eta  # stochasticity
        # Different designs of R^db
        self.rdb = rdb
        self.rdb_crit = rdb_crit
        self.limit_dist = limit_dist
        self.num_classes_X = len(self.limit_dist.X)
        self.num_classes_E = len(self.limit_dist.E)

        print(
            f"RateMatrixDesigner: rdb={rdb}, rdb_crit={rdb_crit}, eta={eta}, omega={omega}"
        )

    def compute_graph_rate_matrix(self, t, node_mask, G_t, G_1_pred,batch_ids):

        X_t, E_t = G_t
        X_1_pred, E_1_pred = G_1_pred

        X_t_label = X_t.argmax(-1, keepdim=True)
        if E_t is not None:
            E_t_label = E_t.argmax(-1, keepdim=True)
        else:
            E_t_label = None
            
        sampled_G_1 = sample_discrete_features(
            X_1_pred,
            E_1_pred,
            node_mask=node_mask,
            batch_ids=batch_ids
        )
        X_1_sampled = sampled_G_1.X
        E_1_sampled = sampled_G_1.E

        dfm_variables = self.compute_dfm_variables(
            t, X_t_label, E_t_label, X_1_sampled, E_1_sampled,batch_ids
        )

        Rstar_t_X, Rstar_t_E = self.compute_Rstar(dfm_variables)

        Rdb_t_X, Rdb_t_E = self.compute_RDB(
            X_t_label,
            E_t_label,
            X_1_pred,
            E_1_pred,
            X_1_sampled,
            E_1_sampled,
            node_mask,
            t,
            dfm_variables,
        )

        Rtg_t_X, Rtg_t_E = self.compute_R_tg(
            X_1_sampled,
            E_1_sampled,
            X_t_label,
            E_t_label,
            dfm_variables,
        )

        # sum to get the final R_t_X and R_t_E
        R_t_X = Rstar_t_X + Rdb_t_X + Rtg_t_X
        if E_t_label is not None:
            R_t_E = Rstar_t_E + Rdb_t_E + Rtg_t_E
        else:
            R_t_E = None

        # Stabilize rate matrices
        R_t_X, R_t_E = self.stabilize_rate_matrix(R_t_X, R_t_E, dfm_variables)

        return R_t_X, R_t_E

    def compute_dfm_variables(self, t, X_t_label, E_t_label, X_1_sampled, E_1_sampled,batch_ids):

        dt_p_vals_X, dt_p_vals_E = dt_p_xt_g_x1(
            X_1_sampled,
            E_1_sampled,
            self.limit_dist,
        )  #  (bs, n, dx), (bs, n, n, de)

        dt_p_vals_at_Xt = dt_p_vals_X.gather(-1, X_t_label).squeeze(-1)  # (bs, n, )
        if E_t_label is not None:
            dt_p_vals_at_Et = dt_p_vals_E.gather(-1, E_t_label).squeeze(-1)  # (bs, n, n, )
        else:
            dt_p_vals_at_Et = None

        pt_vals_X, pt_vals_E = p_xt_g_x1(
            X_1_sampled,
            E_1_sampled,
            t,
            self.limit_dist,
            batch_ids
        )  #
        pt_vals_at_Xt = pt_vals_X.gather(-1, X_t_label).squeeze(-1)  # (bs, n, )
        if E_t_label is not None:
            pt_vals_at_Et = pt_vals_E.gather(-1, E_t_label).squeeze(-1)  # (bs, n, n, )
        else:
            pt_vals_at_Et = None

        Z_t_X = torch.count_nonzero(pt_vals_X, dim=-1)  # (bs, n)
        if E_t_label is not None:
            Z_t_E = torch.count_nonzero(pt_vals_E, dim=-1)  # (bs, n, n)
        else:
            Z_t_E = None

        dfm_variables = {
            "pt_vals_X": pt_vals_X,
            "pt_vals_E": pt_vals_E,
            "pt_vals_at_Xt": pt_vals_at_Xt,
            "pt_vals_at_Et": pt_vals_at_Et,
            "dt_p_vals_X": dt_p_vals_X,
            "dt_p_vals_E": dt_p_vals_E,
            "dt_p_vals_at_Xt": dt_p_vals_at_Xt,
            "dt_p_vals_at_Et": dt_p_vals_at_Et,
            "Z_t_X": Z_t_X,
            "Z_t_E": Z_t_E,
        }

        return dfm_variables

    def compute_Rstar(self, dfm_variables):

        # Unpack needed variables
        dt_p_vals_X = dfm_variables["dt_p_vals_X"]
        dt_p_vals_E = dfm_variables["dt_p_vals_E"]
        dt_p_vals_at_Xt = dfm_variables["dt_p_vals_at_Xt"]
        dt_p_vals_at_Et = dfm_variables["dt_p_vals_at_Et"]
        pt_vals_at_Xt = dfm_variables["pt_vals_at_Xt"]
        pt_vals_at_Et = dfm_variables["pt_vals_at_Et"]
        Z_t_X = dfm_variables["Z_t_X"]
        Z_t_E = dfm_variables["Z_t_E"]

        # Numerator of R_t^*
        inner_X = dt_p_vals_X - dt_p_vals_at_Xt[:, None]
        if Z_t_E is not None:
            inner_E = dt_p_vals_E - dt_p_vals_at_Et[:, :, None]
        else:
            inner_E = None
        Rstar_t_numer_X = F.relu(inner_X)  # (bs, n, dx)
        if Z_t_E is not None:
            Rstar_t_numer_E = F.relu(inner_E)  # (bs, n, n, de)
        else:
            Rstar_t_numer_E = None

        # Denominator
        Rstar_t_denom_X = Z_t_X * pt_vals_at_Xt  # (bs, n)
        if Z_t_E is not None:
            Rstar_t_denom_E = Z_t_E * pt_vals_at_Et  # (bs, n, n)
        else:
            Rstar_t_denom_E = None

        # Final R^\star
        Rstar_t_X = Rstar_t_numer_X / Rstar_t_denom_X[ :, None]  # (bs, n, dx)
        if Z_t_E is not None:
            Rstar_t_E = Rstar_t_numer_E / Rstar_t_denom_E[:, :, :, None]  # (B, n, n, de)
        else:
            Rstar_t_E = None

        return Rstar_t_X, Rstar_t_E

    def compute_RDB(
        self,
        X_t_label,
        E_t_label,
        X_1_pred,
        E_1_pred,
        X_1_sampled,
        E_1_sampled,
        node_mask,
        t,
        dfm_variables,
    ):
        # unpack needed variables
        pt_vals_X = dfm_variables["pt_vals_X"]
        pt_vals_E = dfm_variables["pt_vals_E"]

        # dimensions
        dx = pt_vals_X.shape[-1]
        if E_t_label is not None:
            de = pt_vals_E.shape[-1]
        else:
            de = 1

        # build mask for Rdb
        if self.rdb == "general":
            x_mask = torch.ones_like(pt_vals_X)
            if E_t_label is not None:
                e_mask = torch.ones_like(pt_vals_E)
            else:
                e_mask = None

        elif self.rdb == "marginal":
            x_limit = self.limit_dist.X
            e_limit = self.limit_dist.E

            Xt_marginal = x_limit[X_t_label]
            Et_marginal = e_limit[E_t_label]

            x_mask = x_limit.repeat(X_t_label.shape[0], X_t_label.shape[1], 1)
            if E_t_label is not None:
                e_mask = e_limit.repeat(
                    E_t_label.shape[0], E_t_label.shape[1], E_t_label.shape[2], 1
                )
            else:
                e_mask = None

            x_mask = x_mask > Xt_marginal
            e_mask = e_mask > Et_marginal

        elif self.rdb == "column":
            # Get column idx to pick
            if self.rdb_crit == "max_marginal":
                x_column_idxs = self.limit_dist.X.argmax(keepdim=True).expand(
                    X_t_label.shape
                )
                e_column_idxs = self.limit_dist.E.argmax(keepdim=True).expand(
                    E_t_label.shape
                )
            elif self.rdb_crit == "x_t":
                x_column_idxs = X_t_label
                e_column_idxs = E_t_label
            elif self.rdb_crit == "abs_state":
                x_column_idxs = torch.ones_like(X_t_label) * (dx - 1)
                e_column_idxs = torch.ones_like(E_t_label) * (de - 1)
            elif self.rdb_crit == "p_x1_g_xt":
                x_column_idxs = X_1_pred.argmax(dim=-1, keepdim=True)
                e_column_idxs = E_1_pred.argmax(dim=-1, keepdim=True)
            elif self.rdb_crit == "x_1":  # as in paper, uniform
                x_column_idxs = X_1_sampled.unsqueeze(-1)
                e_column_idxs = E_1_sampled.unsqueeze(-1)
            elif self.rdb_crit == "p_xt_g_x1":
                x_column_idxs = pt_vals_X.argmax(dim=-1, keepdim=True)
                e_column_idxs = pt_vals_E.argmax(dim=-1, keepdim=True)
            elif self.rdb_crit == "xhat_t":
                sampled_1_hat = sample_discrete_features(
                    pt_vals_X,
                    pt_vals_E,
                    node_mask=node_mask,
                )
                x_column_idxs = sampled_1_hat.X.unsqueeze(-1)
                e_column_idxs = sampled_1_hat.E.unsqueeze(-1)
            else:
                raise NotImplementedError

            # create mask based on columns picked
            x_mask = F.one_hot(x_column_idxs.squeeze(-1), num_classes=dx)
            x_mask[(x_column_idxs == X_t_label).squeeze(-1)] = 1.0
            e_mask = F.one_hot(e_column_idxs.squeeze(-1), num_classes=de)
            e_mask[(e_column_idxs == E_t_label).squeeze(-1)] = 1.0

        elif self.rdb == "entry":
            if self.rdb_crit == "abs_state":
                # select last index
                x_masked_idx = torch.tensor(
                    dx
                    - 1  # delete -1 for the last index
                    # dx - 1
                ).to(
                    self.device
                )  # leaving this for now, can change later if we want to explore it a bit more
                e_masked_idx = torch.tensor(de - 1).to(self.device)

                x1_idxs = X_1_sampled.unsqueeze(-1)  # (bs, n, 1)
                e1_idxs = E_1_sampled.unsqueeze(-1)  # (bs, n, n, 1)
            if self.rdb_crit == "first":  # here in all datasets it's the argmax
                # select last index
                x_masked_idx = torch.tensor(0).to(
                    self.device
                )  # leaving this for now, can change later if we want to explore it a bit more
                e_masked_idx = torch.tensor(0).to(self.device)

                x1_idxs = X_1_sampled.unsqueeze(-1)  # (bs, n, 1)
                e1_idxs = E_1_sampled.unsqueeze(-1)  # (bs, n, n, 1)
            else:
                raise NotImplementedError

            # create mask based on columns picked
            # bs, n, _ = X_t_label.shape
            # x_mask = torch.zeros((bs, n, dx), device=self.device)  # (bs, n, dx)
            x_mask = torch.zeros_like(pt_vals_X)  # (bs, n, dx)
            xt_in_x1 = (X_t_label == x1_idxs).squeeze(-1)  # (bs, n, 1)
            x_mask[xt_in_x1] = F.one_hot(x_masked_idx, num_classes=dx).float()
            xt_in_masked = (X_t_label == x_masked_idx).squeeze(-1)
            x_mask[xt_in_masked] = F.one_hot(
                x1_idxs.squeeze(-1), num_classes=dx
            ).float()[xt_in_masked]

            # e_mask = torch.zeros((bs, n, n, de), device=self.device)  # (bs, n, dx)
            e_mask = torch.zeros_like(pt_vals_E)
            et_in_e1 = (E_t_label == e1_idxs).squeeze(-1)
            e_mask[et_in_e1] = F.one_hot(e_masked_idx, num_classes=de).float()
            et_in_masked = (E_t_label == e_masked_idx).squeeze(-1)
            e_mask[et_in_masked] = F.one_hot(
                e1_idxs.squeeze(-1), num_classes=de
            ).float()[et_in_masked]

        else:
            raise NotImplementedError(f"Not implemented rdb type: {self.rdb}")

        # stochastic rate matrix
        Rdb_t_X = pt_vals_X * x_mask * self.eta
        if E_t_label is not None:
            Rdb_t_E = pt_vals_E * e_mask * self.eta
        else:
            Rdb_t_E = None

        return Rdb_t_X, Rdb_t_E

    def compute_R_tg(
        self,
        X_1_sampled,
        E_1_sampled,
        X_t_label,
        E_t_label,
        dfm_variables,
    ):
        """Target guidance rate matrix"""

        # Unpack needed variables
        pt_vals_at_Xt = dfm_variables["pt_vals_at_Xt"]
        pt_vals_at_Et = dfm_variables["pt_vals_at_Et"]
        Z_t_X = dfm_variables["Z_t_X"]
        Z_t_E = dfm_variables["Z_t_E"]

        # Numerator
        X1_onehot = F.one_hot(X_1_sampled, num_classes=self.num_classes_X).float()
        if E_t_label is not None:
            E1_onehot = F.one_hot(E_1_sampled, num_classes=self.num_classes_E).float()
        else:
            E1_onehot = None
        mask_X = X_1_sampled.unsqueeze(-1) != X_t_label
        if E_t_label is not None:
            mask_E = E_1_sampled.unsqueeze(-1) != E_t_label
        else:
            mask_E = None

        Rtg_t_numer_X = X1_onehot * self.omega * mask_X
        if E_t_label is not None:
            Rtg_t_numer_E = E1_onehot * self.omega * mask_E
        else:
            Rtg_t_numer_E = None

        # Denominator
        denom_X = Z_t_X * pt_vals_at_Xt  # (bs, n)
        if E_t_label is not None:
            denom_E = Z_t_E * pt_vals_at_Et  # (bs, n, n)
        else:
            denom_E = None

        # Final R^TG
        Rtg_t_X = Rtg_t_numer_X / denom_X[:, None]
        if E_t_label is not None:
            Rtg_t_E = Rtg_t_numer_E / denom_E[:, :, None]
        else:
            Rtg_t_E = None

        return Rtg_t_X, Rtg_t_E

    def stabilize_rate_matrix(self, R_t_X, R_t_E, dfm_variables):

        # Unpack needed variables
        pt_vals_X = dfm_variables["pt_vals_X"]
        pt_vals_E = dfm_variables["pt_vals_E"]
        pt_vals_at_Xt = dfm_variables["pt_vals_at_Xt"]
        pt_vals_at_Et = dfm_variables["pt_vals_at_Et"]

        # protect to avoid NaN and too large values
        R_t_X = torch.nan_to_num(R_t_X, nan=0.0, posinf=0.0, neginf=0.0)
        if R_t_E is not None:
            R_t_E = torch.nan_to_num(R_t_E, nan=0.0, posinf=0.0, neginf=0.0)
        

        R_t_X[R_t_X > 1e5] = 0.0
        if R_t_E is not None:
            R_t_E[R_t_E > 1e5] = 0.0

        # Set p(x_t | x_1) = 0 or p(j | x_1) = 0 cases to zero, which need to be applied to Rdb too
        dx = R_t_X.shape[-1]
        if R_t_E is not None:
            de = R_t_E.shape[-1]
        else:
            de = 1

        R_t_X[(pt_vals_at_Xt == 0.0)[ :, None].repeat(1, dx)] = 0.0
        if R_t_E is not None:
            R_t_E[(pt_vals_at_Et == 0.0)[ :, :, None].repeat(1,1, de)] = 0.0
        else:
            R_t_E = None

        # zero-out certain columns of R, which is implied in the computation of Rdb
        # if the probability of a place is 0, then we should not consider it in the R computation
        R_t_X[pt_vals_X == 0.0] = 0.0
        if R_t_E is not None:
            R_t_E[pt_vals_E == 0.0] = 0.0
        else:
            R_t_E = None

        return R_t_X, R_t_E


def p_xt_g_x1(X1, E1, t, limit_dist, batch_ids):
    """
    Linear interpolation p(xt|x1)
    Args:
      X1: [N] (label)
      E1: [N,N] labels or None
      t: [B], [B,1], or scalar
      limit_dist.X: [Sx]
      limit_dist.E: [Se]
      batch_ids: [N] Long
    Returns:
      prob_X_t:[N,Sx], prob_E_t:[N,N,Se]
    """
    device = X1.device
    limit_X = limit_dist.X.to(device)      # [Sx]
    limit_E = limit_dist.E.to(device)      # [Se]


    # per-node time
    t_node = t  # [N]

    # X
    onehot_X1 = F.one_hot(X1, num_classes=limit_X.numel()).float()   # [N,Sx]
    Xt = t_node[:, None] * onehot_X1 + (1 - t_node)[:, None] * limit_X[None, :]

    # E
    if E1 is None:
        E1_onehot = None
        Et = None
    else:
        E1_onehot = F.one_hot(E1, num_classes=limit_E.numel()).float()
        # interpolate edges per batch
        N = X1.size(0)
        Se = limit_E.numel()
        Et = torch.zeros(N, N, Se, device=device)
        B = int(batch_ids.max().item()) + 1
        for b in range(B):
            idx = (batch_ids == b).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            tb = t_b[b].clamp(0, 1)
            Et[idx[:, None], idx[None, :], :] = (
                tb * E1_onehot[idx[:, None], idx[None, :], :]
                + (1 - tb) * limit_E[None, None, :]
            )

    return Xt.clamp_(0, 1), Et.clamp_(0, 1) if Et is not None else None
    
def dt_p_xt_g_x1(X1, E1, limit_dist):
    device = X1.device
    limit_dist.X = limit_dist.X.to(device)
    limit_dist.E = limit_dist.E.to(device)

    X1_onehot = F.one_hot(X1, num_classes=len(limit_dist.X)).float()
    if E1 is None:
        dE = None
    else:
        E1_onehot = F.one_hot(E1, num_classes=len(limit_dist.E)).float()
        dE = E1_onehot - limit_dist.E[None, None, None, :]

    dX = X1_onehot - limit_dist.X[None, :]
    
    return dX, dE


def assert_correctly_masked(variable, node_mask):
    assert (
        variable * (1 - node_mask.long())
    ).abs().max().item() < 1e-4, "Variables not masked properly."


def sample_discrete_feature_noise(limit_dist, node_mask):
    """Sample from the limit distribution of the diffusion process"""
    bs, n_max = node_mask.shape
    x_limit = limit_dist.X[None, None, :].expand(bs, n_max, -1)
    e_limit = limit_dist.E[None, None, None, :].expand(bs, n_max, n_max, -1)
    y_limit = limit_dist.y[None, :].expand(bs, -1)
    U_X = (
        x_limit.flatten(end_dim=-2).multinomial(1, replacement=True).reshape(bs, n_max)
    )
    U_E = (
        e_limit.flatten(end_dim=-2)
        .multinomial(1, replacement=True)
        .reshape(bs, n_max, n_max)
    )
    U_y = torch.empty((bs, 0))

    long_mask = node_mask.long()
    U_X = U_X.type_as(long_mask)
    U_E = U_E.type_as(long_mask)
    U_y = U_y.type_as(long_mask)

    U_X = F.one_hot(U_X, num_classes=x_limit.shape[-1]).float()
    U_E = F.one_hot(U_E, num_classes=e_limit.shape[-1]).float()

    # Get upper triangular part of edge noise, without main diagonal
    upper_triangular_mask = torch.zeros_like(U_E)
    indices = torch.triu_indices(row=U_E.size(1), col=U_E.size(2), offset=1)
    upper_triangular_mask[:, indices[0], indices[1], :] = 1

    U_E = U_E * upper_triangular_mask
    U_E = U_E + torch.transpose(U_E, 1, 2)

    assert (U_E == torch.transpose(U_E, 1, 2)).all()

    return PlaceHolder(X=U_X, E=U_E, y=U_y).mask(node_mask)


# def sample_discrete_features(probX, probE, node_mask, mask=False):
#     """Sample features from multinomial distribution with given probabilities (probX, probE, proby)
#     :param probX: bs, n, dx_out        node features
#     :param probE: bs, n, n, de_out     edge features
#     :param proby: bs, dy_out           global features.
#     """
#     bs, n, _ = probX.shape
#     # Noise X
#     # The masked rows should define probability distributions as well
#     probX[~node_mask] = 1 / probX.shape[-1]

#     # Flatten the probability tensor to sample with multinomial
#     probX = probX.reshape(bs * n, -1)  # (bs * n, dx_out)

#     # Sample X
#     X_t = probX.multinomial(1, replacement=True)  # (bs * n, 1)
#     # X_t = Categorical(probs=probX).sample()  # (bs * n, 1)
#     X_t = X_t.reshape(bs, n)  # (bs, n)

#     # Noise E
#     # The masked rows should define probability distributions as well
#     inverse_edge_mask = ~(node_mask.unsqueeze(1) * node_mask.unsqueeze(2))
#     diag_mask = torch.eye(n).unsqueeze(0).expand(bs, -1, -1)

#     probE[inverse_edge_mask] = 1 / probE.shape[-1]
#     probE[diag_mask.bool()] = 1 / probE.shape[-1]

#     probE = probE.reshape(bs * n * n, -1)  # (bs * n * n, de_out)

#     # Sample E
#     E_t = probE.multinomial(1, replacement=True).reshape(bs, n, n)  # (bs, n, n)
#     # E_t = Categorical(probs=probE).sample().reshape(bs, n, n)  # (bs, n, n)
#     E_t = torch.triu(E_t, diagonal=1)
#     E_t = E_t + torch.transpose(E_t, 1, 2)

#     if mask:
#         X_t = X_t * node_mask
#         E_t = E_t * node_mask.unsqueeze(1) * node_mask.unsqueeze(2)

#     return PlaceHolder(X=X_t, E=E_t, y=torch.zeros(bs, 0).type_as(X_t))

def sample_discrete_features(probX, probE, node_mask, batch_ids=None, mask=False):
    """
    Flat-mode discrete sampling.
    Args:
        probX: [N, Sx] node class probabilities
        probE: [N, N, Se] or None, edge probs within batch
        node_mask: [N] bool
        batch_ids: [N] batch id per node
        mask: apply node_mask to output if True
    Returns:
        PlaceHolder:
          X: [N] long class labels
          E: [N, N] long labels or None
          y: placeholder zeros
    """
    N, Sx = probX.shape
    device = probX.device

    # nodes

    # probX[~node_mask] = 1.0 / Sx
    X_t = probX.multinomial(1, replacement=True).squeeze(-1)  # [N]

    # edges
    if probE is None:
        E_t = None
    else:
        _, _, Se = probE.shape
        probE = probE.clone()

        # process each batch separately
        E_t = torch.zeros(N, N, dtype=torch.long, device=device)
        B = int(batch_ids.max().item()) + 1
        for b in range(B):
            idx = (batch_ids == b).nonzero(as_tuple=True)[0]
            nb = idx.numel()
            if nb == 0:
                continue
            # sub-matrix for batch
            sub_probE = probE[idx[:, None], idx[None, :], :]  # [nb, nb, Se]
            # avoid self-loops on diagonal
            diag = torch.eye(nb, dtype=torch.bool, device=device)
            sub_probE[diag] = 1.0 / Se
            # flatten and sample
            sub_probE_flat = sub_probE.view(nb * nb, Se)
            sub_E = sub_probE_flat.multinomial(1, replacement=True).view(nb, nb)  # [nb,nb]
            # symmetrize
            sub_E = torch.triu(sub_E, diagonal=1)
            sub_E = sub_E + sub_E.t()
            E_t[idx[:, None], idx[None, :]] = sub_E

    # apply node mask
    if mask:
        X_t = X_t * node_mask.long()
        if E_t is not None:
            nm = node_mask.long()
            E_t = E_t * nm[:, None] * nm[None, :]

    return PlaceHolder(X=X_t, E=E_t, y=torch.zeros(N, 0, device=device, dtype=torch.long))
