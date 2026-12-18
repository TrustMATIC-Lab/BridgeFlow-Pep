#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean, pickle-free checkpoint serialization and loading utilities for BridgeFlow-Pep
and CondIterAutoEncoder (with transparent fallback for legacy nn.Module checkpoints).
"""
import inspect
from typing import Any, Dict, Optional
import torch
import torch.nn as nn

BRIDGEFLOW_CKPT_FORMAT = "bridgeflow_clean_checkpoint_v1"

DEFAULT_ITERVAE_CONFIG: Dict[str, Any] = {
    "encoder_type": "EPT",
    "decoder_type": "EPT",
    "embed_size": 512,
    "hidden_size": 512,
    "latent_size": 8,
    "edge_size": 64,
    "k_neighbors": 9,
    "encoder_opt": {
        "n_rbf": 64,
        "cutoff": 10.0,
        "n_layers": 6,
        "n_head": 8,
        "use_edge_feat": True,
        "pre_norm": True,
        "efficient": False,
        "vector_act": "layernorm",
    },
    "decoder_opt": {
        "n_rbf": 64,
        "cutoff": 10.0,
        "n_layers": 6,
        "n_head": 8,
        "use_edge_feat": True,
        "pre_norm": True,
        "efficient": False,
        "vector_act": "layernorm",
    },
    "loss_weights": {
        "Zh_kl_loss": 0.6,
        "Zx_kl_loss": 0.8,
        "atom_coord_loss": 1.0,
        "block_type_loss": 1.0,
        "contrastive_loss": 0.0,
        "local_distance_loss": 0.5,
        "bond_loss": 0.5,
        "bond_length_loss": 0.0,
    },
    "prior_coord_std": 1.0,
    "coord_noise_scale": 1.0,
    "pocket_mask_ratio": 0.05,
    "decode_mask_ratio": 0.0,
    "kl_on_pocket": False,
    "discrete_timestep": False,
    "default_num_steps": 10,
}


def _safe_torch_load(ckpt_path: str, map_location="cpu"):
    has_weights_only = "weights_only" in inspect.signature(torch.load).parameters
    if has_weights_only:
        try:
            return torch.load(ckpt_path, map_location=map_location, weights_only=True)
        except Exception:
            return torch.load(ckpt_path, map_location=map_location, weights_only=False)
    return torch.load(ckpt_path, map_location=map_location)


def _canonicalize_ept_state_dict(state_dict: dict) -> dict:
    """Normalize legacy pre-Dropout EPT Sequential indices (.2. -> .3.) if present."""
    remapped = {}
    for k, v in state_dict.items():
        nk = k
        for mlp_tag in (".edge_mlp.2.", ".node_mlp.2.", ".ffn_mlp.2."):
            if mlp_tag in nk and nk.replace(".2.", ".3.") not in state_dict:
                nk = nk.replace(mlp_tag, mlp_tag.replace(".2.", ".3."))
                break
        remapped[nk] = v
    return remapped


def load_autoencoder(ckpt_path: str, map_location="cpu") -> nn.Module:
    from models.IterVAE.model import CondIterAutoEncoder

    payload = _safe_torch_load(ckpt_path, map_location=map_location)
    if isinstance(payload, dict) and "state_dict" in payload:
        cfg = dict(payload.get("model_config") or DEFAULT_ITERVAE_CONFIG)
        ae = CondIterAutoEncoder(**cfg)
        ae.load_state_dict(_canonicalize_ept_state_dict(payload["state_dict"]), strict=True)
    elif isinstance(payload, nn.Module):
        ae = payload
    else:
        raise ValueError(f"Unsupported autoencoder checkpoint format in {ckpt_path}")

    for p in ae.parameters():
        p.requires_grad = False
    ae.eval()
    return ae


def load_bridgeflow_model(
    ckpt_path: str,
    map_location="cpu",
    device: Optional[torch.device] = None,
) -> nn.Module:
    import models  # noqa: F401 - ensures model registry is populated
    from models.GenModel.bridgeflow import BridgeFlowMolDesign

    payload = _safe_torch_load(ckpt_path, map_location=map_location)
    if isinstance(payload, dict) and "state_dict" in payload:
        cfg = dict(payload["model_config"])
        # Construct in-memory without requiring an external autoencoder file on disk
        cfg["autoencoder_ckpt"] = None
        cfg.setdefault("autoencoder_config", dict(DEFAULT_ITERVAE_CONFIG))
        model = BridgeFlowMolDesign(**cfg)
        model.load_state_dict(_canonicalize_ept_state_dict(payload["state_dict"]), strict=True)
    elif isinstance(payload, nn.Module):
        model = payload
    else:
        raise ValueError(f"Unsupported BridgeFlow checkpoint format in {ckpt_path}")

    for p in model.autoencoder.parameters():
        p.requires_grad = False
    model.autoencoder.eval()
    model.eval()
    if device is not None:
        model = model.to(device)
    return model


def save_clean_bridgeflow_checkpoint(
    model: nn.Module,
    save_path: str,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    if hasattr(model, "get_export_config"):
        model_cfg = model.get_export_config()
    else:
        raise TypeError(f"Model {type(model)} does not implement get_export_config()")

    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: Dict[str, Any] = {
        "format": BRIDGEFLOW_CKPT_FORMAT,
        "model_type": "BridgeFlowMolDesign",
        "model_config": model_cfg,
        "state_dict": cpu_state,
    }
    if extra_meta:
        payload["metadata"] = dict(extra_meta)
    torch.save(payload, save_path)
