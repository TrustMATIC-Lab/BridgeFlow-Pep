#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Velocity-Aware Hallucination Rejection (VAHR):
Training-free pre-decode trajectory diagnostics and cluster-stratified candidate screening.
"""
from .selector import (
    DEFAULT_ODE_SAMPLE_OPT,
    DEFAULT_SDE_SAMPLE_OPT,
    collate_latents_to_device,
    decode_selected_latents,
    sample_latent_pool,
    slice_single_latent,
    vahr_hybrid_select,
)
from .signals import compute_latent_signals_batch

__all__ = [
    "DEFAULT_ODE_SAMPLE_OPT",
    "DEFAULT_SDE_SAMPLE_OPT",
    "collate_latents_to_device",
    "compute_latent_signals_batch",
    "decode_selected_latents",
    "sample_latent_pool",
    "slice_single_latent",
    "vahr_hybrid_select",
]
