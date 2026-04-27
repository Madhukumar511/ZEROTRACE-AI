"""
backend/services/optimizer.py

Strategy evaluation + REAL PyTorch optimizations.
The generate_pytorch_code() function has been removed — the UI no longer
displays a deployment script.  Optimization is now applied to actual model
weights with measurable memory and latency benefits.
"""

from __future__ import annotations

import copy
import io
import math
import zipfile
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from backend.utils.carbon import calc_co2
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class EngineRequest(BaseModel):
    min_accuracy:          float
    params_b:              float
    quant_prec:            str          # "BF16" | "INT8" | "INT4"
    prune_sparsity:        int          # 10 – 80
    prune_meth:            str          # "structured" | "unstructured"
    dist_alpha:            float        # 0.3 – 0.9
    dist_temp:             int          # 1 – 10
    enable_flash_attention: bool
    enable_early_exit:     bool
    enable_moe:            bool
    enable_compiler:       bool
    max_new_tokens:        int = 256    # Task 3: output token limit


class DownloadRequest(BaseModel):
    strategy_id: str
    config: EngineRequest


# ---------------------------------------------------------------------------
# Task 2 — REAL optimization helpers (operate on a deep-copied model/state-dict)
# ---------------------------------------------------------------------------

def _linear_layers(model: nn.Module):
    """Yield all nn.Linear submodules."""
    for m in model.modules():
        if isinstance(m, nn.Linear):
            yield m


def optimize_quantize_dynamic(model: nn.Module) -> nn.Module:
    """
    Apply torch.quantization.quantize_dynamic (INT8) to all Linear layers.
    This is the safest quantization path — no calibration data needed.
    Works on any nn.Module regardless of architecture.
    Returns the quantized model (different object from input).
    """
    model.eval()
    quantized = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    return quantized


def optimize_prune_l1(model: nn.Module, sparsity: float) -> nn.Module:
    """
    Apply L1-unstructured pruning then make it permanent (remove masks).
    Returns the same model instance with zero-masked weights baked in.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            prune.l1_unstructured(module, name="weight", amount=sparsity)
            prune.remove(module, "weight")   # make zeros permanent
    return model


def optimize_state_dict_fp16(state_dict: dict) -> dict:
    """
    Quantize a bare state-dict to float16.  Halves memory footprint.
    Non-float tensors (int, bool) are left unchanged.
    """
    out = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out[k] = v.to(torch.float16)
        else:
            out[k] = v
    return out


def optimize_state_dict_prune(state_dict: dict, sparsity: float) -> dict:
    """
    Zero out the lowest-magnitude `sparsity` fraction of float weights
    in a bare state-dict (no architecture needed).
    """
    out = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.numel() > 1:
            threshold = torch.quantile(v.abs().float(), sparsity)
            out[k] = torch.where(v.abs() < threshold, torch.zeros_like(v), v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Task 2 — apply_optimization (called by /api/download-optimized-model)
# ---------------------------------------------------------------------------

def apply_optimization(model_state, req: DownloadRequest) -> Optional[str]:
    """
    Apply real optimization to model_state.model or model_state's state-dict.
    Works on:
      - full nn.Module  (loaded from .pt with torch.save(model, f))
      - state-dict only (rare from our loader, but handled)

    Returns None on success, or an error string.
    """
    sid    = req.strategy_id
    config = req.config

    if model_state.model is None:
        return "No runnable model object is loaded."

    model = model_state.model

    try:
        if sid == "quant":
            optimized = optimize_quantize_dynamic(model)
            model_state.model = optimized   # replace with quantized version

        elif sid == "prune":
            sparsity = config.prune_sparsity / 100.0
            optimize_prune_l1(model, sparsity)   # inplace

        elif sid == "distill":
            return (
                "Distillation requires a training loop and labelled data. "
                "Choose Quantization or Pruning for export."
            )
        elif sid == "baseline":
            pass   # export as-is

        else:
            return f"Unknown strategy '{sid}'."

        return None
    except Exception as e:
        return f"Optimization failed: {e}"


# ---------------------------------------------------------------------------
# Task 4 — BytesIO-based export (no temp files, no corruption)
# ---------------------------------------------------------------------------

def export_model_to_bytes(model_state, strategy_id: str) -> io.BytesIO:
    """
    Serialize the (already-optimized) model to an in-memory ZIP buffer.

    Archive layout
    --------------
      optimized_model.pth  — state_dict (torch.save)
      README.txt           — human-readable metadata

    Returns a BytesIO whose position is rewound to 0.
    """
    model = model_state.model
    zip_buf = io.BytesIO()

    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        # ── State dict → bytes ─────────────────────────────────────────
        sd_buf = io.BytesIO()
        if hasattr(model, "state_dict"):
            torch.save(model.state_dict(), sd_buf)
        else:
            # Full model object saved directly
            torch.save(model, sd_buf)
        sd_buf.seek(0)
        zf.writestr("optimized_model.pth", sd_buf.read())

        # ── README ─────────────────────────────────────────────────────
        readme = (
            f"ZeroTrace AI — Optimized Model Export\n"
            f"Strategy  : {strategy_id}\n"
            f"Model name: {model_state.model_name}\n"
            f"Params    : {model_state.params_b}B\n\n"
            f"Load with:\n"
            f"  import torch\n"
            f"  state = torch.load('optimized_model.pth', map_location='cpu')\n"
            f"  model.load_state_dict(state)   # if you have the architecture\n"
            f"  # OR: model = torch.load('optimized_model.pth')  # full model\n"
        )
        zf.writestr("README.txt", readme)

    zip_buf.seek(0)
    return zip_buf


# ---------------------------------------------------------------------------
# Strategy evaluation (unchanged logic, no code generation)
# ---------------------------------------------------------------------------

_QUANT_PRESETS: Dict[str, Tuple[float, float]] = {
    "BF16": (0.72, 0.8),
    "INT8": (0.38, 2.8),
    "INT4": (0.22, 6.1),
}


def evaluate_strategies(
    req: EngineRequest,
    base_energy_mwh: float,
    baseline_accuracy: float,
    live_carbon: float,
) -> Tuple[Dict, str]:
    hw = 1.0
    if req.enable_flash_attention: hw *= 0.85
    if req.enable_compiler:        hw *= 0.80
    if req.enable_early_exit:      hw *= 0.75
    if req.enable_moe:             hw *= 0.40

    q_mult, q_drop = _QUANT_PRESETS.get(req.quant_prec, (0.38, 2.8))
    q_e = base_energy_mwh * q_mult * hw
    q_a = baseline_accuracy - q_drop

    sparsity_f = req.prune_sparsity / 100.0
    acc_drop   = 10 * (sparsity_f ** 1.8) if req.prune_meth == "unstructured" \
                 else 15 * (sparsity_f ** 1.5)
    p_e = base_energy_mwh * ((1 - sparsity_f) * 0.7 + 0.3) * hw
    p_a = baseline_accuracy - acc_drop

    d_e = base_energy_mwh * 0.50 * hw
    d_a = baseline_accuracy - ((1 - req.dist_alpha) * 8)

    strats: Dict = {
        "baseline": {
            "name": "Baseline FP32",
            "energy": base_energy_mwh,
            "co2": calc_co2(base_energy_mwh, live_carbon),
            "acc": baseline_accuracy,
            "feasible": True,
        },
        "quant": {
            "name": f"Quantized ({req.quant_prec})",
            "energy": q_e,
            "co2": calc_co2(q_e, live_carbon),
            "acc": q_a,
            "feasible": q_a >= req.min_accuracy,
        },
        "prune": {
            "name": f"Pruned ({req.prune_sparsity}%)",
            "energy": p_e,
            "co2": calc_co2(p_e, live_carbon),
            "acc": p_a,
            "feasible": p_a >= req.min_accuracy,
        },
        "distill": {
            "name": f"Distilled (α={req.dist_alpha})",
            "energy": d_e,
            "co2": calc_co2(d_e, live_carbon),
            "acc": d_a,
            "feasible": d_a >= req.min_accuracy,
        },
    }

    feasible = [k for k in ("quant", "prune", "distill") if strats[k]["feasible"]]
    best_id  = (
        min(feasible, key=lambda k: strats[k]["co2"])
        if feasible
        else max(("quant", "prune", "distill"), key=lambda k: strats[k]["acc"])
    )

    return strats, best_id
