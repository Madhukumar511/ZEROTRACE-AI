"""
backend/services/model_loader.py

Purely local model loading — no network calls, no HuggingFace Hub.
Parameter counts are extracted from binary headers / tensor metadata.
Energy profiling always uses parameter-scaled math (profiler.py).

Supported formats
-----------------
  .gguf              GGUF  (llama.cpp / Ollama) — full metadata parser
  .safetensors       SafeTensors weight file
  .pt  / .pth        PyTorch checkpoint (state-dict or full nn.Module)
  .bin               PyTorch / GGML binary weights
  .onnx              ONNX graph
  .pkl / .pickle     Python pickle (PyTorch, sklearn, …)
  .keras / .h5       TensorFlow / Keras   (requires: pip install tensorflow)
  .tflite            TensorFlow Lite flat-buffer
  .zip               Archive containing any of the above formats
"""

from __future__ import annotations

import math
import os
import pickle
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Optional

import torch

from backend.state.global_state import model_state


# ─────────────────────────────────────────────────────────────────────────────
# GGUF  — full metadata parser
# ─────────────────────────────────────────────────────────────────────────────

# GGUF value-type → (fmt_string, byte_count)
_GGUF_SCALAR = {
    0:  ("<B", 1),   # UINT8
    1:  ("<b", 1),   # INT8
    2:  ("<H", 2),   # UINT16
    3:  ("<h", 2),   # INT16
    4:  ("<I", 4),   # UINT32
    5:  ("<i", 4),   # INT32
    6:  ("<f", 4),   # FLOAT32
    7:  ("<?", 1),   # BOOL
    10: ("<Q", 8),   # UINT64
    11: ("<q", 8),   # INT64
    12: ("<d", 8),   # FLOAT64
}


def _gguf_read_string(f) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8", errors="replace")


def _gguf_read_value(f, vtype: int):
    if vtype in _GGUF_SCALAR:
        fmt, size = _GGUF_SCALAR[vtype]
        return struct.unpack(fmt, f.read(size))[0]
    if vtype == 8:   # STRING
        return _gguf_read_string(f)
    if vtype == 9:   # ARRAY
        elem_type = struct.unpack("<I", f.read(4))[0]
        count     = struct.unpack("<Q", f.read(8))[0]
        return [_gguf_read_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type {vtype}")


def _gguf_skip_value(f, vtype: int) -> None:
    """Fast-skip a value without allocating large arrays."""
    if vtype in _GGUF_SCALAR:
        f.read(_GGUF_SCALAR[vtype][1])
    elif vtype == 8:
        _gguf_read_string(f)
    elif vtype == 9:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count     = struct.unpack("<Q", f.read(8))[0]
        for _ in range(count):
            _gguf_skip_value(f, elem_type)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def _parse_gguf(file_path: str) -> dict:
    """
    Parse GGUF binary header and KV metadata.
    Returns: { param_count, model_name, architecture, tensor_count }
    """
    _KEYS = {"general.parameter_count", "general.name", "general.architecture"}

    try:
        with open(file_path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("Not a GGUF file")

            _version     = struct.unpack("<I", f.read(4))[0]
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count     = struct.unpack("<Q", f.read(8))[0]

            result = {
                "tensor_count": tensor_count,
                "param_count":  0,
                "model_name":   "",
                "architecture": "gguf",
            }

            for _ in range(kv_count):
                key   = _gguf_read_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if key in _KEYS:
                    value = _gguf_read_value(f, vtype)
                    if key == "general.parameter_count":
                        result["param_count"] = int(value)
                    elif key == "general.name":
                        result["model_name"] = str(value)
                    elif key == "general.architecture":
                        result["architecture"] = str(value)
                else:
                    _gguf_skip_value(f, vtype)

        # Fallback: estimate from tensor count (avg LLM tensor ≈ 4 M params)
        if result["param_count"] == 0:
            result["param_count"] = tensor_count * 4_000_000

        return result

    except Exception:
        # Last resort: estimate from file size (Q4_K_M ≈ 0.5 bytes/param)
        size_bytes = os.path.getsize(file_path)
        return {
            "tensor_count": 0,
            "param_count":  size_bytes * 2,
            "model_name":   "",
            "architecture": "gguf",
        }


# ─────────────────────────────────────────────────────────────────────────────
# SafeTensors
# ─────────────────────────────────────────────────────────────────────────────

def _count_safetensors_params(file_path: str) -> int:
    try:
        from safetensors import safe_open  # type: ignore
        count = 0
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                count += f.get_tensor(key).numel()
        return count
    except ImportError:
        # safetensors not installed — estimate from file size (fp16 = 2 bytes/param)
        return os.path.getsize(file_path) // 2


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch  .pt / .pth / .bin
# ─────────────────────────────────────────────────────────────────────────────

def _load_torch_file(file_path: str):
    """
    Load a torch file.  Returns (param_count, model_or_None).
    model_or_None is a live nn.Module if the file holds a full model object.
    """
    # Try safe load first (state-dict tensors only)
    try:
        obj = torch.load(file_path, map_location="cpu", weights_only=True)
    except Exception:
        # weights_only not supported or file contains non-tensor objects
        obj = torch.load(file_path, map_location="cpu")  # nosec

    if isinstance(obj, dict):
        count = sum(v.numel() for v in obj.values() if isinstance(v, torch.Tensor))
        return count, None   # state-dict only

    if hasattr(obj, "parameters"):      # full nn.Module saved with torch.save(model, ...)
        count = sum(p.numel() for p in obj.parameters())
        return count, obj

    return 0, None


# ─────────────────────────────────────────────────────────────────────────────
# ONNX
# ─────────────────────────────────────────────────────────────────────────────

def _count_onnx_params(file_path: str) -> int:
    try:
        import onnx  # type: ignore
        m = onnx.load(file_path)
        count = 0
        for init in m.graph.initializer:
            n = 1
            for d in init.dims:
                n *= d
            count += n
        return count
    except ImportError:
        pass
    try:
        import onnxruntime as ort  # type: ignore
        ort.InferenceSession(file_path)
        # onnxruntime can't count params easily — fall through to size estimate
    except ImportError:
        pass
    # Fallback: fp32 = 4 bytes/param
    return os.path.getsize(file_path) // 4


# ─────────────────────────────────────────────────────────────────────────────
# Pickle  .pkl / .pickle
# ─────────────────────────────────────────────────────────────────────────────

def _count_pickle_params(file_path: str) -> int:
    try:
        with open(file_path, "rb") as fh:
            obj = pickle.load(fh)  # nosec

        if isinstance(obj, dict):
            return sum(v.numel() for v in obj.values() if hasattr(v, "numel"))

        if hasattr(obj, "parameters"):   # nn.Module
            return sum(p.numel() for p in obj.parameters())

        # sklearn / other: walk __dict__ for array-like attributes
        count = 0
        for v in getattr(obj, "__dict__", {}).values():
            if hasattr(v, "numel"):
                count += v.numel()
            elif hasattr(v, "shape"):
                count += math.prod(v.shape)
        return count
    except Exception:
        return os.path.getsize(file_path) // 4


# ─────────────────────────────────────────────────────────────────────────────
# TFLite  .tflite
# ─────────────────────────────────────────────────────────────────────────────

def _count_tflite_params(file_path: str) -> int:
    try:
        import tensorflow as tf  # type: ignore
        interp = tf.lite.Interpreter(model_path=file_path)
        interp.allocate_tensors()
        count = 0
        for detail in interp.get_tensor_details():
            n = 1
            for d in detail["shape"]:
                n *= max(d, 1)
            count += n
        return count
    except Exception:
        # TFLite typically int8 → 1 byte/param
        return os.path.getsize(file_path)


# ─────────────────────────────────────────────────────────────────────────────
# ZIP  — recursive param counting from contained model files
# ─────────────────────────────────────────────────────────────────────────────

_ZIP_HANDLERS = {
    ".safetensors": _count_safetensors_params,
    ".gguf":        lambda p: _parse_gguf(p)["param_count"],
    ".onnx":        _count_onnx_params,
    ".pkl":         _count_pickle_params,
    ".pickle":      _count_pickle_params,
    ".tflite":      _count_tflite_params,
}


def _load_zip(file_path: str, filename: str) -> dict:
    tmp = tempfile.mkdtemp()
    try:
        extract_dir = os.path.join(tmp, "model")
        os.makedirs(extract_dir)
        with zipfile.ZipFile(file_path, "r") as z:
            z.extractall(extract_dir)

        total_params = 0
        model_name   = Path(filename).stem
        found: list[str] = []

        for root, _, files in os.walk(extract_dir):
            for fname in files:
                fp  = os.path.join(root, fname)
                ext = Path(fname).suffix.lower()

                if ext in (".pt", ".pth", ".bin"):
                    try:
                        count, _ = _load_torch_file(fp)
                        total_params += count
                        found.append(fname)
                    except Exception:
                        pass
                elif ext in _ZIP_HANDLERS:
                    try:
                        total_params += _ZIP_HANDLERS[ext](fp)
                        found.append(fname)
                    except Exception:
                        pass

        if total_params == 0:
            return {
                "success": False,
                "error":   "No recognisable model files found inside the zip.",
            }

        params_b = round(total_params / 1e9, 4)
        model_state.update(None, None, model_name, params_b or 7.0, "weights_only")
        return {
            "success":    True,
            "model_name": model_name,
            "params_b":   model_state.params_b,
            "warning":    (
                f"Zip extracted — found {len(found)} model file(s). "
                "Parameter-scaled energy estimation is used."
            ),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
# Keras / H5  (optional dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _load_keras(file_path: str, filename: str) -> dict:
    try:
        import tensorflow as tf  # type: ignore
    except ImportError:
        return {
            "success": False,
            "error":   "TensorFlow is not installed. Run: pip install tensorflow",
        }
    try:
        km       = tf.keras.models.load_model(file_path)
        params_b = round(km.count_params() / 1e9, 4)
        model_state.update(km, None, filename, params_b, "keras")
        return {"success": True, "model_name": filename, "params_b": params_b}
    except Exception as exc:
        return {"success": False, "error": f"Keras load error: {exc}"}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

_WEIGHTS_ONLY_WARNING = (
    "Weights-only file: inference profiling is disabled. "
    "Energy estimates use parameter-scaled math."
)


def load_local_model_file(file_path: str, filename: str) -> dict:
    """
    Detect format, extract parameter count, update global model_state.
    Returns { success, model_name, params_b, warning?, error? }
    """
    ext       = Path(filename).suffix.lower()
    file_path = str(file_path)

    try:
        # ── GGUF ────────────────────────────────────────────────────────────
        if ext == ".gguf":
            info     = _parse_gguf(file_path)
            params_b = round(info["param_count"] / 1e9, 4)
            name     = info["model_name"] or filename
            model_state.update(None, None, name, params_b or 7.0, "weights_only")
            arch_str = f" [{info['architecture']}]" if info["architecture"] not in ("gguf", "") else ""
            return {
                "success":    True,
                "model_name": name,
                "params_b":   model_state.params_b,
                "warning":    (
                    f"GGUF{arch_str} — {info['tensor_count']} tensors, "
                    f"~{model_state.params_b}B params. "
                    "Parameter-scaled energy estimation is used."
                ),
            }

        # ── SafeTensors ──────────────────────────────────────────────────────
        elif ext == ".safetensors":
            count    = _count_safetensors_params(file_path)
            params_b = round(count / 1e9, 4)
            model_state.update(None, None, filename, params_b or 7.0, "weights_only")
            return {
                "success":    True,
                "model_name": filename,
                "params_b":   model_state.params_b,
                "warning":    _WEIGHTS_ONLY_WARNING,
            }

        # ── PyTorch checkpoint ───────────────────────────────────────────────
        elif ext in (".pt", ".pth", ".bin"):
            count, full_model = _load_torch_file(file_path)
            params_b          = round(count / 1e9, 4)

            if full_model is not None:
                # Rare: user saved the entire nn.Module — runnable!
                model_state.update(full_model, None, filename, params_b or 7.0, "pytorch")
                return {
                    "success":    True,
                    "model_name": filename,
                    "params_b":   model_state.params_b,
                    "warning":    (
                        "Full nn.Module loaded. No tokenizer attached — "
                        "energy estimates may use math fallback."
                    ),
                }
            else:
                model_state.update(None, None, filename, params_b or 7.0, "weights_only")
                return {
                    "success":    True,
                    "model_name": filename,
                    "params_b":   model_state.params_b,
                    "warning":    _WEIGHTS_ONLY_WARNING,
                }

        # ── ONNX ─────────────────────────────────────────────────────────────
        elif ext == ".onnx":
            count    = _count_onnx_params(file_path)
            params_b = round(count / 1e9, 4)
            model_state.update(None, None, filename, params_b or 7.0, "weights_only")
            return {
                "success":    True,
                "model_name": filename,
                "params_b":   model_state.params_b,
                "warning":    _WEIGHTS_ONLY_WARNING,
            }

        # ── Pickle ───────────────────────────────────────────────────────────
        elif ext in (".pkl", ".pickle"):
            count    = _count_pickle_params(file_path)
            params_b = round(count / 1e9, 4)
            model_state.update(None, None, filename, params_b or 7.0, "weights_only")
            return {
                "success":    True,
                "model_name": filename,
                "params_b":   model_state.params_b,
                "warning":    _WEIGHTS_ONLY_WARNING,
            }

        # ── TFLite ───────────────────────────────────────────────────────────
        elif ext == ".tflite":
            count    = _count_tflite_params(file_path)
            params_b = round(count / 1e9, 4)
            model_state.update(None, None, filename, params_b or 7.0, "weights_only")
            return {
                "success":    True,
                "model_name": filename,
                "params_b":   model_state.params_b,
                "warning":    _WEIGHTS_ONLY_WARNING,
            }

        # ── Keras / H5 ───────────────────────────────────────────────────────
        elif ext in (".keras", ".h5"):
            return _load_keras(file_path, filename)

        # ── ZIP archive ──────────────────────────────────────────────────────
        elif ext == ".zip":
            return _load_zip(file_path, filename)

        else:
            supported = ".gguf  .safetensors  .pt  .pth  .bin  .onnx  .pkl  .pickle  .tflite  .keras  .h5  .zip"
            return {
                "success": False,
                "error":   f"Unsupported format: '{ext}'. Supported: {supported}",
            }

    except MemoryError:
        return {
            "success": False,
            "error":   "Out of memory while reading the file. Try a smaller model.",
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}
