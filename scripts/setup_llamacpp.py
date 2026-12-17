"""Download and verify native Windows CUDA llama-server.exe and pinned GGUF models."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402

RELEASES_API_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"


def _find_latest_cuda12_assets() -> tuple[str, str, str]:
    """Locate the latest ggml-org/llama.cpp Windows CUDA 12.4 x64 zip + cudart zip."""
    resp = requests.get(
        RELEASES_API_URL,
        headers={"User-Agent": "zerotrace-setup"},
        timeout=30,
    )
    resp.raise_for_status()
    releases = resp.json()

    for rel in releases:
        assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
        llama_zip = next(
            (name for name in assets if "bin-win-cuda-12.4-x64.zip" in name.lower() and name.lower().startswith("llama-")),
            None,
        )
        cudart_zip = next(
            (name for name in assets if "cudart-llama-bin-win-cuda-12.4-x64.zip" in name.lower()),
            None,
        )
        if llama_zip and cudart_zip:
            return str(rel["tag_name"]), assets[llama_zip], assets[cudart_zip]

    raise RuntimeError(
        "Could not find Windows CUDA 12.4 x64 release assets in recent ggml-org/llama.cpp releases."
    )


def _download_and_extract_zip(url: str, target_dir: Path, label: str) -> None:
    print(f"Downloading {label}: {url}", flush=True)
    resp = requests.get(url, headers={"User-Agent": "zerotrace-setup"}, timeout=180, stream=True)
    resp.raise_for_status()
    buf = io.BytesIO()
    for chunk in resp.iter_content(chunk_size=1024 * 256):
        if chunk:
            buf.write(chunk)
    buf.seek(0)

    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(buf) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel_name = Path(member.filename)
            # Flatten nested directory if archives pack files under a single subfolder
            dest = target_dir / rel_name.name
            with zf.open(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)


def ensure_llama_server(force_download: bool = False) -> Path:
    """Ensure `bin/llama_cpp/llama-server.exe` (or PATH binary) exists and passes --version."""
    if not force_download and config.LLAMA_SERVER_EXE.exists():
        exe = config.LLAMA_SERVER_EXE
    elif not force_download and shutil.which("llama-server"):
        exe = Path(str(shutil.which("llama-server")))
    else:
        tag, llama_url, cudart_url = _find_latest_cuda12_assets()
        print(f"Installing llama.cpp release {tag} into {config.LLAMA_CPP_DIR} ...", flush=True)
        _download_and_extract_zip(llama_url, config.LLAMA_CPP_DIR, f"llama.cpp {tag} CUDA 12.4")
        _download_and_extract_zip(cudart_url, config.LLAMA_CPP_DIR, f"cudart {tag} CUDA 12.4")
        exe = config.LLAMA_SERVER_EXE

    if not exe.exists():
        raise FileNotFoundError(f"llama-server.exe not found after extraction at {exe}")

    ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=15)
    if ver.returncode != 0:
        raise RuntimeError(f"llama-server.exe --version failed (rc={ver.returncode}): {ver.stderr}")
    print(f"llama-server verified: {(ver.stdout or ver.stderr).strip()}", flush=True)

    devs = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, timeout=15)
    dev_out = (devs.stdout or "") + ("\n" + devs.stderr if devs.stderr else "")
    print(f"llama-server devices:\n{dev_out.strip()}", flush=True)
    if "cuda" not in dev_out.lower() and "rtx" not in dev_out.lower():
        raise RuntimeError(
            "llama-server.exe --list-devices did not report a CUDA GPU! Check CUDA DLLs in bin/llama_cpp/."
        )
    return exe


def download_pinned_ggufs() -> dict[str, str]:
    """Pre-download all GGUF checkpoints defined in CONFIG_REGISTRY."""
    paths: dict[str, str] = {}
    for cfg_name, cfg in config.CONFIG_REGISTRY.items():
        if cfg.get("backend") != "llama_cpp_server":
            continue
        repo_id = str(cfg["model_id"])
        filename = str(cfg["gguf_filename"])
        revision = str(cfg["revision"])
        print(f"Downloading GGUF for {cfg_name}: {repo_id}/{filename}@{revision[:8]} ...", flush=True)
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
        paths[cfg_name] = local_path
        print(f"  Cached at: {local_path}", flush=True)
    return paths


def main() -> int:
    exe = ensure_llama_server()
    ggufs = download_pinned_ggufs()
    print(json.dumps({"llama_server": str(exe), "ggufs": ggufs}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
