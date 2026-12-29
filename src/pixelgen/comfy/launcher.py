"""Automatic ComfyUI lifecycle manager (starts local server on demand if not already running)."""

from __future__ import annotations

from contextlib import contextmanager
import subprocess
import time
from typing import Iterator
from urllib.parse import urlparse

from pixelgen.comfy.client import ComfyClient
from pixelgen.config import PipelineConfig, resolve_comfy_paths


@contextmanager
def ensure_comfy_running(
    config: PipelineConfig,
    auto_start: bool = True,
    keep_alive: bool = True,
    startup_timeout: float = 60.0,
) -> Iterator[ComfyClient]:
    """Yield a ready ComfyClient, automatically launching local ComfyUI if unreachable."""
    client = ComfyClient(config.comfy_url)
    proc: subprocess.Popen | None = None
    log_file = None

    def _start_if_needed() -> None:
        nonlocal proc, log_file
        if client.health_check():
            return
        if not auto_start:
            raise ConnectionError(
                f"ComfyUI is not reachable at {config.comfy_url} and auto_start is disabled."
            )

        python_exe, main_py, effective_dir = resolve_comfy_paths(config.comfy_dir)
        if python_exe is None or main_py is None:
            raise FileNotFoundError(
                f"Cannot auto-start ComfyUI from {config.comfy_dir}: could not locate main.py and Python "
                "(.venv/Scripts/python.exe or python_embeded/python.exe). "
                "Open 'Setup' in PixelGen Forge or set PIXELGEN_COMFY_DIR to your ComfyUI folder."
            )

        parsed = urlparse(config.comfy_url)
        host = parsed.hostname or "127.0.0.1"
        port = str(parsed.port or 8188)

        config.output_dir.mkdir(parents=True, exist_ok=True)
        log_path = config.output_dir / "_comfyui.log"
        if log_file is None:
            log_file = log_path.open("a", encoding="utf-8")

        print(f"ComfyUI not running — auto-starting from {effective_dir} on {host}:{port}...")
        proc = subprocess.Popen(
            [
                str(python_exe),
                str(main_py),
                "--listen",
                host,
                "--port",
                port,
                "--disable-dynamic-vram",
            ],
            cwd=str(effective_dir),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        deadline = time.monotonic() + startup_timeout
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"ComfyUI exited unexpectedly (code={proc.returncode}). Check {log_path}"
                )
            if client.health_check():
                ready = True
                break
            time.sleep(1.0)

        if not ready:
            proc.terminate()
            raise TimeoutError(
                f"ComfyUI did not become ready within {startup_timeout:.0f}s. Check {log_path}"
            )
        print(f"ComfyUI ready at {config.comfy_url} (log: {log_path})")

    client.on_disconnect = _start_if_needed

    try:
        _start_if_needed()
        yield client
    finally:
        client.close()
        if proc is not None and not keep_alive:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_file is not None:
            log_file.close()
