"""HTTP client for headless ComfyUI execution."""

from __future__ import annotations

import io
import time
import uuid
from pathlib import Path
from typing import Callable, TypeVar
import httpx
from PIL import Image

_T = TypeVar("_T")
_TRANSIENT_ERRORS = (
    httpx.ReadError,
    httpx.WriteError,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
)


class ComfyClient:
    """Minimal, reliable HTTP client for ComfyUI (/upload/image, /prompt, /history, /view, /free)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        timeout: float = 30.0,
        max_retries: int = 2,
        retry_delay: float = 2.0,
        on_disconnect: Callable[[], None] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.client_id = str(uuid.uuid4())
        self._timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self.on_disconnect = on_disconnect
        self._http = httpx.Client(base_url=self.base_url, timeout=self._timeout)

    def close(self) -> None:
        self._http.close()

    def _reset_http(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass
        self._http = httpx.Client(base_url=self.base_url, timeout=self._timeout)

    def _recover_connection(self) -> None:
        self._reset_http()
        if self.on_disconnect is not None:
            self.on_disconnect()

    def _with_retry(self, op: Callable[[], _T], op_name: str) -> _T:
        attempts = self.max_retries + 1
        last_err: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return op()
            except _TRANSIENT_ERRORS as exc:
                last_err = exc
                if attempt >= attempts:
                    break
                print(
                    f"[ComfyClient] Transient error during {op_name} ({type(exc).__name__}: {exc}). "
                    f"Reconnecting (attempt {attempt}/{self.max_retries})..."
                )
                if self.retry_delay > 0:
                    time.sleep(self.retry_delay)
                self._recover_connection()
        assert last_err is not None
        raise last_err

    def __enter__(self) -> ComfyClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def health_check(self) -> bool:
        try:
            resp = self._http.get("/system_stats", timeout=3.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def free_vram(self, unload_models: bool = False) -> bool:
        """Ask ComfyUI to flush CUDA cache (and optionally unload models) on 8 GB VRAM GPUs."""
        try:
            resp = self._http.post(
                "/free",
                json={"unload_models": bool(unload_models), "free_memory": True},
                timeout=10.0,
            )
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def upload_image(self, image_path: Path, overwrite: bool = True) -> str:
        """Upload a local image to ComfyUI's input folder and return its server filename."""
        def _do() -> str:
            with image_path.open("rb") as f:
                files = {"image": (image_path.name, f, "image/png")}
                data = {"overwrite": "true" if overwrite else "false", "type": "input"}
                resp = self._http.post("/upload/image", files=files, data=data)
                resp.raise_for_status()
                payload = resp.json()
                return str(payload["name"])

        return self._with_retry(_do, op_name=f"upload_image({image_path.name})")

    def queue_prompt(self, workflow: dict) -> str:
        def _do() -> str:
            resp = self._http.post(
                "/prompt",
                json={"prompt": workflow, "client_id": self.client_id},
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"ComfyUI rejected workflow (HTTP {resp.status_code}): {resp.text}"
                )
            return str(resp.json()["prompt_id"])

        return self._with_retry(_do, op_name="queue_prompt")

    def _queue_status_label(self, prompt_id: str) -> str:
        """Best-effort check of ComfyUI /queue to distinguish waiting vs running."""
        try:
            resp = self._http.get("/queue", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("queue_pending", []):
                    if isinstance(item, list) and len(item) >= 2 and str(item[1]) == prompt_id:
                        return "waiting in queue"
        except Exception:
            pass
        return "running on GPU"

    def wait_for_images(
        self, prompt_id: str, poll_interval: float = 1.0, max_wait_sec: float = 300.0
    ) -> list[Image.Image]:
        """Poll /history/{prompt_id} until completed and download all output images."""
        started = time.monotonic()
        last_heartbeat = started
        deadline = started + max_wait_sec
        poll_errors = 0
        print(f"[STAGE:GPU] Queued ComfyUI workflow (prompt_id={prompt_id})")
        while time.monotonic() < deadline:
            try:
                resp = self._http.get(f"/history/{prompt_id}")
                resp.raise_for_status()
                poll_errors = 0
            except _TRANSIENT_ERRORS:
                poll_errors += 1
                self._reset_http()
                if poll_errors > 2 or not self.health_check():
                    raise
                time.sleep(poll_interval)
                continue

            history = resp.json()
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {status}")

                outputs = entry.get("outputs", {})
                img_metas = [
                    img_meta
                    for node_out in outputs.values()
                    for img_meta in node_out.get("images", [])
                ]
                if img_metas:
                    elapsed = time.monotonic() - started
                    print(f"[STAGE:SANITIZE] ComfyUI finished in {elapsed:.1f}s — downloading & sanitizing...")
                    images: list[Image.Image] = []
                    for img_meta in img_metas:
                        img_resp = self._http.get(
                            "/view",
                            params={
                                "filename": img_meta["filename"],
                                "subfolder": img_meta.get("subfolder", ""),
                                "type": img_meta.get("type", "output"),
                            },
                        )
                        img_resp.raise_for_status()
                        images.append(Image.open(io.BytesIO(img_resp.content)).convert("RGBA"))
                    return images
                if status.get("completed"):
                    raise RuntimeError(f"ComfyUI prompt {prompt_id} completed with no output images")

            now = time.monotonic()
            if now - last_heartbeat >= 4.0:
                elapsed = now - started
                q_state = self._queue_status_label(prompt_id)
                if q_state == "waiting in queue":
                    print(f"[STAGE:GPU] Waiting in ComfyUI queue... (elapsed {elapsed:.0f}s)")
                else:
                    print(f"[STAGE:GPU] Generating on GPU... (elapsed {elapsed:.0f}s)")
                last_heartbeat = now
            time.sleep(poll_interval)

        raise TimeoutError(f"ComfyUI prompt {prompt_id} did not finish within {max_wait_sec}s")

    def run_workflow(
        self, workflow: dict, poll_interval: float = 1.0, max_wait_sec: float = 300.0
    ) -> list[Image.Image]:
        def _do() -> list[Image.Image]:
            prompt_id = self.queue_prompt(workflow)
            return self.wait_for_images(
                prompt_id, poll_interval=poll_interval, max_wait_sec=max_wait_sec
            )

        return self._with_retry(_do, op_name="run_workflow")

    def run_workflow_for_file(
        self,
        workflow: dict,
        save_path: Path,
        poll_interval: float = 1.0,
        max_wait_sec: float = 300.0,
    ) -> Path:
        """Execute a workflow that outputs a binary file (e.g. SaveGLB 3D mesh) and download it."""
        def _do() -> Path:
            prompt_id = self.queue_prompt(workflow)
            started = time.monotonic()
            last_heartbeat = started
            deadline = started + max_wait_sec
            poll_errors = 0
            print(f"[STAGE:GPU] Queued ComfyUI workflow (prompt_id={prompt_id})")
            while time.monotonic() < deadline:
                try:
                    resp = self._http.get(f"/history/{prompt_id}")
                    resp.raise_for_status()
                    poll_errors = 0
                except _TRANSIENT_ERRORS:
                    poll_errors += 1
                    self._reset_http()
                    if poll_errors > 2 or not self.health_check():
                        raise
                    time.sleep(poll_interval)
                    continue

                history = resp.json()
                if prompt_id in history:
                    entry = history[prompt_id]
                    status = entry.get("status", {})
                    if status.get("status_str") == "error":
                        raise RuntimeError(f"ComfyUI execution error: {status}")

                    outputs = entry.get("outputs", {})
                    for node_out in outputs.values():
                        for key in ("3d", "meshes", "files", "images", "result"):
                            items = node_out.get(key)
                            if isinstance(items, list) and items:
                                meta = items[0]
                                if isinstance(meta, dict) and "filename" in meta:
                                    elapsed = time.monotonic() - started
                                    print(
                                        f"[STAGE:SANITIZE] ComfyUI finished in {elapsed:.1f}s — downloading & sanitizing..."
                                    )
                                    dl = self._http.get(
                                        "/view",
                                        params={
                                            "filename": meta["filename"],
                                            "subfolder": meta.get("subfolder", ""),
                                            "type": meta.get("type", "output"),
                                        },
                                    )
                                    dl.raise_for_status()
                                    save_path.parent.mkdir(parents=True, exist_ok=True)
                                    save_path.write_bytes(dl.content)
                                    return save_path
                    if status.get("completed"):
                        raise RuntimeError(
                            f"ComfyUI file prompt {prompt_id} completed with no downloadable output"
                        )

                now = time.monotonic()
                if now - last_heartbeat >= 4.0:
                    elapsed = now - started
                    q_state = self._queue_status_label(prompt_id)
                    if q_state == "waiting in queue":
                        print(f"[STAGE:GPU] Waiting in ComfyUI queue... (elapsed {elapsed:.0f}s)")
                    else:
                        print(f"[STAGE:GPU] Generating on GPU... (elapsed {elapsed:.0f}s)")
                    last_heartbeat = now
                time.sleep(poll_interval)
            raise TimeoutError(f"ComfyUI file prompt {prompt_id} did not finish within {max_wait_sec}s")

        return self._with_retry(_do, op_name=f"run_workflow_for_file({save_path.name})")
