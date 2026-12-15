"""HTTP client for headless ComfyUI execution."""

from __future__ import annotations

import io
import time
import uuid
from pathlib import Path
import httpx
from PIL import Image


class ComfyClient:
    """Minimal, reliable HTTP client for ComfyUI (/upload/image, /prompt, /history, /view)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.client_id = str(uuid.uuid4())
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._http.close()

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

    def upload_image(self, image_path: Path, overwrite: bool = True) -> str:
        """Upload a local image to ComfyUI's input folder and return its server filename."""
        with image_path.open("rb") as f:
            files = {"image": (image_path.name, f, "image/png")}
            data = {"overwrite": "true" if overwrite else "false", "type": "input"}
            resp = self._http.post("/upload/image", files=files, data=data)
            resp.raise_for_status()
            payload = resp.json()
            return str(payload["name"])

    def queue_prompt(self, workflow: dict) -> str:
        resp = self._http.post(
            "/prompt",
            json={"prompt": workflow, "client_id": self.client_id},
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"ComfyUI rejected workflow (HTTP {resp.status_code}): {resp.text}"
            )
        return str(resp.json()["prompt_id"])

    def wait_for_images(
        self, prompt_id: str, poll_interval: float = 1.0, max_wait_sec: float = 300.0
    ) -> list[Image.Image]:
        """Poll /history/{prompt_id} until completed and download all output images."""
        deadline = time.monotonic() + max_wait_sec
        while time.monotonic() < deadline:
            resp = self._http.get(f"/history/{prompt_id}")
            resp.raise_for_status()
            history = resp.json()
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {status}")

                outputs = entry.get("outputs", {})
                images: list[Image.Image] = []
                for node_out in outputs.values():
                    for img_meta in node_out.get("images", []):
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
                if images:
                    return images
            time.sleep(poll_interval)

        raise TimeoutError(f"ComfyUI prompt {prompt_id} did not finish within {max_wait_sec}s")

    def run_workflow(
        self, workflow: dict, poll_interval: float = 1.0, max_wait_sec: float = 300.0
    ) -> list[Image.Image]:
        prompt_id = self.queue_prompt(workflow)
        return self.wait_for_images(
            prompt_id, poll_interval=poll_interval, max_wait_sec=max_wait_sec
        )

    def run_workflow_for_file(
        self,
        workflow: dict,
        save_path: Path,
        poll_interval: float = 1.0,
        max_wait_sec: float = 300.0,
    ) -> Path:
        """Execute a workflow that outputs a binary file (e.g. SaveGLB 3D mesh) and download it."""
        prompt_id = self.queue_prompt(workflow)
        deadline = time.monotonic() + max_wait_sec
        while time.monotonic() < deadline:
            resp = self._http.get(f"/history/{prompt_id}")
            resp.raise_for_status()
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
            time.sleep(poll_interval)
        raise TimeoutError(f"ComfyUI file prompt {prompt_id} did not finish within {max_wait_sec}s")
