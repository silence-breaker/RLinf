# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Send one local Omni worker a bucket at a time via vLLM-Ascend HCCL."""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

_STAGING_DIR = "/dev/shm"


class HcclWteSender:
    """Keep the serving stack and its torch-npu runtime out of the trainer."""

    def __init__(self, post: Callable, device_index: int, timeout: float):
        python = os.environ.get("RLINF_HCCL_PYTHON")
        if not python or not os.path.isabs(python):
            raise ValueError(
                "Set RLINF_HCCL_PYTHON to an absolute Python or wrapper path."
            )
        self._post = post
        self._timeout = timeout
        self._process = subprocess.Popen(
            [python, __file__, str(device_index)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            os.set_blocking(self._process.stdout.fileno(), False)
            self._wait_ready()
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                address, port = sock.getsockname()
            info = {"master_address": address, "master_port": port, "world_size": 2}
            self._collective(
                "/init_weight_transfer_engine",
                {"init_info": {**info, "rank_offset": 1, "packed": False}},
                info,
            )
        except BaseException:
            self.close()
            raise

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                ack = os.read(self._process.stdout.fileno(), 1)
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for the HCCL sender.")
                time.sleep(0.01)
                continue
            if ack != b"1":
                raise RuntimeError("HCCL sender failed. Check the sender's stderr.")
            return

    def _collective(self, endpoint: str, payload: dict, command: dict) -> None:
        # Start the sender first. The server HTTP call waits for the collective.
        try:
            print(json.dumps(command), file=self._process.stdin, flush=True)
            self._post(endpoint, payload)
            self._wait_ready()
        except BaseException:
            # A late completion must never acknowledge a later bucket.
            self.close()
            raise

    def broadcast_tensors(self, tensors: dict, update_id: str) -> None:
        """Stage only the current bucket in a private tmpfs directory."""
        from safetensors.torch import save_file

        if self._process.poll() is not None:
            raise RuntimeError(
                "HCCL sender stopped. Restart both peers before retrying."
            )
        names = sorted(tensors)
        size = sum(t.numel() * t.element_size() for t in tensors.values())
        if shutil.disk_usage(_STAGING_DIR).free <= size:
            raise RuntimeError("Insufficient /dev/shm for the HCCL weight bucket.")
        info = {
            "names": names,
            "dtype_names": [str(tensors[k].dtype).split(".")[-1] for k in names],
            "shapes": [list(tensors[k].shape) for k in names],
            "packed": False,
            "update_id": update_id,
        }
        with tempfile.TemporaryDirectory(dir=_STAGING_DIR) as directory:
            path = str(Path(directory) / "weights.safetensors")
            save_file({k: tensors[k].detach().cpu().contiguous() for k in names}, path)
            self._collective("/update_weights", {"update_info": info}, {"path": path})

    def close(self) -> None:
        """Close the communicator on EOF or reap a blocked sender."""
        try:
            self._process.stdin.close()
            self._process.wait(timeout=min(self._timeout, 10.0))
        except (subprocess.TimeoutExpired, BrokenPipeError):
            self._process.kill()
            self._process.wait()
        finally:
            self._process.stdout.close()


def _run_sender(device_index: int) -> None:
    # Reserve the pipe for acknowledgements before importing vendor libraries.
    replies = os.dup(1)
    os.dup2(2, 1)
    import torch
    import torch_npu  # noqa: F401
    from safetensors.torch import load_file
    from vllm_ascend.distributed.weight_transfer import hccl_common

    torch.npu.set_device(device_index)
    os.write(replies, b"1")
    group = hccl_common.trainer_init(json.loads(input()))
    try:
        os.write(replies, b"1")
        for line in sys.stdin:
            weights = load_file(json.loads(line)["path"])
            stream = torch.npu.current_stream()
            for name in sorted(weights):
                tensor = weights[name].to("npu").contiguous()
                group.broadcast(tensor, src=0, stream=stream)
                del tensor
            torch.npu.synchronize()
            del weights
            os.write(replies, b"1")
    finally:
        group.close()


if __name__ == "__main__":
    _run_sender(int(sys.argv[1]))
