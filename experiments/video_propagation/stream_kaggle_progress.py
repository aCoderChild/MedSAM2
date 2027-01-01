"""Record only the experiment progress messages from an authenticated Kaggle stream."""

import json
import signal
import sys
from kaggle import api
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelSessionLogsStreamRequest,
)
from analyze_adapter_grid import ROOT


def snapshot(slug):
    req = ApiGetKernelSessionLogsStreamRequest()
    req.user_name = "bunnoob2005"
    req.kernel_slug = slug
    req.wait_for_logs_url_seconds = 2
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.get_kernel_session_logs_stream(req)
        response.raise_for_status()
        signal.signal(signal.SIGALRM, lambda *_: sys.exit(0))
        signal.alarm(6)
        path = ROOT / "training_logs" / (slug + ".live.log")
        existing = set(path.read_text().splitlines()) if path.exists() else set()
        with path.open("a") as f:
            for line in response.iter_lines(chunk_size=128):
                try:
                    row = json.loads(
                        line.decode().removeprefix("data: ").strip().strip("[,]")
                    )
                    msg = row["data"].strip()
                except (ValueError, KeyError, TypeError):
                    continue
                if (
                    msg.startswith(
                        (
                            "M2_coarse",
                            "M3a_pre",
                            "M4_white",
                            "GPU smoke",
                            "RuntimeError:",
                            "AssertionError:",
                            "ValueError:",
                        )
                    )
                    or "Tesla T4" in msg
                    or " passed," in msg
                ):
                    if "http" in msg or len(msg) > 700:
                        continue
                    record = f"{row['time']:.1f}s {msg}"
                    if record not in existing:
                        print(record, file=f, flush=True)
                        existing.add(record)


if __name__ == "__main__":
    snapshot(sys.argv[1])
