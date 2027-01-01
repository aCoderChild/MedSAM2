"""Build private notebook sources in isolation. Never execute a notebook or submit a job."""

import base64
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
import pytest


@pytest.mark.parametrize(
    "script,args",
    [
        ("representation/package_reference_probe_kaggle", ["first", "TARGET"]),
        ("representation/package_complementarity", []),
        ("representation/package_geometry_and_matching_kaggle", []),
        ("frame_matching/package_feature_matching_kaggle", []),
        *(
            ("video_propagation/package_initial_adapter_kaggle", args)
            for args in ([], ["--m3-only"], ["--batched"])
        ),
        *(
            ("video_propagation/package_adapter_grid_kaggle", [batch])
            for batch in ("17", "29", "41", "m2", "eval")
        ),
        (
            "video_propagation/package_adapter_grid_kaggle",
            ["17", "--resume", "previous"],
        ),
    ],
)
def test_private_package(tmp_path, script, args):
    if (
        args == ["eval"]
        and not Path(
            "outputs/native_propagation/phase_iii2/configurations/verified.csv"
        ).is_file()
    ):
        pytest.skip("Private verified adapter manifest is unavailable")
    args = [str(tmp_path / "reference") if a == "TARGET" else a for a in args]
    subprocess.run(
        [sys.executable, f"experiments/{script}.py", *args],
        env=dict(os.environ, MEDSAM_PACKAGE_DIR=str(tmp_path)),
        check=True,
    )
    (meta,) = tmp_path.glob("*/kernel-metadata.json")
    settings = json.loads(meta.read_text())
    assert all(str(settings[k]).lower() == "true" for k in ("is_private", "enable_gpu"))
    notebook = json.loads((meta.parent / settings["code_file"]).read_text())
    source = ""
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            text = "".join(cell["source"])
            compile(text, script, "exec")
            source += text
    encoded = re.search(r"[a-zA-Z0-9+/=]{1000,}", source).group()
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as z:
        members = set(z.namelist())
        for f in Path("experiments/common").glob("*.py"):
            assert str(f) in members
        assert not any(f.endswith((".parquet", ".pt", ".pem")) for f in members)
        for path in re.findall(r"experiments/[\w/]+\.py\b", source):
            assert path in members
