"""Shared settings for CH to QAS and ESS transfer with joint MWPA.
Run transfer_qas.py or transfer_ess.py to train and evaluate the model.
"""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path
import os
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "inputs"
EXPERIMENTS = [{
    "experiment_name": "mwpa_joint",
    # Keep the QAS seed schedule identical to the historical experiment.
    "seed_key": "source_proto_0p05__target_cd_proto",
    "source_key": "source_proto_0p05",
    "use_target_cd_proto": True,
    "lambda_target_cd_proto": 0.05,
}]

PARTS = {
    "qas.zip": ("qas-data", 40),
    "ess-01.zip": ("ess-data-01", 42),
    "ess-02.zip": ("ess-data-02", 42),
}


def _get_archive(name, tmp):
    """Use the release ZIP or assemble the uploaded parts in the staging directory."""
    whole = LOCAL / name
    if whole.is_file():
        return whole
    folder, count = PARTS[name]
    output = Path(tmp) / name
    print(f"Joining {count} parts of {name} ...", flush=True)
    with output.open("xb") as dst:
        for i in range(1, count + 1):
            filename = f"{name}.{i:03d}"
            for parent in (ROOT / folder, ROOT, LOCAL):
                part = parent / filename
                if part.is_file():
                    break
            else:
                raise FileNotFoundError(f"Missing {folder}/{filename}. Download the missing part and retry.")
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    return output


def prepare_inputs(domain):
    """Expand the bundled data on first use without overwriting a local dataset."""
    if domain not in ("qas", "ess"):
        raise ValueError("Unknown dataset")
    target = LOCAL / domain
    if target.is_dir():
        return target
    archive_names = ["qas.zip"] if domain == "qas" else ["ess-01.zip", "ess-02.zip"]
    manifest = LOCAL / "SHA256SUMS.txt"
    hashes = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        hashes[name] = digest
    with tempfile.TemporaryDirectory(dir=LOCAL, prefix=".unpack-") as tmp:
        stage = Path(tmp) / domain
        for name in archive_names:
            archive_path = _get_archive(name, tmp)
            if not archive_path.is_file() or not zipfile.is_zipfile(archive_path):
                raise ValueError(f"Invalid {name}. Check the archive or download its parts again.")
            print(f"Checking and extracting {name} ...", flush=True)
            with archive_path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                    raise ValueError(f"Checksum failed for {name}. Fetch the file again.")
            with zipfile.ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    rel = Path(info.filename)
                    if (rel.anchor or ".." in rel.parts or not rel.parts
                            or rel.parts[0] != domain or chr(92) in info.filename
                            or ":" in info.filename or info.is_dir()):
                        raise ValueError(f"Invalid archive path: {info.filename}")
                    dest = Path(tmp) / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as src, dest.open("xb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
        stage.rename(target)
    return target


def settings(domain, argv=None):
    p = argparse.ArgumentParser(description="Joint MWPA from CH to " + domain.upper() + " main transfer")
    p.add_argument("--data", type=Path, default=LOCAL / domain,
                   help="Path to qas/ or ess/ under the input root")
    p.add_argument("--checkpoint", type=Path, default=LOCAL / "ch.pt",
                   help="CH weights with prototype coefficient 0.05")
    p.add_argument("--output", type=Path, default=ROOT / "mwpa_runs" / domain,
                   help="Output folder. Existing completed splits are resumed.")
    p.add_argument("--repeats", type=int, choices=range(1,11), default=10,
                   help="First N repetitions at each support size (default 10)")
    p.add_argument("--k", type=int, choices=[1,2] if domain=="qas" else [1,3,5],
                   help="Run only one support size")
    p.add_argument("--deterministic", action="store_true",
                   help="For new same-machine repetitions, disable cuDNN benchmarking and require deterministic kernels")
    args=p.parse_args(argv)
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("[DETERMINISTIC] Using deterministic kernels for a new run.")
        if args.output == ROOT / "mwpa_runs" / domain:
            args.output = ROOT / "mwpa_deterministic_runs" / domain
    if args.data == LOCAL / domain and not args.data.exists():
        prepare_inputs(domain)
    if not args.checkpoint.is_file() or not args.data.is_dir():
        p.error(f"Check --checkpoint {args.checkpoint} and --data {args.data}")
    # Reject result folders from earlier objectives instead of resuming them.
    marker = args.output / ".mwpa_config"
    tag = f"mwpa_joint_v1 {domain} deterministic={args.deterministic}"
    if args.output.exists() and any(args.output.iterdir()):
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != tag:
            p.error("Output contains results from a different run. Choose a new --output.")
    args.output.mkdir(parents=True, exist_ok=True)
    marker.write_text(tag, encoding="utf-8")
    return args

def source_models(checkpoint):
    return {"source_proto_0p05": {
        "display_name":"Source prototype contrast lambda=0.05",
        "lambda_source_proto":0.05, "checkpoint":str(checkpoint.resolve())}}

def load_ch(path, device):
    """Load CH tensor weights or a legacy checkpoint with NumPy summaries."""
    with torch.serialization.safe_globals([
        np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("float32"))
    ]):
        ckpt = torch.load(path, map_location=device, weights_only=True)
    return ckpt.get("model_state", ckpt)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
