"""Temporary diagnostic script: inspect PyTorch checkpoint structure."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

CHECKPOINT_EXTENSIONS = {".pth", ".pt", ".ckpt"}
STATE_DICT_KEYS = ("model_state_dict", "state_dict", "model")


def find_checkpoints(model_dir: Path) -> list[Path]:
    return sorted(
        p for p in model_dir.iterdir()
        if p.is_file() and p.suffix.lower() in CHECKPOINT_EXTENSIONS
    )


def resolve_state_dict(obj: object) -> tuple[str | None, dict | None]:
    if isinstance(obj, dict):
        for key in STATE_DICT_KEYS:
            if key in obj and isinstance(obj[key], dict):
                return key, obj[key]
        if obj and all(isinstance(k, str) for k in obj):
            sample = next(iter(obj.values()))
            if hasattr(sample, "shape") or isinstance(sample, torch.Tensor):
                return "top-level (direct state_dict)", obj
    return None, None


def inspect_checkpoint(checkpoint_path: Path) -> None:
    obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    print("Checkpoint inspection result")
    print()
    print(f"Model directory:\n{checkpoint_path.parent}")
    print()
    print("Files:")
    for item in sorted(checkpoint_path.parent.iterdir()):
        size_mb = item.stat().st_size / (1024 * 1024) if item.is_file() else None
        if size_mb is not None:
            print(f"  {item.name} ({size_mb:.2f} MB)")
        else:
            print(f"  {item.name}/")
    print()
    print(f"Selected checkpoint:\n{checkpoint_path.name}")
    print()
    print(f"Loaded object type:\n{type(obj).__name__}")
    print()

    if isinstance(obj, dict):
        top_keys = list(obj.keys())
        print("Top-level keys:")
        for key in top_keys:
            print(f"  - {key}")
        print()
    else:
        print("Top-level keys:\n(n/a — not a dict)")
        print()

    source, state_dict = resolve_state_dict(obj)
    if state_dict is None:
        print("State dict source:\n(not found)")
        print()
        print("State dict keys count:\n(n/a)")
        print()
        print("First 10 state dict keys:\n(n/a)")
        return

    keys = list(state_dict.keys())
    print(f"State dict source:\n{source}")
    print()
    print(f"State dict keys count:\n{len(keys)}")
    print()
    print("First 10 state dict keys:")
    for key in keys[:10]:
        print(f"  - {key}")


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    model_dir = project_root / "models" / "unet_resnet34"

    if not model_dir.is_dir():
        print(f"Directory not found: {model_dir}")
        return 1

    checkpoints = find_checkpoints(model_dir)
    if not checkpoints:
        print("Checkpoint inspection result")
        print()
        print(f"Model directory:\n{model_dir}")
        print()
        print("Files:")
        for item in sorted(model_dir.iterdir()):
            print(f"  {item.name}")
        print()
        print("Selected checkpoint:\n(not found)")
        return 1

    preferred = model_dir / "best_model.pth"
    checkpoint = preferred if preferred in checkpoints else checkpoints[0]
    inspect_checkpoint(checkpoint)
    return 0


if __name__ == "__main__":
    sys.exit(main())
