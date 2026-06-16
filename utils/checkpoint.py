from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

CHECKPOINT_REPO = "HgNam123456/xla_ck"
CHECKPOINT_BRANCH = "main"
CHECKPOINT_FILES = {
    "best.pth": {
        "url": f"https://media.githubusercontent.com/media/{CHECKPOINT_REPO}/{CHECKPOINT_BRANCH}/models/best.pth",
        "release_url": f"https://github.com/{CHECKPOINT_REPO}/releases/download/v1.0/best.pth",
    },
    "best_config.json": {
        "url": f"https://raw.githubusercontent.com/{CHECKPOINT_REPO}/{CHECKPOINT_BRANCH}/models/best_config.json",
        "release_url": f"https://github.com/{CHECKPOINT_REPO}/releases/download/v1.0/best_config.json",
    },
}


def _download(url: str, dest: Path, chunk_size: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "xla_ck-checkpoint-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def _looks_like_pytorch_checkpoint(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as f:
        head = f.read(256)
    if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return False
    return True


def ensure_file(name: str, dest: Path | None = None, force: bool = False) -> Path:
    meta = CHECKPOINT_FILES[name]
    dest = Path(dest or Path("models") / name)
    if not force and dest.exists():
        if name.endswith(".pth") and not _looks_like_pytorch_checkpoint(dest):
            force = True
        else:
            return dest

    errors: list[str] = []
    for key in ("url", "release_url"):
        url = meta[key]
        try:
            print(f"Downloading {name} from {url} ...")
            _download(url, dest)
            if name.endswith(".pth") and not _looks_like_pytorch_checkpoint(dest):
                dest.unlink(missing_ok=True)
                raise ValueError("Downloaded file is not a valid PyTorch checkpoint (Git LFS pointer?)")
            print(f"Saved checkpoint to {dest}")
            return dest
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError) as exc:
            errors.append(f"{key}: {exc}")

    raise RuntimeError(
        f"Could not download {name}. Tried:\n  " + "\n  ".join(errors) +
        "\nClone the repo with Git LFS or place the file manually at "
        f"{dest.resolve()}"
    )


def ensure_checkpoint(checkpoint_path: str | Path = "./models/best.pth") -> Path:
    checkpoint_path = Path(checkpoint_path)
    ensure_file("best_config.json", checkpoint_path.with_name("best_config.json"))
    return ensure_file(checkpoint_path.name, checkpoint_path)
