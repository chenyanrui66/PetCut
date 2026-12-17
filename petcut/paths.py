"""Project resources and Windows worker output directories."""
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "weights/mobile_sam.pt"
WEIGHTS = ROOT / "weights/locator.ts"


def project_input(value):
    """Resolve a CLI input from the caller's directory, then the project."""
    path = Path(value).expanduser()
    if not path.is_absolute() and not path.exists() and (ROOT / path).exists():
        path = ROOT / path
    return path.resolve()


def decoder_path(value):
    """Bundled checkpoints must not be shadowed by a launcher's working directory."""
    path = Path(value).expanduser()
    if not path.is_absolute() and path.parts and path.parts[0].lower() in ("weights", "runs"):
        return (ROOT / path).resolve()
    return project_input(path)


def writable_directory(path):
    directory = Path(path).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # Windows ACLs may allow reading an existing directory but deny file creation.
    with tempfile.NamedTemporaryFile(dir=directory):
        pass
    return directory


def worker_output(requested, single_image):
    """Never silently redirect a user-selected destination."""
    if requested is not None:
        return writable_directory(requested)
    if single_image:
        try:
            return writable_directory(ROOT / "outputs")
        except OSError:
            pass
    local = os.environ.get("LOCALAPPDATA")
    if local and Path(local).is_absolute():
        try:
            cache = writable_directory(Path(local) / "PetCut" / "Cache")
            return Path(tempfile.mkdtemp(prefix="session-", dir=cache))
        except OSError:
            pass
    return Path(tempfile.mkdtemp(prefix="PetCut-")).resolve()
