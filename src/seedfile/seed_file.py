import os
import sys
import json
import warnings
import zipfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

FORMAT_VERSION = "v1.0.0"


# -----------------------------[Exceptions]----------------------------

class SeedError(Exception):
    pass

class ManifestError(SeedError):
    pass

class ComponentNotFoundError(SeedError):
    pass

class SeedIOError(SeedError):
    pass


# -----------------------------[Helpers]----------------------------

def _read_json(path: Path) -> Dict:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        raise ManifestError(f"Failed to read manifest: {e}")


def _write_json(path: Path, data: Dict):
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        raise SeedIOError(f"Failed to write json: {e}")


def _is_torch_tensor(obj):
    try:
        import torch
        return isinstance(obj, torch.Tensor)
    except ImportError:
        return False


def _is_torch_state_dict(obj):
    """A state_dict is a dict whose values are torch Tensors."""
    if not isinstance(obj, dict):
        return False
    try:
        import torch
        return any(isinstance(v, torch.Tensor) for v in obj.values())
    except ImportError:
        return False


def _is_numpy_array(obj):
    try:
        import numpy as np
        return isinstance(obj, np.ndarray)
    except ImportError:
        return False


def _save_torch_state_dict(obj, path: Path):
    import torch
    torch.save(obj, path)


def _load_torch_state_dict(path: Path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def _save_numpy(obj, path: Path):
    import numpy as np
    np.save(path, obj)


def _load_numpy(path: Path):
    import numpy as np
    return np.load(path, allow_pickle=False)


# -----------------------------[Core Bundle]----------------------------

class SeedBundle:
    def __init__(self, root: Path, manifest: Dict):
        self._root = Path(root)
        self._manifest = manifest

        if "components" not in manifest:
            raise ManifestError("Manifest missing 'components' field")

        # Version check
        file_version = manifest.get("format_version", "unknown")
        if file_version != FORMAT_VERSION:
            warnings.warn(
                f"This .seed file was created with format version {file_version!r}, "
                f"but the current library uses {FORMAT_VERSION!r}. "
                "Things may still work, but consider re-saving with the current version.",
                UserWarning,
                stacklevel=3,
            )

        # Python version check
        saved_python = manifest.get("metadata", {}).get("python_version", None)
        current_python = sys.version.split()[0]
        if saved_python and saved_python.split(".")[:2] != current_python.split(".")[:2]:
            warnings.warn(
                f"This .seed file was saved with Python {saved_python}, "
                f"but you are running Python {current_python}. "
                "Pickle-serialised components may fail to load.",
                UserWarning,
                stacklevel=3,
            )

    @property
    def version(self):
        return self._manifest.get("format_version", "unknown")

    def __repr__(self):
        return f"SeedBundle(version={self.version}, components={self.list_components()})"

    def __len__(self):
        return len(self._manifest["components"])

    def __contains__(self, name: str):
        return name in self._manifest["components"]

    def get(self, name: str) -> Any:
        """Return the component, deserialised to its original type."""
        try:
            filename = self._manifest["components"][name]
        except KeyError:
            raise ComponentNotFoundError(f"Component '{name}' not in manifest")

        path = self._root / filename

        if not path.exists():
            raise SeedIOError(f"Missing file: {path}")

        try:
            if filename.endswith(".pth"):
                return _load_torch_state_dict(path)
            elif filename.endswith(".npy"):
                return _load_numpy(path)
            elif filename.endswith(".json"):
                return _read_json(path)
            else:
                # pickle fallback
                import pickle
                with open(path, "rb") as f:
                    return pickle.load(f)
        except (SeedError, SeedIOError):
            raise
        except Exception as e:
            raise SeedIOError(f"Failed reading {name}: {e}")

    def get_raw(self, name: str) -> bytes:
        """Return raw file bytes (for custom deserialisation)."""
        try:
            filename = self._manifest["components"][name]
        except KeyError:
            raise ComponentNotFoundError(f"Component '{name}' not in manifest")
        path = self._root / filename
        if not path.exists():
            raise SeedIOError(f"Missing file: {path}")
        return path.read_bytes()

    def list_components(self):
        return list(self._manifest["components"].keys())

    def manifest(self):
        return self._manifest


# -----------------------------[API]----------------------------

def load(seed_path: str) -> SeedBundle:
    seed_path = Path(seed_path)

    if not seed_path.exists():
        raise SeedIOError(f"File not found: {seed_path}")

    try:
        temp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(temp_dir.name)

        with zipfile.ZipFile(seed_path, "r") as z:
            z.extractall(tmp_path)

        manifest_path = tmp_path / "manifest.json"

        if not manifest_path.exists():
            raise ManifestError("manifest.json missing in .seed file")

        manifest = _read_json(manifest_path)
        bundle = SeedBundle(tmp_path, manifest)
        bundle._temp_dir = temp_dir  # keep alive

        return bundle

    except zipfile.BadZipFile:
        raise SeedIOError("Invalid .seed file (corrupted zip)")
    except SeedError:
        raise
    except Exception as e:
        raise SeedError(f"Failed to load seed: {e}")


def save(seed_path: str, components: Dict[str, Any], serializers: Optional[Dict] = None):
    """
    components = {
        "model": state_dict_or_tensor,
        "config": dict,
        "tokenizer": object
    }
    serializers = optional custom save functions per component:
                  fn(obj, tmp_dir: Path) -> filename: str
    """

    seed_path = Path(seed_path)
    tmp_dir = Path(tempfile.mkdtemp())

    manifest = {
        "format_version": FORMAT_VERSION,
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
        },
        "components": {}
    }

    serializers = serializers or {}

    try:
        for name, obj in components.items():

            # custom serializer takes priority
            if name in serializers:
                filename = serializers[name](obj, tmp_dir)

            # torch state_dict (dict of Tensors) — must come before plain dict
            elif _is_torch_state_dict(obj):
                filename = f"{name}.pth"
                _save_torch_state_dict(obj, tmp_dir / filename)

            # single torch Tensor
            elif _is_torch_tensor(obj):
                filename = f"{name}.pth"
                import torch
                torch.save(obj, tmp_dir / filename)

            # numpy array
            elif _is_numpy_array(obj):
                filename = f"{name}.npy"
                _save_numpy(obj, tmp_dir / filename)

            elif isinstance(obj, (bytes, bytearray)):
                filename = f"{name}.bin"
                (tmp_dir / filename).write_bytes(obj)

            else:
                # Try JSON first (works for dicts, lists, primitives, and
                # objects with a __dict__), fall back to pickle.
                json_target = obj if not hasattr(obj, "__dict__") else obj.__dict__
                try:
                    filename = f"{name}.json"
                    (tmp_dir / filename).write_text(json.dumps(json_target, indent=2))
                except (TypeError, ValueError):
                    import pickle
                    filename = f"{name}.pkl"
                    with open(tmp_dir / filename, "wb") as f:
                        pickle.dump(obj, f)

            manifest["components"][name] = filename

        _write_json(tmp_dir / "manifest.json", manifest)

        with zipfile.ZipFile(seed_path, "w", zipfile.ZIP_DEFLATED) as z:
            for file in tmp_dir.iterdir():
                z.write(file, arcname=file.name)

    except SeedError:
        raise
    except Exception as e:
        raise SeedError(f"Failed to save seed: {e}")


def update(seed_path: str, name: str, new_obj: Any, serializer=None):
    """Rewrites only one component. Simple but safe: rebuild archive."""
    bundle = load(seed_path)
    manifest = bundle.manifest()

    components = {}
    serializers = {}

    for key in manifest["components"]:
        if key == name:
            components[key] = new_obj
            if serializer:
                serializers[key] = serializer
        else:
            components[key] = bundle.get(key)

    save(seed_path, components, serializers or None)


class sd:
    load = staticmethod(load)
    save = staticmethod(save)
    update = staticmethod(update)