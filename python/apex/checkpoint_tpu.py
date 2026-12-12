"""Bulletproof 420s (7-min) Atomic TPU -> Google Drive Checkpointer for PFR-T-Apex-3B.

Reuses the battle-tested 4-stage atomic Drive protocol from ``pfrt_hybrid_512m``
upgraded for JAX / TPU v5e-1 and pickle-free ``.npz`` pytree serialization:

  Stage 1: Convert device arrays (``jax.device_get`` when JAX is present) into
           host NumPy arrays (with exact ``uint16`` bit-view preservation for
           ``bfloat16``), serialize pytree schema + flat arrays into
           ``ckpt_slot_{i}.npz.tmp.<pid>``.
  Stage 2: ``f.flush()`` + ``os.fsync(f.fileno())`` + streaming SHA-256 digest.
  Stage 3: Atomic ``os.replace()`` into 3-slot ring buffer
           (``ckpt_slot_0.npz`` .. ``ckpt_slot_2.npz``), atomic publish of
           ``latest.npz`` (POSIX O(1) hardlink+replace with Drive FUSE
           fsync-copy fallback), and atomic ``best_val.npz`` update on new best.
  Stage 4: Atomic write+fsync+replace of ``state.json`` (exact ``step``,
           ``stage``, ``active_window_idx``, ``tokens_seen``, ``data_cursor``,
           Python/NumPy/JAX RNG states, active config/stage metadata, and
           SHA-256 checksums for every slot), plus durable ``metrics.jsonl``
           append and automatic backup copy of active config & stage metadata.

Maintainer: l4rp7
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore

    JAX_AVAILABLE = True
except (ImportError, OSError):
    jax = None  # type: ignore
    jnp = None  # type: ignore
    JAX_AVAILABLE = False


# ---------------------------------------------------------------------------
# Low-Level Atomic File & Checksum Primitives (Drive FUSE Safe)
# ---------------------------------------------------------------------------


def _fsync_directory(dir_path: Path) -> None:
    """Fsync parent directory so rename metadata is durable (Google Drive FUSE safe)."""
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(str(dir_path), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(target_path: Path, data: bytes) -> str:
    """4-stage atomic write: .tmp.<pid> -> flush + fsync -> os.replace -> dir fsync."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f"{target_path.name}.tmp.{os.getpid()}"
    digest = hashlib.sha256(data).hexdigest()
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        _fsync_directory(target_path.parent)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return digest


def atomic_copy_file(src_path: Path, dst_path: Path, prefer_hardlink: bool = True) -> None:
    """Atomically publish ``dst_path`` from ``src_path`` (hardlink + Drive FUSE fallback)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f"{dst_path.name}.tmp.{os.getpid()}"
    if tmp_path.exists():
        tmp_path.unlink()

    if prefer_hardlink:
        try:
            os.link(src_path, tmp_path)
            os.replace(tmp_path, dst_path)
            _fsync_directory(dst_path.parent)
            return
        except OSError:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    try:
        with open(src_path, "rb") as src, open(tmp_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, dst_path)
        _fsync_directory(dst_path.parent)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _json_sanitize(obj: Any) -> Any:
    """Recursively sanitize objects into strict JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if JAX_AVAILABLE and isinstance(obj, jax.Array):
        return np.asarray(jax.device_get(obj)).tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return str(obj)


# ---------------------------------------------------------------------------
# Bit-Exact RNG State Capture & Restoration (Python, NumPy, np.Generator, JAX)
# ---------------------------------------------------------------------------


def _serialize_python_rng(py_state: Tuple[Any, ...]) -> Dict[str, Any]:
    version, internal_state, gauss_next = py_state
    return {
        "version": int(version),
        "state": [int(x) for x in internal_state],
        "gauss_next": float(gauss_next) if gauss_next is not None else None,
    }


def _deserialize_python_rng(data: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        int(data["version"]),
        tuple(int(x) for x in data["state"]),
        float(data["gauss_next"]) if data["gauss_next"] is not None else None,
    )


def _serialize_numpy_legacy_rng(np_state: Tuple[Any, ...]) -> Dict[str, Any]:
    bitgen, keys, pos, has_gauss, cached_gaussian = np_state
    return {
        "bitgen": str(bitgen),
        "keys": [int(x) for x in keys.tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _deserialize_numpy_legacy_rng(data: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(data["bitgen"]),
        np.asarray(data["keys"], dtype=np.uint32),
        int(data["pos"]),
        int(data["has_gauss"]),
        float(data["cached_gaussian"]),
    )


def _serialize_jax_key(jax_rng_key: Any) -> Optional[Dict[str, Any]]:
    """Serialize a JAX PRNGKey (or pure-NumPy uint32 PRNG key) bit-for-bit."""
    if jax_rng_key is None:
        return None
    if JAX_AVAILABLE and isinstance(jax_rng_key, jax.Array):
        # Supports both legacy uint32[2] keys and typed jax.random.key(...) arrays
        try:
            raw = np.asarray(jax.device_get(jax.random.key_data(jax_rng_key)), dtype=np.uint32)
            typed = True
        except Exception:
            raw = np.asarray(jax.device_get(jax_rng_key), dtype=np.uint32)
            typed = False
        return {"typed": typed, "shape": list(raw.shape), "words_u32": [int(x) for x in raw.reshape(-1)]}
    raw = np.asarray(jax_rng_key, dtype=np.uint32)
    return {"typed": False, "shape": list(raw.shape), "words_u32": [int(x) for x in raw.reshape(-1)]}


def _deserialize_jax_key(data: Optional[Dict[str, Any]], as_jax: bool = True) -> Any:
    if data is None:
        return None
    raw = np.asarray(data["words_u32"], dtype=np.uint32).reshape(tuple(data["shape"]))
    if as_jax and JAX_AVAILABLE:
        if data.get("typed", False) and hasattr(jax.random, "wrap_key_data"):
            return jax.random.wrap_key_data(jnp.asarray(raw, dtype=jnp.uint32))
        return jnp.asarray(raw, dtype=jnp.uint32)
    return raw


def capture_rng_state(
    np_generator: Optional[np.random.Generator] = None,
    jax_rng_key: Any = None,
) -> Dict[str, Any]:
    """Capture bit-exact Python, NumPy legacy, optional NumPy Generator, and JAX RNG states."""
    rng: Dict[str, Any] = {
        "python": _serialize_python_rng(random.getstate()),
        "numpy_legacy": _serialize_numpy_legacy_rng(np.random.get_state()),
        "numpy_generator": _json_sanitize(np_generator.bit_generator.state)
        if np_generator is not None
        else None,
        "jax_key": _serialize_jax_key(jax_rng_key),
    }
    return rng


def restore_rng_state(
    rng_state: Optional[Dict[str, Any]],
    np_generator: Optional[np.random.Generator] = None,
    as_jax_key: bool = True,
) -> Any:
    """Restore Python, NumPy legacy, optional NumPy Generator, and return restored JAX key."""
    if not rng_state:
        return None
    if rng_state.get("python") is not None:
        random.setstate(_deserialize_python_rng(rng_state["python"]))
    if rng_state.get("numpy_legacy") is not None:
        np.random.set_state(_deserialize_numpy_legacy_rng(rng_state["numpy_legacy"]))
    if np_generator is not None and rng_state.get("numpy_generator") is not None:
        np_generator.bit_generator.state = rng_state["numpy_generator"]
    return _deserialize_jax_key(rng_state.get("jax_key"), as_jax=as_jax_key)


# ---------------------------------------------------------------------------
# Pickle-Free Pytree <-> Flat .npz Encoding (Bit-Exact incl. BF16!)
# ---------------------------------------------------------------------------


def _is_array_leaf(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return True
    if JAX_AVAILABLE and isinstance(obj, jax.Array):
        return True
    return False


def _array_to_host_storable(arr: Any) -> Tuple[np.ndarray, str]:
    """Convert NumPy or JAX array to host NumPy array + exact dtype tag."""
    if JAX_AVAILABLE and isinstance(arr, jax.Array):
        dtype_str = str(arr.dtype)
        if dtype_str == "bfloat16":
            u16 = np.asarray(jax.device_get(jax.lax.bitcast_convert_type(arr, jnp.uint16)), dtype=np.uint16)
            return u16, "bfloat16"
        return np.asarray(jax.device_get(arr)), dtype_str

    np_arr = np.asarray(arr)
    dtype_str = str(np_arr.dtype)
    if dtype_str == "bfloat16":
        return np_arr.view(np.uint16).copy(), "bfloat16"
    return np_arr, dtype_str


def _host_storable_to_array(arr: np.ndarray, dtype_tag: str, to_jax: bool = False) -> Any:
    """Restore exact dtype (including bfloat16 on JAX TPU or float32/uint16 on VM)."""
    if dtype_tag == "bfloat16":
        if to_jax and JAX_AVAILABLE:
            return jax.lax.bitcast_convert_type(jnp.asarray(arr, dtype=jnp.uint16), jnp.bfloat16)
        # On pure NumPy VM without ml_dtypes, keep exact uint16 bits if bfloat16 unavailable
        try:
            dt = np.dtype("bfloat16")
            return arr.view(dt).copy()
        except TypeError:
            return arr.astype(np.uint16, copy=True)

    if to_jax and JAX_AVAILABLE:
        return jnp.asarray(arr, dtype=getattr(jnp, dtype_tag, arr.dtype))
    return np.array(arr, dtype=np.dtype(dtype_tag), copy=True)


def _encode_pytree(obj: Any, prefix: str, array_bag: Dict[str, np.ndarray]) -> Any:
    """Encode arbitrary nested dict/list/tuple/scalar/array tree into JSON schema + flat arrays."""
    if _is_array_leaf(obj):
        idx = len(array_bag)
        key = f"{prefix}__{idx}"
        host_arr, dtype_tag = _array_to_host_storable(obj)
        array_bag[key] = host_arr
        return {
            "__kind__": "array",
            "key": key,
            "dtype": dtype_tag,
            "shape": list(host_arr.shape),
        }
    if isinstance(obj, dict):
        return {
            "__kind__": "dict",
            "items": [[str(k), _encode_pytree(v, prefix, array_bag)] for k, v in obj.items()],
        }
    if isinstance(obj, tuple):
        return {
            "__kind__": "tuple",
            "items": [_encode_pytree(v, prefix, array_bag) for v in obj],
        }
    if isinstance(obj, list):
        return {
            "__kind__": "list",
            "items": [_encode_pytree(v, prefix, array_bag) for v in obj],
        }
    if isinstance(obj, np.integer):
        return {"__kind__": "int", "val": int(obj)}
    if isinstance(obj, np.floating):
        return {"__kind__": "float", "val": float(obj)}
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return {"__kind__": "prim", "val": obj}
    return {"__kind__": "str", "val": str(obj)}


def _decode_pytree(node: Any, npz_data: Any, to_jax: bool = False) -> Any:
    if not isinstance(node, dict) or "__kind__" not in node:
        return node
    kind = node["__kind__"]
    if kind == "array":
        raw = npz_data[node["key"]]
        return _host_storable_to_array(raw, node["dtype"], to_jax=to_jax)
    if kind == "dict":
        return {k: _decode_pytree(v, npz_data, to_jax=to_jax) for k, v in node["items"]}
    if kind == "tuple":
        return tuple(_decode_pytree(v, npz_data, to_jax=to_jax) for v in node["items"])
    if kind == "list":
        return [_decode_pytree(v, npz_data, to_jax=to_jax) for v in node["items"]]
    if kind == "int":
        return int(node["val"])
    if kind == "float":
        return float(node["val"])
    return node["val"]


# ---------------------------------------------------------------------------
# AtomicTpuDriveCheckpointer
# ---------------------------------------------------------------------------


class AtomicTpuDriveCheckpointer:
    """Wall-clock 420s (7-min) atomic Google Drive checkpointer for TPU v5e-1.

    Directory layout inside ``checkpoint_dir``:
      - ``ckpt_slot_0.npz``, ``ckpt_slot_1.npz``, ``ckpt_slot_2.npz`` (3-slot ring)
      - ``latest.npz`` (atomic mirror/hardlink of newest committed slot)
      - ``best_val.npz`` (atomic best-validation checkpoint)
      - ``state.json`` (atomic manifest: step, stage, active_window_idx,
        tokens_seen, data_cursor, RNG states, SHA-256 digests, active config)
      - ``metrics.jsonl`` (durable fsynced step-by-step JSONL telemetry)
      - ``config_backup/`` (automatic atomic backup of active config & stage metadata)
    """

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        save_interval_sec: float = 420.0,
        ring_slots: int = 3,
        prefer_hardlink_latest: bool = True,
        verify_checksum_on_load: bool = True,
        compressed: bool = False,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_interval_sec = float(save_interval_sec)
        self.ring_slots = max(1, int(ring_slots))
        self.prefer_hardlink_latest = bool(prefer_hardlink_latest)
        self.verify_checksum_on_load = bool(verify_checksum_on_load)
        self.compressed = bool(compressed)

        self.state_path = self.checkpoint_dir / "state.json"
        self.latest_path = self.checkpoint_dir / "latest.npz"
        self.best_val_path = self.checkpoint_dir / "best_val.npz"
        self.metrics_path = self.checkpoint_dir / "metrics.jsonl"
        self.backup_dir = self.checkpoint_dir / "config_backup"

        self._next_slot: int = 0
        self._slot_history: List[Dict[str, Any]] = []
        self._best_val_loss: float = float("inf")
        self._best_val_sha256: Optional[str] = None
        self._last_save_mono: float = time.monotonic()

        self.cleanup_orphaned_temps()
        self._sync_from_state_json()

    def _slot_path(self, slot_idx: int) -> Path:
        return self.checkpoint_dir / f"ckpt_slot_{slot_idx % self.ring_slots}.npz"

    def cleanup_orphaned_temps(self) -> List[Path]:
        """Delete orphaned ``*.tmp.*`` files left behind by hard Colab disconnects."""
        removed: List[Path] = []
        for entry in self.checkpoint_dir.glob("*.tmp.*"):
            try:
                entry.unlink()
                removed.append(entry)
            except OSError:
                pass
        return removed

    def read_state_json(self) -> Optional[Dict[str, Any]]:
        if not self.state_path.exists():
            return None
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    def _sync_from_state_json(self) -> None:
        st = self.read_state_json()
        if st is not None:
            active_slot = int(st.get("active_slot", -1))
            self._next_slot = (active_slot + 1) % self.ring_slots
            history = st.get("slot_history", [])
            if isinstance(history, list):
                self._slot_history = list(history)
            bvl = st.get("best_val_loss")
            if bvl is not None:
                self._best_val_loss = float(bvl)
            self._best_val_sha256 = st.get("best_val_sha256")

    def should_save(self, now_mono: Optional[float] = None) -> bool:
        """Return True when wall-clock save interval (default 420s = 7 min) has elapsed."""
        if self.save_interval_sec <= 0:
            return False
        now = time.monotonic() if now_mono is None else float(now_mono)
        return (now - self._last_save_mono) >= self.save_interval_sec

    def reset_save_timer(self, now_mono: Optional[float] = None) -> None:
        self._last_save_mono = time.monotonic() if now_mono is None else float(now_mono)

    def has_checkpoint(self) -> bool:
        if self.state_path.exists() or self.latest_path.exists():
            return True
        return any(self._slot_path(i).exists() for i in range(self.ring_slots))

    # ------------------------------------------------------------------
    # Durable Metrics Logging (metrics.jsonl)
    # ------------------------------------------------------------------

    def append_metric(self, record: Dict[str, Any]) -> None:
        """Durably append one JSON line to ``metrics.jsonl`` with flush + fsync."""
        row = dict(_json_sanitize(record))
        row.setdefault("timestamp_utc", _dt.datetime.now(_dt.timezone.utc).isoformat())
        line = (json.dumps(row, sort_keys=True) + "\n").encode("utf-8")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with open(self.metrics_path, "ab") as f:
            f.write(line)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Automatic Backup Copy of Active Config & Stage Metadata
    # ------------------------------------------------------------------

    def backup_active_config_and_metadata(
        self,
        *,
        stage: str,
        config: Optional[Dict[str, Any]] = None,
        stage_meta: Optional[Dict[str, Any]] = None,
        extra_files: Optional[Sequence[Union[str, Path]]] = None,
    ) -> Dict[str, Any]:
        """Atomically back up active config, stage metadata, and optional source files."""
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        backed_up: List[str] = []

        if config is not None:
            cfg_bytes = (json.dumps(_json_sanitize(config), indent=2, sort_keys=True) + "\n").encode("utf-8")
            atomic_write_bytes(self.backup_dir / "active_config.json", cfg_bytes)
            backed_up.append("active_config.json")

        meta_payload = {
            "stage": str(stage),
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "stage_meta": _json_sanitize(stage_meta or {}),
        }
        meta_bytes = (json.dumps(meta_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        stage_file = f"stage_meta_{stage}.json"
        atomic_write_bytes(self.backup_dir / stage_file, meta_bytes)
        atomic_write_bytes(self.backup_dir / "active_stage_meta.json", meta_bytes)
        backed_up.extend([stage_file, "active_stage_meta.json"])

        for ef in extra_files or ():
            ep = Path(ef)
            if ep.is_file():
                atomic_write_bytes(self.backup_dir / ep.name, ep.read_bytes())
                backed_up.append(ep.name)

        return {"backup_dir": str(self.backup_dir), "backed_up": backed_up}

    # ------------------------------------------------------------------
    # Atomic .npz Payload Writer & Reader
    # ------------------------------------------------------------------

    def _write_npz_atomic(
        self,
        *,
        target_path: Path,
        meta_payload: Dict[str, Any],
        weights: Any,
        optimizer_state: Any,
    ) -> str:
        """Write pickle-free .npz to .tmp.<pid>, flush+fsync, compute SHA-256, os.replace."""
        array_bag: Dict[str, np.ndarray] = {}
        weights_schema = _encode_pytree(weights, "w", array_bag)
        opt_schema = _encode_pytree(optimizer_state, "opt", array_bag)

        envelope = {
            "format_version": "pfrt_apex_tpu_ckpt_v2",
            "meta": _json_sanitize(meta_payload),
            "weights_schema": weights_schema,
            "optimizer_schema": opt_schema,
        }
        envelope_bytes = json.dumps(envelope, sort_keys=True).encode("utf-8")
        array_bag["__meta_json__"] = np.frombuffer(envelope_bytes, dtype=np.uint8).copy()

        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.parent / f"{target_path.name}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "wb") as f:
                if self.compressed:
                    np.savez_compressed(f, **array_bag)
                else:
                    np.savez(f, **array_bag)
                f.flush()
                os.fsync(f.fileno())
            digest = sha256_file(tmp_path)
            os.replace(tmp_path, target_path)
            _fsync_directory(target_path.parent)
            return digest
        except BaseException:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def _read_npz_payload(self, path: Path, to_jax: bool = False) -> Dict[str, Any]:
        """Read pickle-free .npz archive and reconstruct exact weights, optimizer state, and meta."""
        with np.load(path, allow_pickle=False) as npz:
            if "__meta_json__" not in npz.files:
                raise ValueError(f"Missing __meta_json__ header in {path}")
            raw_json = bytes(npz["__meta_json__"].tobytes()).decode("utf-8")
            envelope = json.loads(raw_json)
            if envelope.get("format_version") != "pfrt_apex_tpu_ckpt_v2":
                raise ValueError(f"Unsupported checkpoint format: {envelope.get('format_version')}")
            weights = _decode_pytree(envelope["weights_schema"], npz, to_jax=to_jax)
            optimizer_state = _decode_pytree(envelope["optimizer_schema"], npz, to_jax=to_jax)
            meta = envelope["meta"]

        return {
            "step": int(meta["step"]),
            "stage": str(meta["stage"]),
            "active_window_idx": int(meta["active_window_idx"]),
            "tokens_seen": int(meta["tokens_seen"]),
            "wall_time_sec": float(meta.get("wall_time_sec", 0.0)),
            "best_val_loss": float(meta.get("best_val_loss", float("inf"))),
            "data_cursor": meta.get("data_cursor", {}),
            "config": meta.get("config", {}),
            "stage_meta": meta.get("stage_meta", {}),
            "rng_state": meta.get("rng_state", {}),
            "weights": weights,
            "optimizer_state": optimizer_state,
            "timestamp_utc": meta.get("timestamp_utc"),
            "reason": meta.get("reason", "periodic"),
        }

    # ------------------------------------------------------------------
    # Full 4-Stage Atomic Save
    # ------------------------------------------------------------------

    def save(
        self,
        *,
        step: int,
        stage: str,
        active_window_idx: int,
        tokens_seen: int,
        data_cursor: Optional[Dict[str, Any]],
        weights: Any,
        optimizer_state: Any = None,
        val_loss: Optional[float] = None,
        best_val_loss: Optional[float] = None,
        wall_time_sec: float = 0.0,
        config: Optional[Dict[str, Any]] = None,
        stage_meta: Optional[Dict[str, Any]] = None,
        rng_state: Optional[Dict[str, Any]] = None,
        np_generator: Optional[np.random.Generator] = None,
        jax_rng_key: Any = None,
        reason: str = "periodic",
        metrics_row: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute atomic 4-stage TPU->Drive save with 3-slot SHA-256 ring buffer."""
        t0 = time.monotonic()
        timestamp_utc = _dt.datetime.now(_dt.timezone.utc).isoformat()
        captured_rng = (
            rng_state
            if rng_state is not None
            else capture_rng_state(np_generator=np_generator, jax_rng_key=jax_rng_key)
        )

        # Track best validation loss across calls
        if best_val_loss is not None:
            self._best_val_loss = min(self._best_val_loss, float(best_val_loss))
        is_new_best = False
        if val_loss is not None and float(val_loss) < self._best_val_loss:
            self._best_val_loss = float(val_loss)
            is_new_best = True

        slot_idx = self._next_slot % self.ring_slots
        slot_path = self._slot_path(slot_idx)

        meta_payload = {
            "timestamp_utc": timestamp_utc,
            "reason": str(reason),
            "step": int(step),
            "stage": str(stage),
            "active_window_idx": int(active_window_idx),
            "tokens_seen": int(tokens_seen),
            "wall_time_sec": float(wall_time_sec),
            "val_loss": float(val_loss) if val_loss is not None else None,
            "best_val_loss": float(self._best_val_loss),
            "data_cursor": data_cursor or {},
            "config": config or {},
            "stage_meta": stage_meta or {},
            "rng_state": captured_rng,
        }

        # Stages 1-3a: Atomic write into ring slot ckpt_slot_{i}.npz
        slot_sha256 = self._write_npz_atomic(
            target_path=slot_path,
            meta_payload=meta_payload,
            weights=weights,
            optimizer_state=optimizer_state,
        )

        # Stage 3b: Atomically publish latest.npz
        atomic_copy_file(
            slot_path,
            self.latest_path,
            prefer_hardlink=self.prefer_hardlink_latest,
        )

        # Stage 3c: Atomically update best_val.npz if this checkpoint achieved a new best
        if is_new_best:
            atomic_copy_file(
                slot_path,
                self.best_val_path,
                prefer_hardlink=self.prefer_hardlink_latest,
            )
            self._best_val_sha256 = slot_sha256

        slot_record = {
            "slot": slot_idx,
            "filename": slot_path.name,
            "step": int(step),
            "stage": str(stage),
            "active_window_idx": int(active_window_idx),
            "tokens_seen": int(tokens_seen),
            "sha256": slot_sha256,
            "size_bytes": slot_path.stat().st_size,
            "timestamp_utc": timestamp_utc,
        }
        self._slot_history = [r for r in self._slot_history if int(r.get("slot", -1)) != slot_idx]
        self._slot_history.insert(0, slot_record)
        self._slot_history = self._slot_history[: self.ring_slots]

        # Automatic backup copy of active config & stage metadata
        self.backup_active_config_and_metadata(
            stage=stage,
            config=config,
            stage_meta={
                **(stage_meta or {}),
                "step": int(step),
                "active_window_idx": int(active_window_idx),
                "tokens_seen": int(tokens_seen),
                "best_val_loss": float(self._best_val_loss),
            },
        )

        # Stage 4: Atomically commit state.json
        state_doc: Dict[str, Any] = {
            "format_version": "pfrt_apex_state_v2",
            "timestamp_utc": timestamp_utc,
            "reason": str(reason),
            "step": int(step),
            "stage": str(stage),
            "active_window_idx": int(active_window_idx),
            "tokens_seen": int(tokens_seen),
            "wall_time_sec": float(wall_time_sec),
            "val_loss": float(val_loss) if val_loss is not None else None,
            "best_val_loss": float(self._best_val_loss),
            "best_val_file": self.best_val_path.name if self.best_val_path.exists() else None,
            "best_val_sha256": self._best_val_sha256,
            "active_slot": slot_idx,
            "active_slot_file": slot_path.name,
            "latest_file": self.latest_path.name,
            "sha256": slot_sha256,
            "size_bytes": slot_record["size_bytes"],
            "slot_history": self._slot_history,
            "data_cursor": _json_sanitize(data_cursor or {}),
            "rng_state": _json_sanitize(captured_rng),
            "config": _json_sanitize(config or {}),
            "stage_meta": _json_sanitize(stage_meta or {}),
            "save_duration_sec": round(time.monotonic() - t0, 4),
        }
        state_bytes = (json.dumps(state_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(self.state_path, state_bytes)

        if metrics_row is not None:
            self.append_metric(metrics_row)

        self._next_slot = (slot_idx + 1) % self.ring_slots
        self._last_save_mono = time.monotonic()
        return state_doc

    # ------------------------------------------------------------------
    # SHA-256 Verified Auto-Resume Loader with Automatic Ring Fallback
    # ------------------------------------------------------------------

    def load_latest(
        self,
        *,
        restore_rng: bool = True,
        np_generator: Optional[np.random.Generator] = None,
        to_jax: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Load newest SHA-256 verified checkpoint, falling back automatically across ring slots."""
        self.cleanup_orphaned_temps()
        st = self.read_state_json()

        candidates: List[Tuple[Path, Optional[str]]] = []
        seen_paths: set = set()

        def _add(p: Path, expected_sha: Optional[str]) -> None:
            key = str(p)
            if key not in seen_paths and p.exists():
                seen_paths.add(key)
                candidates.append((p, expected_sha))

        if st is not None:
            _add(self.latest_path, st.get("sha256"))
            active_name = st.get("active_slot_file")
            if active_name:
                _add(self.checkpoint_dir / active_name, st.get("sha256"))
            for rec in st.get("slot_history", []):
                fname = rec.get("filename")
                if fname:
                    _add(self.checkpoint_dir / fname, rec.get("sha256"))
            if self.best_val_path.exists():
                _add(self.best_val_path, st.get("best_val_sha256"))

        # Fallback scan if state.json was truncated or missing
        disk_paths: List[Path] = []
        if self.latest_path.exists():
            disk_paths.append(self.latest_path)
        for i in range(self.ring_slots):
            sp = self._slot_path(i)
            if sp.exists():
                disk_paths.append(sp)
        if self.best_val_path.exists():
            disk_paths.append(self.best_val_path)
        disk_paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for dp in disk_paths:
            _add(dp, None)

        warnings_list: List[str] = []
        for path, expected_sha in candidates:
            try:
                if self.verify_checksum_on_load and expected_sha:
                    actual_sha = sha256_file(path)
                    if actual_sha != expected_sha:
                        warnings_list.append(
                            f"{path.name}: SHA-256 mismatch "
                            f"(expected {expected_sha[:12]}, got {actual_sha[:12]})"
                        )
                        continue
                payload = self._read_npz_payload(path, to_jax=to_jax)
                payload["loaded_from"] = str(path)
                payload["recovery_warnings"] = list(warnings_list)

                if restore_rng:
                    jax_key = restore_rng_state(
                        payload.get("rng_state"),
                        np_generator=np_generator,
                        as_jax_key=to_jax,
                    )
                    payload["restored_jax_rng_key"] = jax_key
                else:
                    payload["restored_jax_rng_key"] = None

                return payload
            except Exception as exc:
                warnings_list.append(f"{path.name}: failed to load ({exc})")

        return None

    def load_best_val(
        self,
        *,
        restore_rng: bool = False,
        to_jax: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Load ``best_val.npz`` after verifying its recorded SHA-256 checksum."""
        if not self.best_val_path.exists():
            return None
        st = self.read_state_json()
        expected_sha = st.get("best_val_sha256") if st else None
        if self.verify_checksum_on_load and expected_sha:
            actual_sha = sha256_file(self.best_val_path)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"best_val.npz SHA-256 mismatch: expected {expected_sha[:12]}, got {actual_sha[:12]}"
                )
        payload = self._read_npz_payload(self.best_val_path, to_jax=to_jax)
        payload["loaded_from"] = str(self.best_val_path)
        if restore_rng:
            payload["restored_jax_rng_key"] = restore_rng_state(
                payload.get("rng_state"), as_jax_key=to_jax
            )
        return payload


# ---------------------------------------------------------------------------
# Self-Contained Crash-Recovery & Bit-Exact Verification Suite
# ---------------------------------------------------------------------------


def run_self_tests() -> Dict[str, Any]:
    """Simulate Colab disconnect + corrupted latest.npz and verify bit-exact recovery."""
    with tempfile.TemporaryDirectory(prefix="apex_ckpt_test_") as tmp_dir:
        ckpt_dir = Path(tmp_dir) / "drive_ckpt"
        # Disable hardlink so corrupting latest.npz does not mutate ckpt_slot_1.npz inode
        # (matches Google Drive FUSE behavior where hardlinks fall back to copies!).
        mgr = AtomicTpuDriveCheckpointer(
            ckpt_dir,
            save_interval_sec=420.0,
            ring_slots=3,
            prefer_hardlink_latest=False,
        )

        # Seed all 3 RNG streams deterministically
        random.seed(1337)
        np.random.seed(1337)
        gen = np.random.default_rng(1337)
        jax_key_step10 = np.asarray([101, 202], dtype=np.uint32)

        w_step10 = {
            "layers.0.mlp.gate_proj.weight": gen.standard_normal((64, 32)).astype(np.float32),
            "layers.1.packed_i2s": gen.integers(0, 256, size=(32, 16), dtype=np.uint8),
        }
        opt_step10 = {
            "step": 10,
            "params": {
                "layers.0.mlp.gate_proj.weight": {
                    "role": "mlp_2d",
                    "m_q": gen.integers(-127, 128, size=(8, 256), dtype=np.int8),
                    "m_scale": gen.random((8, 1)).astype(np.float16),
                    "row_v": gen.random((64, 1)).astype(np.float32),
                }
            },
        }
        cursor_step10 = {"shard_idx": 2, "doc_offset": 1042, "token_offset": 8192}

        mgr.save(
            step=10,
            stage="stage1_graft",
            active_window_idx=0,
            tokens_seen=131_072,
            data_cursor=cursor_step10,
            weights=w_step10,
            optimizer_state=opt_step10,
            val_loss=2.45,
            wall_time_sec=420.5,
            config={"arch": "pfrt_apex_v2", "hidden_size": 256},
            stage_meta={"mode": "express"},
            np_generator=gen,
            jax_rng_key=jax_key_step10,
            metrics_row={"step": 10, "loss": 2.45},
        )

        # Advance state to step 20 (slot 1)
        w_step20 = {
            "layers.0.mlp.gate_proj.weight": (w_step10["layers.0.mlp.gate_proj.weight"] * 0.99).astype(np.float32),
            "layers.1.packed_i2s": w_step10["layers.1.packed_i2s"].copy(),
        }
        opt_step20 = {
            "step": 20,
            "params": {
                "layers.0.mlp.gate_proj.weight": {
                    "role": "mlp_2d",
                    "m_q": gen.integers(-127, 128, size=(8, 256), dtype=np.int8),
                    "m_scale": gen.random((8, 1)).astype(np.float16),
                    "row_v": gen.random((64, 1)).astype(np.float32),
                }
            },
        }
        cursor_step20 = {"shard_idx": 2, "doc_offset": 2088, "token_offset": 16384}
        jax_key_step20 = np.asarray([303, 404], dtype=np.uint32)

        mgr.save(
            step=20,
            stage="stage1_graft",
            active_window_idx=1,
            tokens_seen=262_144,
            data_cursor=cursor_step20,
            weights=w_step20,
            optimizer_state=opt_step20,
            val_loss=2.12,
            wall_time_sec=841.0,
            config={"arch": "pfrt_apex_v2", "hidden_size": 256},
            stage_meta={"mode": "express"},
            np_generator=gen,
            jax_rng_key=jax_key_step20,
            metrics_row={"step": 20, "loss": 2.12},
        )

        # Record exact next RNG draws immediately AFTER step 20 save
        expected_py_draws = [random.random() for _ in range(5)]
        expected_np_draws = np.random.rand(5).copy()
        expected_gen_draws = gen.random(5).copy()

        # Verify wall-clock timer behavior (420s)
        assert not mgr.should_save(now_mono=mgr._last_save_mono + 419.0)
        assert mgr.should_save(now_mono=mgr._last_save_mono + 420.1)

        # Scenario A: Simulate hard Colab disconnect leaving an orphaned .tmp + corrupted latest.npz!
        orphan = ckpt_dir / "ckpt_slot_2.npz.tmp.99999"
        orphan.write_bytes(b"TRUNCATED_HALF_WRITE")
        with open(ckpt_dir / "latest.npz", "r+b") as f:
            f.seek(0)
            f.write(b"CORRUPTED_BY_DISCONNECT_12345678")

        # Scramble live RNGs to prove restoration actually overwrites them
        random.seed(99999)
        np.random.seed(99999)
        gen_resumed = np.random.default_rng(99999)

        mgr2 = AtomicTpuDriveCheckpointer(ckpt_dir, prefer_hardlink_latest=False)
        assert not orphan.exists(), "Orphaned .tmp file should have been cleaned on init"

        restored = mgr2.load_latest(restore_rng=True, np_generator=gen_resumed, to_jax=False)
        assert restored is not None, "Failed to recover from corrupted latest.npz!"
        assert restored["loaded_from"].endswith("ckpt_slot_1.npz"), (
            f"Expected fallback to ckpt_slot_1.npz, got {restored['loaded_from']}"
        )
        assert len(restored["recovery_warnings"]) >= 1
        assert restored["step"] == 20
        assert restored["stage"] == "stage1_graft"
        assert restored["active_window_idx"] == 1
        assert restored["tokens_seen"] == 262_144
        assert restored["data_cursor"] == cursor_step20
        assert np.array_equal(
            restored["weights"]["layers.0.mlp.gate_proj.weight"],
            w_step20["layers.0.mlp.gate_proj.weight"],
        )
        assert np.array_equal(
            restored["weights"]["layers.1.packed_i2s"],
            w_step20["layers.1.packed_i2s"],
        )
        assert np.array_equal(
            restored["optimizer_state"]["params"]["layers.0.mlp.gate_proj.weight"]["m_q"],
            opt_step20["params"]["layers.0.mlp.gate_proj.weight"]["m_q"],
        )
        assert np.array_equal(
            restored["optimizer_state"]["params"]["layers.0.mlp.gate_proj.weight"]["m_scale"],
            opt_step20["params"]["layers.0.mlp.gate_proj.weight"]["m_scale"],
        )
        assert np.array_equal(restored["restored_jax_rng_key"], jax_key_step20)

        # Verify bit-exact RNG continuation!
        actual_py_draws = [random.random() for _ in range(5)]
        actual_np_draws = np.random.rand(5)
        actual_gen_draws = gen_resumed.random(5)
        assert actual_py_draws == expected_py_draws, "Python RNG did not restore bit-for-bit!"
        assert np.array_equal(actual_np_draws, expected_np_draws), "NumPy RNG did not restore bit-for-bit!"
        assert np.array_equal(actual_gen_draws, expected_gen_draws), "Generator RNG did not restore bit-for-bit!"

        # Scenario B: ALSO corrupt ckpt_slot_1.npz -> must fall back seamlessly to ckpt_slot_0.npz (step 10)!
        (ckpt_dir / "ckpt_slot_1.npz").write_bytes(b"ALSO_CORRUPTED")
        restored_older = mgr2.load_latest(restore_rng=False)
        assert restored_older is not None
        assert restored_older["loaded_from"].endswith("ckpt_slot_0.npz")
        assert restored_older["step"] == 10
        assert restored_older["active_window_idx"] == 0
        assert np.array_equal(
            restored_older["weights"]["layers.0.mlp.gate_proj.weight"],
            w_step10["layers.0.mlp.gate_proj.weight"],
        )

        # Verify best_val.npz, state.json, metrics.jsonl, and config_backup exist
        best = mgr2.load_best_val()
        assert best is not None and best["step"] == 20
        assert (ckpt_dir / "state.json").exists()
        assert (ckpt_dir / "metrics.jsonl").exists()
        assert len((ckpt_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 2
        assert (ckpt_dir / "config_backup" / "active_config.json").exists()
        assert (ckpt_dir / "config_backup" / "active_stage_meta.json").exists()

        return {
            "scenario_a_fallback_slot": Path(restored["loaded_from"]).name,
            "scenario_a_warnings": len(restored["recovery_warnings"]),
            "scenario_b_fallback_slot": Path(restored_older["loaded_from"]).name,
            "best_val_step": best["step"],
            "rng_bit_exact": True,
            "weights_bit_exact": True,
            "opt_state_bit_exact": True,
            "metrics_lines": 2,
        }


if __name__ == "__main__":
    res = run_self_tests()
    print("[checkpoint_tpu.py] ALL CRASH-RECOVERY TESTS PASSED:")
    for k, v in res.items():
        print(f"  {k}: {v}")
