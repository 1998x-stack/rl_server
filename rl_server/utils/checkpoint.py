# -*- coding: utf-8 -*-
"""模型检查点：按前缀与版本查找、加载与保存 PyTorch 状态字典。"""
import os
import time
import glob
import torch
from typing import Optional

from rl_server.utils.logging import Log
from rl_server.utils.resume_state import restore_resume_state
from rl_server.transport.serialization import safe_dumps, safe_loads
from rl_server.core.optim import snapshot_training_state, restore_training_state

CHECKPOINT_FORMAT = "rl_server.checkpoint"
CHECKPOINT_SCHEMA_VERSION = 2


class CheckpointError(RuntimeError):
    """Base checkpoint failure."""


class CheckpointLoadError(CheckpointError):
    """Checkpoint is corrupt, unsupported or illegal."""


class CheckpointCompatibilityError(CheckpointLoadError):
    """Checkpoint metadata is incompatible with the requested resume."""


def _default_model_dir() -> str:
    """模型根目录：``RL_SERVER_MODEL_DIR`` 优先，否则当前工作目录下的 ``models``。"""
    return os.environ.get('RL_SERVER_MODEL_DIR', 'models')

_checkpoint_log: Optional[Log] = None


def _log() -> Log:
    """惰性创建检查点专用日志（只在真正出错/写日志时才建文件）。"""
    global _checkpoint_log
    if _checkpoint_log is None:
        _checkpoint_log = Log('checkpoint')
    return _checkpoint_log


def _normalize_version(version) -> int:
    if isinstance(version, bool):
        raise ValueError("checkpoint version must be an integer, not bool")
    if isinstance(version, int):
        if version < 0:
            raise ValueError("checkpoint version must be non-negative")
        return version
    if isinstance(version, str) and version.strip().isdigit():
        return int(version.strip())
    raise ValueError(f"checkpoint version must be an integer, got {version!r}")


def get_model_state_path(prefix: str, version: Optional[str] = None,
                         base_dir: Optional[str] = None) -> Optional[str]:
    """在指定目录下按前缀（及可选版本）查找最新的 ``.td`` 检查点文件。"""
    base_dir = base_dir or _default_model_dir()
    model_dir = os.path.normpath(os.path.join(base_dir, prefix))
    version_text = str(version) if version is not None else None
    pattern = f"{prefix}_{version_text}_*.td" if version_text else f"{prefix}_*.td"
    candidates = glob.glob(os.path.join(model_dir, pattern))
    if version_text:
        candidates = [
            f for f in candidates
            if os.path.basename(f).startswith(f"{prefix}_{version_text}_")
        ]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime, default=None)


def _read_checkpoint(file_path: str, map_location=None):
    checkpoint = torch.load(file_path, map_location=map_location or 'cpu', weights_only=True)
    if not isinstance(checkpoint, dict):
        raise CheckpointLoadError("Invalid checkpoint format: not a dict")
    if 'state_dict' not in checkpoint or 'version' not in checkpoint:
        raise CheckpointLoadError("Invalid checkpoint format")
    state = checkpoint['state_dict']
    if not isinstance(state, dict):
        raise CheckpointLoadError("Invalid checkpoint state_dict")
    try:
        version = _normalize_version(checkpoint['version'])
    except ValueError as exc:
        raise CheckpointLoadError(str(exc)) from exc
    return checkpoint, state, version


def _validate_shapes(model: torch.nn.Module, state: dict) -> None:
    current = model.state_dict()
    for key, value in state.items():
        if key in current:
            if not isinstance(value, torch.Tensor):
                raise CheckpointLoadError(f"checkpoint value for key={key} is not a tensor")
            if tuple(value.shape) != tuple(current[key].shape):
                raise CheckpointLoadError(
                    f"checkpoint shape mismatch key={key} "
                    f"expected={tuple(current[key].shape)} got={tuple(value.shape)}")


def _apply_state_dict(model: torch.nn.Module, state: dict, file_path: str,
                      checkpoint_version) -> list:
    """Apply validated state dict with rollback; return missing keys."""
    _validate_shapes(model, state)
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        try:
            model.load_state_dict(state)
            missing = []
        except RuntimeError as mismatch:
            # 结构新增参数（例如 SAC 的 log_alpha）时缺键：形状已预校验，
            # 降级为非严格加载并明确记录。
            result = model.load_state_dict(state, strict=False)
            missing = list(getattr(result, 'missing_keys', []) or [])
            unexpected = list(getattr(result, 'unexpected_keys', []) or [])
            _log().warning(
                f"checkpoint loaded partially path={file_path} version={checkpoint_version} "
                f"missing_keys={missing} unexpected_keys={unexpected} "
                f"reason={type(mismatch).__name__}"
            )
        setattr(model, '_checkpoint_missing_keys', missing)
        return missing
    except Exception:
        try:
            model.load_state_dict(backup)
        except Exception:
            _log().error(f"checkpoint rollback failed path={file_path}")
        raise


def load_model(
    model: torch.nn.Module,
    prefix: str,
    version: Optional[str] = None,
    base_dir: Optional[str] = None,
    map_location: Optional[str] = None,
) -> Optional[int]:
    """从磁盘加载权重（weights-only warm load），返回规范整数版本号。"""
    file_path = get_model_state_path(prefix, version, base_dir)
    if not file_path or not os.path.exists(file_path):
        return None
    try:
        checkpoint, state, version_int = _read_checkpoint(file_path, map_location)
        _apply_state_dict(model, state, file_path, checkpoint.get('version'))
        return version_int
    except Exception as e:
        _log().error(f"checkpoint load failed path={file_path} error={type(e).__name__}:{e}")
        return None


def load_model_with_resume(
    model: torch.nn.Module,
    prefix: str,
    version: Optional[str] = None,
    base_dir: Optional[str] = None,
    map_location: Optional[str] = None,
    *,
    expected_revision: Optional[str] = None,
    expected_config_digest: Optional[str] = None,
    expected_source_sha: Optional[str] = None,
    restore_rng: bool = True,
    strict_exact: bool = False,
):
    """Load weights and (if present) exact resume state with compatibility checks.

    Returns ``None`` only when no checkpoint file exists.  Corrupt or
    incompatible checkpoints raise before any live state is modified.
    """
    file_path = get_model_state_path(prefix, version, base_dir)
    if not file_path or not os.path.exists(file_path):
        return None
    _checkpoint_log_ctx = None
    try:
        checkpoint, state, version_int = _read_checkpoint(file_path, map_location)
        metadata = {
            'algorithm_revision': checkpoint.get('algorithm_revision'),
            'config_digest': checkpoint.get('config_digest'),
            'source_sha': checkpoint.get('source_sha'),
            'schema_version': checkpoint.get('schema_version'),
        }
        for label, expected, actual in (
            ('algorithm_revision', expected_revision, metadata['algorithm_revision']),
            ('config_digest', expected_config_digest, metadata['config_digest']),
            ('source_sha', expected_source_sha, metadata['source_sha']),
        ):
            if expected is None:
                continue
            if actual is None:
                if strict_exact:
                    raise CheckpointCompatibilityError(
                        f"exact resume requires checkpoint {label}")
                continue
            if actual != expected:
                raise CheckpointCompatibilityError(
                    f"checkpoint {label} mismatch: expected={expected!r} actual={actual!r}")

        resume_state = None
        blob = checkpoint.get('resume_blob')
        if blob is not None:
            if not isinstance(blob, (bytes, bytearray)):
                raise CheckpointLoadError("checkpoint resume_blob must be bytes")
            try:
                resume_state = safe_loads(bytes(blob))
            except Exception as exc:
                raise CheckpointLoadError(f"invalid resume_blob: {exc}") from exc
            if not isinstance(resume_state, dict):
                raise CheckpointLoadError("resume_blob must decode to a dict")
        elif strict_exact:
            raise CheckpointLoadError("exact resume requested but checkpoint has no resume state")
        elif expected_revision is not None:
            _log().warning(
                f"legacy checkpoint without resume metadata path={file_path} "
                f"version={version_int}; warm-starting weights only")

        _validate_shapes(model, state)
        snapshot = snapshot_training_state(model)
        try:
            _apply_state_dict(model, state, file_path, checkpoint.get('version'))
            if resume_state is not None:
                restore_resume_state(model, resume_state, restore_rng=restore_rng)
        except Exception as exc:
            restore_training_state(model, snapshot)
            if isinstance(exc, CheckpointError):
                raise
            raise CheckpointLoadError(f"resume apply failed: {exc}") from exc

        return {
            'version': version_int,
            'metadata': metadata,
            'resume_state': resume_state,
            'resume_applied': resume_state is not None,
            'path': file_path,
        }
    except CheckpointError:
        raise
    except Exception as e:
        _log().error(f"checkpoint load failed path={file_path} error={type(e).__name__}:{e}")
        raise CheckpointLoadError(f"checkpoint load failed: {e}") from e


def save_model(
    model: torch.nn.Module,
    prefix: str,
    version,
    base_dir: Optional[str] = None,
    max_versions: int = 5,
    *,
    metadata: Optional[dict] = None,
    resume_state: Optional[dict] = None,
) -> Optional[str]:
    """将模型状态原子写入磁盘，可附带完整 resume state 与元数据。"""
    try:
        version_int = _normalize_version(version)
    except ValueError as e:
        _log().error(f"checkpoint save failed prefix={prefix} version={version} error={type(e).__name__}:{e}")
        return None
    base_dir = base_dir or _default_model_dir()
    save_dir = os.path.normpath(os.path.join(base_dir, prefix))
    os.makedirs(save_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d%H%M%S") + f"{time.time_ns() % 1_000_000_000:09d}"
    filename = f"{prefix}_{version_int}_{stamp}.td"
    save_path = os.path.join(save_dir, filename)
    counter = 0
    while os.path.exists(save_path):
        counter += 1
        save_path = os.path.join(save_dir, f"{prefix}_{version_int}_{stamp}_{counter}.td")
    tmp_path = save_path + '.tmp'
    checkpoint = {
        'format': CHECKPOINT_FORMAT,
        'schema_version': CHECKPOINT_SCHEMA_VERSION,
        'state_dict': model.state_dict(),
        'version': version_int,
        'timestamp': time.time(),
    }
    if metadata:
        checkpoint.update({k: metadata[k] for k in
                           ('algorithm_revision', 'config_digest', 'source_sha') if k in metadata})
    try:
        if resume_state is not None:
            checkpoint['resume_blob'] = safe_dumps(resume_state)
        torch.save(checkpoint, tmp_path)
        # Explicit durability before publication.
        with open(tmp_path, 'rb') as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, save_path)
        try:
            dir_fd = os.open(save_dir, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
        if max_versions > 0:
            existing = sorted(
                glob.glob(os.path.join(save_dir, f"{prefix}_*.td")),
                key=os.path.getmtime, reverse=True
            )
            for old_file in existing[max_versions:]:
                try:
                    os.remove(old_file)
                except OSError:
                    pass
        return save_path
    except Exception as e:
        _log().error(
            f"checkpoint save failed prefix={prefix} version={version_int} "
            f"error={type(e).__name__}:{e}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return None
