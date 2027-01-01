# -*- coding: utf-8 -*-
"""Redis 传输层序列化：使用 pickle 与 zlib 压缩减小载荷。"""
import base64
import io
import json
import pickle
import zlib
from typing import Any, List

import numpy as np

# Versioned, strict payload framing for Redis transport.  Arbitrary pickle
# loading is deliberately rejected on decode.
SAFE_MAGIC = b"RLS2"


def serialize(obj: Any) -> bytes:
    """将任意可 pickle 对象序列化为压缩字节串。

    Args:
        obj: 待序列化对象。

    Returns:
        zlib 压缩后的 pickle 字节。
    """
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return zlib.compress(data)


def deserialize(data: bytes) -> Any:
    """解压并反序列化 ``serialize`` 产生的字节串。

    Args:
        data: 压缩后的 pickle 字节。

    Returns:
        原始 Python 对象。

    Raises:
        各类 pickle/zlib 相关异常：数据损坏或格式非法时。
    """
    return pickle.loads(zlib.decompress(data))


def serialize_gradients(grads_list: List[np.ndarray]) -> bytes:
    """将梯度数组列表用 ``np.savez_compressed`` 序列化（比 pickle+zlib 小约 30%）。

    Args:
        grads_list: 梯度 ndarray 列表。

    Returns:
        压缩后的字节串。
    """
    buf = io.BytesIO()
    np.savez_compressed(buf, *grads_list)
    return buf.getvalue()


def deserialize_gradients(data: bytes) -> List[np.ndarray]:
    """反序列化 ``serialize_gradients`` 产生的字节串。

    Args:
        data: ``serialize_gradients`` 的输出。

    Returns:
        ndarray 列表。
    """
    buf = io.BytesIO(data)
    with np.load(buf, allow_pickle=False) as loaded:
        return [loaded[f'arr_{i}'] for i in range(len(loaded.files))]


def _encode_safe(obj: Any) -> Any:
    if obj is None:
        return {"t": "none", "v": None}
    if isinstance(obj, bool):
        return {"t": "bool", "v": obj}
    if isinstance(obj, int):
        return {"t": "int", "v": obj}
    if isinstance(obj, float):
        return {"t": "float", "v": obj}
    if isinstance(obj, str):
        return {"t": "str", "v": obj}
    if isinstance(obj, bytes):
        return {"t": "bytes", "v": base64.b64encode(obj).decode("ascii")}
    if isinstance(obj, np.generic):
        return _encode_safe(obj.item())
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            raise TypeError("object arrays are not allowed in safe payloads")
        contiguous = np.ascontiguousarray(obj)
        return {
            "t": "ndarray",
            "dtype": contiguous.dtype.str,
            "shape": list(contiguous.shape),
            "v": base64.b64encode(contiguous.tobytes()).decode("ascii"),
        }
    if isinstance(obj, (list, tuple)):
        return {"t": "tuple" if isinstance(obj, tuple) else "list",
                "v": [_encode_safe(item) for item in obj]}
    if isinstance(obj, dict):
        items = []
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"unsupported non-str dict key: {type(key).__name__}")
            items.append([key, _encode_safe(value)])
        return {"t": "dict", "v": items}
    raise TypeError(f"unsupported type in safe payload: {type(obj).__name__}")


def _decode_safe(node: Any) -> Any:
    if not isinstance(node, dict) or "t" not in node or "v" not in node:
        raise ValueError("malformed safe payload node")
    tag, value = node["t"], node["v"]
    if tag == "none":
        return None
    if tag in ("bool", "int", "float", "str"):
        if tag == "bool" and not isinstance(value, bool):
            raise ValueError("malformed bool")
        if tag == "int" and (not isinstance(value, int) or isinstance(value, bool)):
            raise ValueError("malformed int")
        if tag == "float" and not isinstance(value, (int, float)):
            raise ValueError("malformed float")
        if tag == "str" and not isinstance(value, str):
            raise ValueError("malformed str")
        return value
    if tag == "bytes":
        return base64.b64decode(value.encode("ascii"), validate=True)
    if tag == "ndarray":
        dtype = np.dtype(node["dtype"])
        if dtype.hasobject:
            raise ValueError("object arrays are not allowed")
        raw = base64.b64decode(value.encode("ascii"), validate=True)
        arr = np.frombuffer(raw, dtype=dtype).reshape(tuple(node["shape"])).copy()
        return arr
    if tag in ("list", "tuple"):
        values = [_decode_safe(item) for item in value]
        return tuple(values) if tag == "tuple" else values
    if tag == "dict":
        result = {}
        for key, item in value:
            if not isinstance(key, str):
                raise ValueError("malformed dict key")
            result[key] = _decode_safe(item)
        return result
    raise ValueError(f"unknown safe payload tag: {tag}")


def safe_dumps(obj: Any) -> bytes:
    """Encode a bounded, versioned, pickle-free payload (zlib compressed)."""
    frame = SAFE_MAGIC + json.dumps(
        _encode_safe(obj), separators=(",", ":"), allow_nan=True
    ).encode("utf-8")
    return zlib.compress(frame)


def safe_loads(payload: bytes | bytearray | str) -> Any:
    """Decode ``safe_dumps`` output; reject pickle/unknown payloads."""
    if isinstance(payload, str):
        payload = payload.encode()
    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError("payload must be bytes")
    try:
        frame = zlib.decompress(bytes(payload))
    except Exception as exc:
        raise ValueError(f"payload decompression failed: {exc}") from exc
    if not frame.startswith(SAFE_MAGIC):
        raise ValueError("unsupported or legacy unsafe payload format")
    try:
        node = json.loads(frame[len(SAFE_MAGIC):].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"payload JSON decode failed: {exc}") from exc
    return _decode_safe(node)
