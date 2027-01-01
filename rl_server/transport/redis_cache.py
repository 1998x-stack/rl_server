# -*- coding: utf-8 -*-
"""Redis 封装：分布式训练中的模型版本、经验队列、梯度队列与退出标志。
"""
import io
import re
import uuid
import torch
import redis
import zlib
import torch.nn as nn
from typing import Any, Dict, List, Optional, cast

from rl_server.transport.serialization import (
    deserialize_gradients,
    safe_dumps,
    safe_loads,
    serialize_gradients,
)
from rl_server.utils.logging import Log
import time as _time
import functools


class RedisTransportError(RuntimeError):
    """Transport-level or payload error, distinct from an empty queue."""


class PayloadTooLargeError(ValueError):
    """Message exceeds the configured bounded payload limit."""


DISABLED_OR_DEFAULT_MAX_MESSAGE_BYTES = 32 * 1024 * 1024
WATCH_MAX_RETRIES = 8
DEFAULT_VISIBILITY_TIMEOUT = 60.0
OPTIONAL_REDIS_CONFIG_KEYS = (
    'max_message_bytes', 'visibility_timeout', 'pool_size',
    'socket_timeout', 'socket_connect_timeout',
    'lease_ttl_ms', 'heartbeat_interval', 'stall_timeout',
    'heartbeat_ttl_seconds',
)


def build_connection_config(section: Dict, default_db: int = 0) -> Dict:
    """Build RedisCache config from YAML section, preserving optional knobs."""
    section = section or {}
    cfg = {
        'ip': section.get('host', 'localhost'),
        'port': str(section.get('port', 6379)),
        'db': str(section.get('db', default_db)),
        'pw': section.get('password', ''),
        'namespace': section.get('namespace', ''),
    }
    for key in OPTIONAL_REDIS_CONFIG_KEYS:
        if key in section and section[key] is not None:
            cfg[key] = section[key]
    return cfg


def _retry(max_retries=3, base_delay=1.0):
    """为 Redis 写操作生成带指数退避的重试装饰器。

    Args:
        max_retries: 最大尝试次数。
        base_delay: 首次重试前等待的秒数，后续按 ``2**attempt`` 倍增。

    Returns:
        装饰器函数，作用于 ``RedisCache`` 的实例方法。
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    result = func(self, *args, **kwargs)
                    if attempt:
                        # 恢复也要留痕，否则只能从“重试”行去猜服务到底好没好。
                        self.log.log_info(
                            f"Redis write recovered op={func.__name__} after_retries={attempt}"
                        )
                    return result
                except redis.ConnectionError as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        # 重试是预期内降级路径：WARNING + 无栈 + 限流，别每次重试刷一个 traceback。
                        self.log.warning_throttled(
                            f"redis_retry_{func.__name__}_{attempt}",
                            f"Redis connection error op={func.__name__} retrying_in={delay}s "
                            f"attempt={attempt + 1}/{max_retries} error={type(e).__name__}:{e}",
                            interval=10,
                        )
                        _time.sleep(delay)
                        try:
                            self.conn.ping()
                        except Exception:
                            self._reconnect()
                    else:
                        # Must log inside the active except block so traceback/type are preserved.
                        self.log.exception(
                            f"Redis write failed op={func.__name__} attempts={max_retries}")
            raise last_exception
        return wrapper
    return decorator


class RedisCache:
    """训练协调用的 Redis 键空间约定与序列化存取。

    使用严格、带版本的 pickle-free 载荷（``safe_dumps``）；模型快照使用
    ``torch.load(..., weights_only=True)``。消费采用 POP 到 processing list +
    显式 ACK，崩溃后可回收；同时保留稳定 message_id 用于去重与观测。
    """

    version_name = 'version'
    model_name = 'model'
    exps_name = 'exps'
    exit_flag_name = 'exit'

    train_version_name = 'TRAIN_VERSION'
    train_model_name = 'train_model'

    sample_version_name = 'sample_version'
    sample_model_name = 'sample_model'

    grads_name = 'grads'

    def __init__(self, log: Log, redis_config: Dict):
        """连接 Redis 连接池并执行连通性检查。

        Args:
            log: 日志封装。
            redis_config: 需含 ``ip``、``port``、``db``、``pw``，可选
                ``pool_size`` / ``socket_timeout`` / ``socket_connect_timeout`` /
                ``max_message_bytes`` / ``visibility_timeout``。

        Raises:
            ConnectionError: ``ping`` 失败时。
        """
        self.log = log
        self.redis_config = redis_config
        self.namespace = str(redis_config.get('namespace', '')).strip()
        if self.namespace and not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', self.namespace):
            raise ValueError("Invalid Redis run namespace")
        self.max_message_bytes = int(redis_config.get(
            'max_message_bytes', DISABLED_OR_DEFAULT_MAX_MESSAGE_BYTES))
        if self.max_message_bytes < 1024:
            raise ValueError("max_message_bytes must be >= 1024")
        self.visibility_timeout = float(redis_config.get(
            'visibility_timeout', DEFAULT_VISIBILITY_TIMEOUT))
        self.pool = redis.ConnectionPool(
            host=redis_config['ip'],
            port=redis_config['port'],
            db=redis_config['db'],
            password=redis_config['pw'],
            max_connections=int(redis_config.get('pool_size', 10)),
            socket_connect_timeout=float(redis_config.get('socket_connect_timeout', 5)),
            socket_timeout=float(redis_config.get('socket_timeout', 10)),
            health_check_interval=int(redis_config.get('health_check_interval', 30)),
        )
        self.conn = redis.Redis(connection_pool=self.pool)

        if not self.conn.ping():
            self.log.log_info("Redis connect fail, will exit")
            raise ConnectionError("Cannot connect to Redis")

        self._pop_exps_timeouts = 0
        self._pop_grads_timeouts = 0
        self.last_exps_receipt = None
        self.last_grads_receipt = None
        self.last_publish_error: Optional[str] = None

    def _key(self, name: str) -> str:
        """Scope every key to a run; legacy unscoped instances still work."""
        namespace = getattr(self, 'namespace', self.redis_config.get('namespace', ''))
        return f"{namespace}:{name}" if namespace else name

    def _run_id(self) -> str:
        namespace = getattr(self, 'namespace', self.redis_config.get('namespace', ''))
        return str(namespace) if namespace else 'default'

    def _max_payload(self) -> int:
        return int(getattr(self, 'max_message_bytes',
                           self.redis_config.get('max_message_bytes',
                                                 DISABLED_OR_DEFAULT_MAX_MESSAGE_BYTES)))

    def _visibility_timeout(self) -> float:
        return float(getattr(self, 'visibility_timeout',
                             self.redis_config.get('visibility_timeout',
                                                   DEFAULT_VISIBILITY_TIMEOUT)))

    def _safe_llen(self, name: str) -> str:
        """读取队列深度用于诊断日志；失败时返回 ``?`` 而不是抛异常。"""
        try:
            return str(self.conn.llen(self._key(name)))
        except Exception:
            return "?"

    def __del__(self):
        """析构时关闭连接（忽略异常）。"""
        conn = getattr(self, 'conn', None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _reconnect(self):
        """按原配置重建连接池与客户端（保留池大小和 socket 超时配置）。"""
        try:
            self.conn.close()
        except Exception:
            pass
        cfg = self.redis_config
        self.pool = redis.ConnectionPool(
            host=cfg['ip'],
            port=cfg['port'],
            db=cfg['db'],
            password=cfg['pw'],
            max_connections=int(cfg.get('pool_size', 10)),
            socket_connect_timeout=float(cfg.get('socket_connect_timeout', 5)),
            socket_timeout=float(cfg.get('socket_timeout', 10)),
            health_check_interval=int(cfg.get('health_check_interval', 30)),
        )
        self.conn = redis.Redis(connection_pool=self.pool)

    def health_check(self) -> bool:
        """对当前客户端执行 ``PING``。

        Returns:
            成功返回 ``True``，任意异常返回 ``False``。
        """
        try:
            return bool(cast(Any, self.conn.ping()))
        except Exception:
            return False

    def clear_data(self):
        """Remove only known keys in this run; NEVER flush a Redis database."""
        names = (
            self.version_name, self.model_name, self.exps_name,
            self.exit_flag_name, self.train_version_name, self.train_model_name,
            self.sample_version_name, self.sample_model_name, self.grads_name,
            'train_snapshot',
        )
        keys = [self._key(name) for name in names]
        for queue_key in (self._key(self.exps_name), self._key(self.grads_name)):
            keys.extend([queue_key + ':processing', queue_key + ':inflight',
                         queue_key + ':deadletter'])
        return self.conn.delete(*keys)

    def set_heartbeat(self, payload: Dict, ttl_seconds: int = 60, owner: Optional[str] = None) -> bool:
        """Publish an expiring structured heartbeat (safe payload)."""
        key = self._key(f"aggregator_heartbeat:{owner}" if owner else "aggregator_heartbeat")
        try:
            self.conn.set(key, safe_dumps(dict(payload)), ex=max(1, int(ttl_seconds)))
            return True
        except Exception:
            self.log.exception("set_heartbeat failed")
            return False

    def get_heartbeat(self, owner: Optional[str] = None):
        """Read heartbeat payload, or None if missing/expired/corrupt."""
        key = self._key(f"aggregator_heartbeat:{owner}" if owner else "aggregator_heartbeat")
        try:
            raw = cast(Any, self.conn.get(key))
            if raw is None:
                return None
            return safe_loads(raw)
        except Exception:
            self.log.exception("get_heartbeat failed")
            return None

    def set_exit_flag(self, exit_flag: bool):
        """写入全局退出标志，供远程 worker 轮询。"""
        try:
            self.conn.set(self._key(RedisCache.exit_flag_name), int(exit_flag))
            return True
        except Exception:
            self.log.exception("set_exit_flag failed")
            return False

    def get_exit_flag(self):
        """读取退出标志。"""
        try:
            exit_flag = self.conn.get(self._key(RedisCache.exit_flag_name))
            if exit_flag is not None:
                return int(exit_flag)
            return None
        except Exception:
            self.log.exception("get_exit_flag failed")
            return None

    @staticmethod
    def _text(value):
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value

    def acquire_publisher_lease(self, owner_id: str, ttl_ms: int = 30000):
        """Acquire exclusive publisher lease; returns monotonic fencing token."""
        if not isinstance(owner_id, str) or not owner_id:
            raise ValueError("publisher owner_id must be a non-empty string")
        lease_key = self._key('publisher_lease')
        fence_key = self._key('publisher_fencing')
        try:
            acquired = self.conn.set(lease_key, owner_id, nx=True, px=int(ttl_ms))
            if not acquired:
                return None
            return int(cast(Any, self.conn.incr(fence_key)))
        except Exception:
            self.log.exception("acquire_publisher_lease failed")
            raise

    def renew_publisher_lease(self, owner_id: str, token: int, ttl_ms: int = 30000) -> bool:
        lease_key = self._key('publisher_lease')
        fence_key = self._key('publisher_fencing')
        for _ in range(WATCH_MAX_RETRIES):
            try:
                with self.conn.pipeline() as pipe:
                    pipe.watch(lease_key, fence_key)
                    owner = self._text(pipe.get(lease_key))
                    current = cast(Any, pipe.get(fence_key))
                    if owner != owner_id or current is None or int(current) != int(token):
                        pipe.unwatch()
                        return False
                    pipe.multi()
                    pipe.pexpire(lease_key, int(ttl_ms))
                    pipe.execute()
                    return True
            except redis.WatchError:
                continue
            except Exception:
                self.log.exception("renew_publisher_lease failed")
                return False
        return False

    def release_publisher_lease(self, owner_id: str, token: int) -> bool:
        lease_key = self._key('publisher_lease')
        fence_key = self._key('publisher_fencing')
        for _ in range(WATCH_MAX_RETRIES):
            try:
                with self.conn.pipeline() as pipe:
                    pipe.watch(lease_key, fence_key)
                    owner = self._text(pipe.get(lease_key))
                    current = cast(Any, pipe.get(fence_key))
                    if owner != owner_id or current is None or int(current) != int(token):
                        pipe.unwatch()
                        return False
                    pipe.multi()
                    pipe.delete(lease_key)
                    pipe.execute()
                    return True
            except redis.WatchError:
                continue
            except Exception:
                self.log.exception("release_publisher_lease failed")
                return False
        return False

    @_retry()
    def set_train_version_model(self, version: int, model: nn.Module,
                                lease_owner=None, fencing_token=None,
                                lease_ttl_ms=None):
        """Publish model weights and version atomically; fenced when lease given."""
        try:
            snapshot = {
                'version': int(version),
                'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            if fencing_token is not None:
                snapshot['fencing_token'] = int(fencing_token)
                snapshot['publisher'] = lease_owner
            buffer = io.BytesIO()
            torch.save(snapshot, buffer)
            payload = zlib.compress(buffer.getvalue())
            if lease_owner is not None or fencing_token is not None:
                lease_key = self._key('publisher_lease')
                fence_key = self._key('publisher_fencing')
                for _ in range(WATCH_MAX_RETRIES):
                    try:
                        with self.conn.pipeline() as pipe:
                            pipe.watch(lease_key, fence_key)
                            owner = self._text(pipe.get(lease_key))
                            current = cast(Any, pipe.get(fence_key))
                            if (owner != lease_owner or current is None
                                    or int(current) != int(fencing_token)):
                                pipe.unwatch()
                                self.last_publish_error = 'fenced_out'
                                return False
                            pipe.multi()
                            pipe.set(self._key('train_snapshot'), payload)
                            pipe.set(self._key(self.train_model_name), payload)
                            pipe.set(self._key(self.train_version_name), int(version))
                            if lease_ttl_ms is not None:
                                pipe.pexpire(lease_key, int(lease_ttl_ms))
                            pipe.execute()
                        self.last_publish_error = None
                        return True
                    except redis.WatchError:
                        continue
                raise RedisTransportError("publish watch contention retries exhausted")
            with self.conn.pipeline(transaction=True) as pipe:
                pipe.set(self._key('train_snapshot'), payload)
                pipe.set(self._key(self.train_model_name), payload)
                pipe.set(self._key(self.train_version_name), int(version))
                pipe.execute()
            return True
        except redis.ConnectionError:
            raise
        except RedisTransportError:
            raise
        except Exception:
            self.log.exception("set_train_version_model failed")
            return False

    def get_train_version(self):
        """读取当前 Redis 中的训练版本号。"""
        try:
            version = self.conn.get(self._key(RedisCache.train_version_name))
            if version is not None:
                return int(version)
            return None
        except Exception:
            self.log.exception("get_train_version failed")
            return None

    def get_train_snapshot(self, model: nn.Module):
        """Return the version only after securely loading the same snapshot."""
        try:
            payload = cast(Any, self.conn.get(self._key('train_snapshot')))
            if payload is None:
                return None
            raw = payload.encode() if isinstance(payload, str) else payload
            snapshot = torch.load(
                io.BytesIO(zlib.decompress(raw)), map_location='cpu', weights_only=True
            )
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get('version'), int):
                raise ValueError("Invalid model snapshot version")
            state = snapshot.get('state_dict')
            if not isinstance(state, dict):
                raise ValueError("Invalid model snapshot state")
            model.load_state_dict(state, strict=True)
            return snapshot['version']
        except Exception:
            self.log.exception("get_train_snapshot failed")
            return None

    def get_train_model(self, model: nn.Module):
        """Backward-compatible boolean model loader using safe snapshots."""
        return self.get_train_snapshot(model) is not None

    @staticmethod
    def _bounded_push(conn, key: str, payload: bytes, max_queue_size,
                      max_watch_retries: int = WATCH_MAX_RETRIES) -> bool:
        """Push with optional capacity bound and bounded optimistic retries."""
        if max_queue_size is None:
            conn.lpush(key, payload)
            return True
        if max_queue_size < 1:
            raise ValueError('max_queue_size must be positive')
        last_error = None
        for _ in range(max_watch_retries):
            try:
                with conn.pipeline() as pipe:
                    pipe.watch(key)
                    if pipe.llen(key) >= max_queue_size:
                        pipe.unwatch()
                        return False
                    pipe.multi()
                    pipe.lpush(key, payload)
                    pipe.execute()
                    return True
            except redis.WatchError as exc:
                last_error = exc
                continue
        raise RedisTransportError(
            f"bounded push contention retries exhausted after {max_watch_retries}: {last_error}"
        )

    def _encode_envelope(self, kind: str, fields: dict) -> bytes:
        envelope = {
            'schema_version': 2,
            'run_id': self._run_id(),
            'message_id': uuid.uuid4().hex,
            'enqueued_at': _time.time(),
            'kind': kind,
        }
        envelope.update(fields)
        payload = safe_dumps(envelope)
        limit = self._max_payload()
        if len(payload) > limit:
            raise PayloadTooLargeError(
                f"{kind} payload {len(payload)} bytes exceeds limit {limit}")
        return payload

    def _decode_envelope(self, raw: bytes, expected_kind: str) -> dict:
        if len(raw) > self._max_payload():
            raise RedisTransportError("payload exceeds configured maximum size")
        try:
            envelope = safe_loads(raw)
        except Exception as exc:
            raise RedisTransportError(f"unsafe or corrupt {expected_kind} payload: {exc}") from exc
        if not isinstance(envelope, dict):
            raise RedisTransportError(f"{expected_kind} envelope must be a dict")
        if envelope.get('schema_version') != 2:
            raise RedisTransportError("unsupported envelope schema_version")
        if envelope.get('kind') != expected_kind:
            raise RedisTransportError(f"envelope kind mismatch: {envelope.get('kind')}")
        run_id = envelope.get('run_id')
        if run_id != self._run_id():
            raise RedisTransportError(
                f"envelope run_id={run_id!r} != expected run_id={self._run_id()!r}")
        message_id = envelope.get('message_id')
        if not isinstance(message_id, str) or not message_id:
            raise RedisTransportError("missing stable message_id")
        return envelope

    def _reliable_pop(self, queue_name: str, expected_kind: str, timeout: int = 5):
        """Atomically move one message to processing; returns receipt or None."""
        key = self._key(queue_name)
        processing_key = key + ':processing'
        claim_key = key + ':inflight'
        try:
            raw = cast(bytes | str | None,
                       self.conn.brpoplpush(key, processing_key, timeout=timeout))
        except redis.ConnectionError:
            raise
        except Exception as exc:
            self.log.exception(f"pop {queue_name} failed")
            raise RedisTransportError(f"pop {queue_name} failed: {exc}") from exc
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = raw.encode()
        try:
            envelope = self._decode_envelope(raw, expected_kind)
        except Exception:
            # Quarantine corrupt/unsafe payloads instead of repeatedly retrying.
            try:
                self.conn.execute_command("LREM", processing_key, 1, raw)
                self.conn.execute_command("LPUSH", key + ':deadletter', raw)
            except Exception:
                self.log.exception(f"deadletter {queue_name} failed")
            self.log.exception(f"invalid {queue_name} payload quarantined")
            raise
        message_id = envelope['message_id']
        try:
            self.conn.hset(claim_key, message_id, str(_time.time()))
        except Exception:
            self.log.exception(f"record inflight claim failed queue={queue_name}")
        return {
            'queue_name': queue_name,
            'kind': expected_kind,
            'raw': raw,
            'envelope': envelope,
            'message_id': message_id,
            'queue_key': key,
            'processing_key': processing_key,
            'claim_key': claim_key,
        }

    def ack_receipt(self, receipt) -> bool:
        """Acknowledge a message: remove from processing list and clear claim."""
        if not isinstance(receipt, dict):
            return False
        raw = receipt.get('raw')
        try:
            if raw is not None:
                self.conn.lrem(receipt['processing_key'], 0, raw)
            self.conn.hdel(receipt['claim_key'], receipt['message_id'])
            return True
        except Exception:
            self.log.exception(f"ack failed queue={receipt.get('queue_name')} "
                               f"message_id={receipt.get('message_id')}")
            return False

    def nack_receipt(self, receipt) -> bool:
        """Return an unacknowledged message to the pending queue."""
        if not isinstance(receipt, dict):
            return False
        raw = receipt.get('raw')
        try:
            if raw is not None:
                self.conn.lrem(receipt['processing_key'], 0, raw)
                self.conn.lpush(receipt['queue_key'], raw)
            self.conn.hdel(receipt['claim_key'], receipt['message_id'])
            return True
        except Exception:
            self.log.exception(f"nack failed queue={receipt.get('queue_name')}")
            return False

    def ack_exps(self, receipt=None) -> bool:
        receipt = receipt if isinstance(receipt, dict) else self.last_exps_receipt
        ok = self.ack_receipt(receipt)
        if ok and receipt is self.last_exps_receipt:
            self.last_exps_receipt = None
        return ok

    def ack_grads(self, receipt=None) -> bool:
        receipt = receipt if isinstance(receipt, dict) else self.last_grads_receipt
        ok = self.ack_receipt(receipt)
        if ok and receipt is self.last_grads_receipt:
            self.last_grads_receipt = None
        return ok

    def recover_stale(self, queue_name: str, visibility_timeout=None) -> int:
        """Requeue processing-list messages whose claim is older than visibility timeout."""
        timeout = (self._visibility_timeout() if visibility_timeout is None
                   else float(visibility_timeout))
        key = self._key(queue_name)
        processing_key = key + ':processing'
        claim_key = key + ':inflight'
        try:
            items = cast(list, self.conn.lrange(processing_key, 0, -1))
        except Exception as exc:
            self.log.exception(f"recover_stale read failed queue={queue_name}")
            raise RedisTransportError(str(exc)) from exc
        now = _time.time()
        recovered = 0
        for raw in items:
            if isinstance(raw, str):
                raw = raw.encode()
            try:
                envelope = safe_loads(raw)
                message_id = envelope.get('message_id')
            except Exception:
                continue
            try:
                claimed = (cast(bytes | str | None,
                                self.conn.hget(claim_key, message_id))
                           if message_id else None)
            except Exception:
                self.log.exception(f"recover_stale claim read failed queue={queue_name}")
                continue
            claimed_at = float(claimed) if claimed is not None else 0.0
            if now - claimed_at >= timeout:
                try:
                    self.conn.execute_command("LREM", processing_key, 0, raw)
                    self.conn.execute_command("LPUSH", key, raw)
                    if message_id:
                        self.conn.hdel(claim_key, message_id)
                    recovered += 1
                except Exception:
                    self.log.exception(f"recover_stale requeue failed queue={queue_name}")
        if recovered:
            self.log.warning_throttled(
                f"recover_stale_{queue_name}",
                f"recovered {recovered} stale in-flight messages queue={queue_name}",
                interval=30,
            )
        return recovered

    def _seen_key(self, queue_name: str, message_id: str) -> str:
        return self._key(queue_name) + ':seen:' + str(message_id)

    def is_processed(self, queue_name: str, message_id: str) -> bool:
        try:
            return bool(self.conn.exists(self._seen_key(queue_name, message_id)))
        except Exception:
            self.log.exception("is_processed failed")
            return False

    def mark_processed(self, queue_name: str, message_id: str, ttl: int = 86400) -> bool:
        try:
            self.conn.set(self._seen_key(queue_name, message_id), 1, ex=max(1, int(ttl)))
            return True
        except Exception:
            self.log.exception("mark_processed failed")
            return False

    @_retry()
    def push_exps(self, exps: List, sample_version: int, max_queue_size: int | None = None):
        """Push an experience batch with stable identity and bounded capacity."""
        try:
            payload = self._encode_envelope('exps', {
                'exps': exps,
                'sample_version': int(sample_version),
            })
            return self._bounded_push(
                self.conn, self._key(RedisCache.exps_name), payload, max_queue_size)
        except (redis.ConnectionError, PayloadTooLargeError):
            raise
        except Exception:
            self.log.exception("push_exps failed")
            return False

    def pop_exps(self, timeout: int = 5):
        """Blocking reliable pop: moves message to processing, returns payload."""
        try:
            receipt = self._reliable_pop(RedisCache.exps_name, 'exps', timeout=timeout)
        except RedisTransportError:
            raise
        if receipt is None:
            self._pop_exps_timeouts = getattr(self, '_pop_exps_timeouts', 0) + 1
            self.log.info_throttled(
                "pop_exps_timeout",
                f"pop_exps empty timeouts={self._pop_exps_timeouts} "
                f"queue_len={self._safe_llen(RedisCache.exps_name)}",
                interval=60,
            )
            return None, None
        if getattr(self, '_pop_exps_timeouts', 0):
            self.log.log_info(
                f"pop_exps resumed after {self._pop_exps_timeouts} empty polls")
            self._pop_exps_timeouts = 0
        self.last_exps_receipt = receipt
        envelope = receipt['envelope']
        if 'exps' not in envelope or 'sample_version' not in envelope:
            raise RedisTransportError("exps envelope missing required fields")
        if type(envelope['sample_version']) is not int:
            raise RedisTransportError("exps sample_version must be int")
        return envelope['exps'], envelope['sample_version']

    @_retry()
    def push_grads(self, grads: List, grads_version: int, sample_version: int,
                   max_queue_size: int | None = None):
        """Push a gradient batch with retryable ConnectionError and bounded capacity."""
        try:
            if type(grads_version) is not int or type(sample_version) is not int:
                raise RedisTransportError("grads/sample version must be int")
            payload = self._encode_envelope('grads', {
                'grads': serialize_gradients(grads),
                'grads_version': int(grads_version),
                'sample_version': int(sample_version),
            })
            return self._bounded_push(
                self.conn, self._key(RedisCache.grads_name), payload, max_queue_size)
        except (redis.ConnectionError, PayloadTooLargeError, RedisTransportError):
            raise
        except Exception:
            self.log.exception("push_grads failed")
            return False

    def pop_grads(self, timeout: int = 5):
        """Blocking reliable pop for gradients (processing + explicit ACK)."""
        try:
            receipt = self._reliable_pop(RedisCache.grads_name, 'grads', timeout=timeout)
        except RedisTransportError:
            raise
        if receipt is None:
            self._pop_grads_timeouts = getattr(self, '_pop_grads_timeouts', 0) + 1
            self.log.info_throttled(
                "pop_grads_timeout",
                f"pop_grads empty timeouts={self._pop_grads_timeouts} "
                f"queue_len={self._safe_llen(RedisCache.grads_name)}",
                interval=60,
            )
            return None, None, None
        if getattr(self, '_pop_grads_timeouts', 0):
            self.log.log_info(
                f"pop_grads resumed after {self._pop_grads_timeouts} empty polls")
            self._pop_grads_timeouts = 0
        self.last_grads_receipt = receipt
        envelope = receipt['envelope']
        try:
            grads = deserialize_gradients(envelope['grads'])
            grads_version = envelope['grads_version']
            sample_version = envelope['sample_version']
            if type(grads_version) is not int or type(sample_version) is not int:
                raise ValueError("version fields must be int")
        except Exception as exc:
            self.log.exception("pop_grads payload decode failed")
            self.ack_receipt(receipt)
            self.last_grads_receipt = None
            raise RedisTransportError(f"invalid grads payload: {exc}") from exc
        return grads, grads_version, sample_version
