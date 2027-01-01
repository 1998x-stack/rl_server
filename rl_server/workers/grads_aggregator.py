# -*- coding: utf-8 -*-
"""梯度聚合服务：从 Redis 拉取梯度、累加并更新模型，再广播到模型 Redis。
"""
import collections
import copy
import os
import uuid

import numpy as np
import time

from rl_server.core.optim import trainable_parameters
from rl_server.core.gradient_contract import (
    gradient_batch_rejection,
    resolve_max_gradient_lag,
)
from rl_server.utils.logging import Log
from rl_server.utils.process import should_exit
from rl_server.utils.checkpoint import save_model, load_model
from rl_server.transport.redis_cache import RedisCache
from rl_server.algorithms import create_net, get_algorithm_revision
from rl_server.utils.resume_state import collect_resume_state


class GradsAggregator:
    """维护一份聚合网络，从 ``grads`` Redis 消费梯度，达到批次数后执行 ``update_state`` 并同步到 ``model`` Redis。"""

    def __init__(
        self,
        env_name: str,
        model_prefix: str,
        grads_redis_config: dict,
        model_redis_config: dict,
        batch_update_count: int = 10,
        max_gradient_lag=0,
        log: Log = None,
    ):
        """初始化聚合器与双 Redis 连接。

        Args:
            env_name: 用于 ``create_net`` 的环境名。
            model_prefix: 保存检查点时的文件名前缀组成部分。
            grads_redis_config: 梯度队列所在 Redis 配置。
            model_redis_config: 模型广播所在 Redis 配置。
            batch_update_count: 累计多少条梯度后执行一次参数更新。
            log: 可选日志；默认新建 ``Log("grads_aggregator")``。
        """
        self.env_name = env_name
        self.model_prefix = model_prefix
        self.batch_update_count = batch_update_count
        if batch_update_count < 1:
            raise ValueError("Invalid gradient aggregation limits")
        self.configured_max_gradient_lag = max_gradient_lag
        # auto：按一个聚合窗口（batch_update_count 条梯度）推导可接受的滞后跨度。
        self.max_gradient_lag = resolve_max_gradient_lag(
            max_gradient_lag, window=batch_update_count
        )
        if self.max_gradient_lag < 0:
            raise ValueError("Invalid gradient aggregation limits")
        self.rejected_gradients = 0
        self.rejected_reasons: collections.Counter = collections.Counter()
        self.log = log or Log("grads_aggregator")

        self.grads_net = create_net(env_name)

        loaded_version = load_model(
            self.grads_net, f"{model_prefix}_{env_name}"
        )
        if loaded_version is None:
            self.log.log_info("No existing model data, starting fresh training")
            self.current_train_version = 0
        else:
            # Legacy checkpoints stored the version as a string; normalize at
            # the boundary so version arithmetic and the gradient contract never
            # compare int with str.
            if isinstance(loaded_version, bool):
                raise ValueError("Invalid checkpoint version type: bool")
            if not isinstance(loaded_version, int):
                try:
                    loaded_version = int(str(loaded_version))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid checkpoint version: {loaded_version!r}") from exc
            self.current_train_version = loaded_version

        self.grads_redis = RedisCache(self.log, grads_redis_config)
        # Never flush shared Redis storage when a worker starts.

        self.model_redis = RedisCache(self.log, model_redis_config)
        # Run isolation is controlled by the configured Redis namespace.

        self.lease_ttl_ms = int(model_redis_config.get('lease_ttl_ms', 30000))
        self.lease_renew_interval = max(0.0, self.lease_ttl_ms / 3000.0)
        self.publisher_owner = f"pid-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.fencing_token = self.model_redis.acquire_publisher_lease(
            self.publisher_owner, self.lease_ttl_ms)
        if self.fencing_token is None:
            raise RuntimeError("Unable to acquire publisher lease")
        self.last_lease_renew = time.time()
        self.last_publish_error = None
        self.heartbeat_interval = max(0.0, float(model_redis_config.get('heartbeat_interval', 30.0)))
        self.stall_timeout = max(0.0, float(model_redis_config.get('stall_timeout', 300.0)))
        self.heartbeat_ttl_seconds = max(1, int(model_redis_config.get(
            'heartbeat_ttl_seconds', max(30, int(self.heartbeat_interval * 3) + 5))))
        self.last_commit_time = time.time()
        self.last_heartbeat_time = 0.0

        self.model_redis.set_exit_flag(False)
        if not self.model_redis.set_train_version_model(
                self.current_train_version, self.grads_net,
                lease_owner=self.publisher_owner, fencing_token=self.fencing_token,
                lease_ttl_ms=self.lease_ttl_ms):
            raise RuntimeError("Unable to publish initial model snapshot")
        self._publish_heartbeat({'updates': 0, 'accepted': 0, 'rejected': 0, 'failed_updates': 0})

    def _heartbeat_payload(self, stats=None):
        stats = stats or {}
        return {
            'owner': getattr(self, 'publisher_owner', None),
            'committed_version': int(getattr(self, 'current_train_version', 0)),
            'updates': int(stats.get('updates', 0)),
            'accepted': int(stats.get('accepted', 0)),
            'rejected': int(stats.get('rejected', 0)),
            'failed_updates': int(stats.get('failed_updates', 0)),
            'last_commit_time': getattr(self, 'last_commit_time', None),
            'timestamp': time.time(),
        }

    def _publish_heartbeat(self, stats=None):
        """Best-effort expiring heartbeat for external liveness/progress monitors."""
        if not hasattr(self.model_redis, 'set_heartbeat'):
            return
        try:
            self.model_redis.set_heartbeat(
                self._heartbeat_payload(stats),
                ttl_seconds=int(getattr(self, 'heartbeat_ttl_seconds', 60)),
                owner=getattr(self, 'publisher_owner', None),
            )
        except Exception:
            self.log.exception("aggregator heartbeat publish failed")

    def _accept_gradients(self, grads, grads_version) -> bool:
        """Reject stale, malformed and non-finite gradients before applying."""
        return self._rejection_reason(grads, grads_version) is None

    def _rejection_reason(self, grads, grads_version) -> str | None:
        """返回拒绝原因（``None`` 表示可接受），便于分项统计与定位。"""
        return gradient_batch_rejection(
            grads, grads_version, trainable_parameters(self.grads_net),
            self.current_train_version, self.max_gradient_lag,
        )

    def _report_progress(self, stats, reasons, started):
        """周期输出聚合进度与拒绝原因分项（限流，避免刷屏）。"""
        elapsed = max(time.time() - started, 1e-6)
        rejected = stats['rejected']
        total = rejected + stats['accepted']
        rate = (100.0 * rejected / total) if total else 0.0
        detail = ",".join(f"{name}={count}" for name, count in reasons.most_common(3))
        message = (
            f"grads progress version={self.current_train_version} updates={stats['updates']} "
            f"accepted={stats['accepted']} rejected={rejected} reject_pct={rate:.1f}% "
            f"reasons=[{detail}] rate={stats['updates'] / elapsed:.2f}upd/s"
        )
        self.log.info_throttled("grads_progress", message, interval=30)
        if rate >= 50.0 and total >= 20:
            self.log.warning_throttled(
                "grads_reject_high",
                f"over half of gradient batches rejected ({rejected}/{total}); "
                f"check max_gradient_lag={self.max_gradient_lag} against worker concurrency",
                interval=60,
            )

    def _shutdown(self, saved_version, stats):
        """一次性关闭：每一步单独兜底，任何失败都不再重入关闭流程。"""
        def _save():
            resume = collect_resume_state(
                self.grads_net, counters=dict(stats),
                replay_policy={
                    'max_gradient_lag': getattr(self, 'max_gradient_lag', 0),
                    'batch_update_count': getattr(self, 'batch_update_count', 1),
                },
            )
            metadata = {'algorithm_revision': get_algorithm_revision(self.env_name)}
            path = save_model(
                self.grads_net, f"{self.model_prefix}_{self.env_name}",
                str(saved_version), metadata=metadata, resume_state=resume)
            if not path:
                raise RuntimeError(
                    f"checkpoint save failed prefix={self.model_prefix}_{self.env_name} "
                    f"version={saved_version}")
            return path

        def _set_exit():
            if not self.model_redis.set_exit_flag(1):
                raise RuntimeError("set_exit_flag failed")

        def _release_lease():
            if (getattr(self, 'publisher_owner', None)
                    and getattr(self, 'fencing_token', None) is not None):
                if not self.model_redis.release_publisher_lease(
                        self.publisher_owner, self.fencing_token):
                    self.log.warning("shutdown release_publisher_lease returned False")

        steps = (
            ("save_model", _save),
            ("set_exit_flag", _set_exit),
            ("release_lease", _release_lease),
            ("close_redis", self._close_redis),
        )
        for name, action in steps:
            try:
                action()
            except Exception:
                self.log.exception(f"shutdown step={name} failed")
        self.log.summary({
            'version': self.current_train_version,
            'updates': stats['updates'],
            'accepted': stats['accepted'],
            'rejected': stats['rejected'],
            'failed_updates': stats.get('failed_updates', 0),
        })

    def _snapshot_training_state(self):
        """Snapshot model weights and cached optimizer state for rollback."""
        state = {k: v.detach().cpu().clone()
                 for k, v in self.grads_net.state_dict().items()}
        opt_states = {}
        cache = getattr(self.grads_net, '_rl_optimizers', None)
        if isinstance(cache, dict):
            for name, entry in cache.items():
                try:
                    fingerprint, optimizer = entry
                    opt_states[name] = (fingerprint, copy.deepcopy(optimizer.state_dict()))
                except Exception:
                    continue
        return state, opt_states

    def _restore_training_state(self, snapshot):
        """Best-effort rollback after a failed update (fail closed on failure)."""
        state, opt_states = snapshot
        try:
            self.grads_net.load_state_dict(state)
        except Exception:
            self.log.exception("restore model state failed")
        cache = getattr(self.grads_net, '_rl_optimizers', None)
        if isinstance(cache, dict):
            for name in list(cache.keys()):
                if name not in opt_states:
                    cache.pop(name, None)
            for name, (fingerprint, state_dict) in opt_states.items():
                entry = cache.get(name)
                if entry is None:
                    continue
                try:
                    stored_fp, optimizer = entry
                    if stored_fp == fingerprint:
                        optimizer.load_state_dict(state_dict)
                except Exception:
                    self.log.exception(f"restore optimizer state failed name={name}")
                    cache.pop(name, None)

    def _parameters_finite(self) -> bool:
        try:
            return all(bool(np.isfinite(p.detach().cpu().numpy()).all())
                       for p in self.grads_net.parameters())
        except Exception:
            return False

    @staticmethod
    def _buffer_finite(grads_buffer) -> bool:
        if grads_buffer is None:
            return False
        for grad in grads_buffer:
            if grad is None:
                return False
            try:
                if not bool(np.isfinite(np.asarray(grad)).all()):
                    return False
            except Exception:
                return False
        return True

    def _close_redis(self):
        """释放两个 Redis 连接（析构登录 INFO，避免关闭阶段刷屏）。"""
        del self.model_redis
        del self.grads_redis

    def _last_receipt(self):
        receipt = getattr(self.grads_redis, 'last_grads_receipt', None)
        return receipt if isinstance(receipt, dict) else None

    def _ack_receipts(self, receipts, mark_processed=False):
        for receipt in receipts:
            try:
                message_id = receipt.get('message_id')
                if mark_processed and message_id:
                    self.grads_redis.mark_processed('grads', message_id)
                self.grads_redis.ack_receipt(receipt)
            except Exception:
                self.log.exception(
                    f"grad receipt ack failed message_id={receipt.get('message_id')}")

    def run(self):
        """主循环：聚合梯度、更新模型、响应 ``should_exit()`` 时保存并设置退出标志。"""
        self.log.log_info(
            f"Starting gradient aggregation server env={self.env_name} "
            f"batch_update_count={self.batch_update_count} "
            f"max_gradient_lag={getattr(self, 'configured_max_gradient_lag', self.max_gradient_lag)}"
            f"(effective={self.max_gradient_lag}) "
            f"start_version={self.current_train_version}"
        )

        grads_buffer = None
        grads_count = 0
        pending_version = None
        stats = {'accepted': 0, 'updates': 0, 'rejected': 0, 'failed_updates': 0}
        reasons = collections.Counter()
        started = time.time()
        shutdown_started = False
        consecutive_failures = 0
        max_failures = max(1, int(getattr(self, 'max_consecutive_failures', 3)))
        pending_receipts = []
        fatal_error = None
        last_commit_time = float(getattr(self, 'last_commit_time', started))
        last_heartbeat_time = float(getattr(self, 'last_heartbeat_time', 0.0))
        heartbeat_interval = float(getattr(self, 'heartbeat_interval', 30.0))
        stall_timeout = float(getattr(self, 'stall_timeout', 300.0))
        last_lease_renew = float(getattr(self, 'last_lease_renew', time.time()))
        lease_renew_interval = float(getattr(
            self, 'lease_renew_interval',
            max(0.0, int(getattr(self, 'lease_ttl_ms', 30000)) / 3000.0)))

        while True:
            try:
                if (getattr(self, 'publisher_owner', None)
                        and getattr(self, 'fencing_token', None) is not None
                        and time.time() - last_lease_renew >= lease_renew_interval):
                    try:
                        renewed = bool(self.model_redis.renew_publisher_lease(
                            self.publisher_owner, self.fencing_token,
                            getattr(self, 'lease_ttl_ms', 30000)))
                    except Exception:
                        self.log.exception("publisher lease renew failed")
                        renewed = False
                    if not renewed:
                        self.log.error(
                            f"publisher lease lost owner={self.publisher_owner} "
                            f"token={self.fencing_token}; failing closed")
                        self._shutdown(self.current_train_version, stats)
                        fatal_error = RuntimeError("publisher lease lost")
                        break
                    last_lease_renew = time.time()

                now = time.time()
                if heartbeat_interval <= 0.0 or now - last_heartbeat_time >= heartbeat_interval:
                    self._publish_heartbeat(stats)
                    last_heartbeat_time = now
                if stall_timeout > 0.0 and now - last_commit_time >= stall_timeout:
                    self.log.error(
                        f"aggregator stalled without committed progress "
                        f"version={self.current_train_version} "
                        f"stall_secs={now - last_commit_time:.3f} "
                        f"timeout={stall_timeout}"
                    )
                    self._shutdown(self.current_train_version, stats)
                    fatal_error = RuntimeError(
                        f"gradient aggregation stalled without committed progress "
                        f"for {now - last_commit_time:.3f}s")
                    break

                if should_exit() and not shutdown_started:
                    shutdown_started = True
                    self.log.log_info(
                        f"shutdown requested version={self.current_train_version} "
                        f"pending={pending_version} accepted={stats['accepted']} "
                        f"rejected={stats['rejected']}"
                    )
                    # Never checkpoint an unpublished pending version as committed.
                    self._shutdown(self.current_train_version, stats)
                    break

                if pending_version is not None:
                    publish_kwargs = {}
                    if (getattr(self, 'publisher_owner', None)
                            and getattr(self, 'fencing_token', None) is not None):
                        publish_kwargs = {
                            'lease_owner': self.publisher_owner,
                            'fencing_token': self.fencing_token,
                            'lease_ttl_ms': getattr(self, 'lease_ttl_ms', 30000),
                        }
                    try:
                        published = self.model_redis.set_train_version_model(
                            pending_version, self.grads_net, **publish_kwargs
                        )
                    except Exception:
                        self.log.exception(f"publish snapshot failed version={pending_version}")
                        published = False
                    if not published and getattr(
                            self.model_redis, 'last_publish_error', None) == 'fenced_out':
                        self.log.error(
                            f"publish rejected by fencing token version={pending_version} "
                            f"owner={getattr(self, 'publisher_owner', None)}")
                        self._shutdown(self.current_train_version, stats)
                        fatal_error = RuntimeError(
                            "publisher lease fencing rejected publication")
                        break
                    if published:
                        self.current_train_version = pending_version
                        pending_version = None
                        grads_buffer = None
                        grads_count = 0
                        stats['updates'] += 1
                        self.last_commit_time = time.time()
                        last_commit_time = self.last_commit_time
                        consecutive_failures = 0
                        self._ack_receipts(pending_receipts, mark_processed=True)
                        pending_receipts = []
                        self._report_progress(stats, reasons, started)
                    else:
                        self.log.info_throttled(
                            "publish_retry",
                            f"retrying model snapshot publication version={pending_version}",
                            interval=5,
                        )
                        time.sleep(1)
                elif grads_count >= self.batch_update_count:
                    next_version = self.current_train_version + 1
                    snapshot = self._snapshot_training_state()
                    try:
                        self.grads_net.update_state(next_version, grads_buffer)
                        if not self._parameters_finite():
                            raise FloatingPointError(
                                "optimizer update produced non-finite parameters")
                    except Exception:
                        self._restore_training_state(snapshot)
                        self.log.exception(
                            f"gradient update failed version={next_version} "
                            f"current_version={self.current_train_version}"
                        )
                        stats['failed_updates'] += 1
                        grads_buffer = None
                        grads_count = 0
                        pending_receipts = []
                        consecutive_failures += 1
                        if consecutive_failures >= max_failures:
                            self.log.error(
                                f"aborting: repeated gradient update failures "
                                f"count={consecutive_failures} version={self.current_train_version}"
                            )
                            self._shutdown(self.current_train_version, stats)
                            fatal_error = RuntimeError(
                                "gradient aggregation aborted after repeated update failures")
                            break
                        continue
                    # Only after a successful finite update does a pending version exist.
                    pending_version = next_version
                    consecutive_failures = 0
                else:
                    grads_item, grads_version, sample_version = self.grads_redis.pop_grads()
                    receipt = self._last_receipt()

                    if grads_item is not None:
                        if receipt is not None:
                            message_id = receipt.get('message_id')
                            try:
                                if message_id and self.grads_redis.is_processed(
                                        'grads', message_id):
                                    self._ack_receipts([receipt])
                                    self.log.info_throttled(
                                        'duplicate_grad_batch',
                                        f"duplicate gradient batch dropped "
                                        f"message_id={message_id}",
                                        interval=30,
                                    )
                                    continue
                            except Exception:
                                self.log.exception("grad dedup check failed")
                        reason = self._rejection_reason(grads_item, grads_version)
                        if reason is not None:
                            stats['rejected'] += 1
                            self.rejected_gradients = stats['rejected']
                            self.rejected_reasons[reason] += 1
                            reasons[reason] += 1
                            if receipt is not None:
                                self._ack_receipts([receipt])
                            self._report_progress(stats, reasons, started)
                            continue
                        if grads_buffer is None:
                            grads_buffer = [np.array(g, copy=True) for g in grads_item]
                            if not self._buffer_finite(grads_buffer):
                                self.log.error(
                                    f"gradient accumulation non-finite; discarding "
                                    f"version={self.current_train_version}"
                                )
                                grads_buffer = None
                                if receipt is not None:
                                    self._ack_receipts([receipt])
                                stats['rejected'] += 1
                                self.rejected_gradients = stats['rejected']
                                self.rejected_reasons['accumulation_overflow'] += 1
                                reasons['accumulation_overflow'] += 1
                                self._report_progress(stats, reasons, started)
                                continue
                        else:
                            with np.errstate(over='ignore', invalid='ignore'):
                                for target_grad, grad in zip(grads_buffer, grads_item):
                                    target_grad += grad
                            if not self._buffer_finite(grads_buffer):
                                self.log.error(
                                    f"gradient accumulation overflow; discarding buffer "
                                    f"version={self.current_train_version}"
                                )
                                grads_buffer = None
                                grads_count = 0
                                self._ack_receipts(pending_receipts)
                                pending_receipts = []
                                stats['rejected'] += 1
                                self.rejected_gradients = stats['rejected']
                                self.rejected_reasons['accumulation_overflow'] += 1
                                reasons['accumulation_overflow'] += 1
                                self._report_progress(stats, reasons, started)
                                continue
                        stats['accepted'] += 1
                        grads_count += 1
                        if receipt is not None:
                            pending_receipts.append(receipt)

            except Exception:
                self.log.exception("gradient aggregation loop")
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.log.error(
                        f"aborting: repeated gradient aggregation loop failures "
                        f"count={consecutive_failures} version={self.current_train_version}"
                    )
                    if not shutdown_started:
                        shutdown_started = True
                        self._shutdown(self.current_train_version, stats)
                    fatal_error = RuntimeError(
                        "gradient aggregation aborted after repeated loop failures")
                    break

        self.log.log_info("Gradient aggregation server exited")
        if fatal_error is not None:
            raise fatal_error
