"""Adapters from RedisCache and multiprocessing queues to transport ports."""
import copy
import queue
from dataclasses import dataclass
from typing import Any


class RedisExperienceQueue:
    def __init__(self, cache):
        self.cache = cache

    def put(self, samples, model_version):
        return self.cache.push_exps(samples, model_version)

    def get(self):
        return self.cache.pop_exps()


class RedisGradientQueue:
    def __init__(self, cache):
        self.cache = cache

    def put(self, gradients, learner_version, sample_version):
        return self.cache.push_grads(gradients, learner_version, sample_version)

    def get(self):
        return self.cache.pop_grads()


class RedisModelStore:
    def __init__(self, cache):
        self.cache = cache

    def publish(self, version, model):
        return self.cache.set_train_version_model(version, model)

    def version(self):
        return self.cache.get_train_version()

    def load(self, model):
        return self.cache.get_train_model(model)

    def load_latest(self, model):
        return self.cache.get_train_version_model(model)


class RedisControlStore:
    def __init__(self, cache):
        self.cache = cache

    def request_shutdown(self):
        return self.cache.set_exit_flag(True)

    def clear_shutdown(self):
        return self.cache.set_exit_flag(False)

    def shutdown_requested(self):
        return bool(self.cache.get_exit_flag())


class MultiprocessingExperienceQueue:
    def __init__(self, mp_queue, timeout=0.5):
        self.queue = mp_queue
        self.timeout = timeout

    def put(self, samples, model_version):
        self.queue.put(
            {'exps': samples, 'sample_version': model_version},
            timeout=self.timeout,
        )
        return True

    def get(self):
        try:
            item = self.queue.get(timeout=self.timeout)
            return item['exps'], item['sample_version']
        except queue.Empty:
            return None, None


class MultiprocessingGradientQueue:
    def __init__(self, mp_queue, timeout=0.5):
        self.queue = mp_queue
        self.timeout = timeout

    def put(self, gradients, learner_version, sample_version):
        self.queue.put({
            'grads': gradients,
            'grads_version': learner_version,
            'sample_version': sample_version,
        }, timeout=self.timeout)
        return True

    def get(self):
        try:
            item = self.queue.get(timeout=self.timeout)
            return item['grads'], item['grads_version'], item['sample_version']
        except queue.Empty:
            return None, None, None


class InMemoryModelStore:
    def __init__(self):
        self._version = None
        self._state = None

    def publish(self, version, model):
        self._version = version
        self._state = copy.deepcopy(model.state_dict())
        return True

    def version(self):
        return self._version

    def load(self, model):
        if self._state is None:
            return False
        model.load_state_dict(self._state)
        return True

    def load_latest(self, model):
        return self._version if self.load(model) else None


class InMemoryControlStore:
    def __init__(self):
        self._shutdown = False

    def request_shutdown(self):
        self._shutdown = True
        return True

    def clear_shutdown(self):
        self._shutdown = False
        return True

    def shutdown_requested(self):
        return self._shutdown


@dataclass(frozen=True)
class TransportBundle:
    experiences: Any
    gradients: Any
    models: Any
    control: Any
