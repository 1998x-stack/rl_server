# -*- coding: utf-8 -*-
"""本地多进程训练入口：Trainer / Sampler / Checker 与主进程梯度聚合。
"""
import argparse
import time
import queue
import torch.multiprocessing as mp

from rl_server.utils.logging import Log
from rl_server.utils.process import setup_mp, setup_seed, should_exit, setup_signal_handlers
from rl_server.utils.checkpoint import save_model, load_model
from rl_server.core.gradients import accumulate_gradients, average_gradients, is_stale
from rl_server.config.loader import load_config
from rl_server.config.paths import default_config_path
from rl_server.config.schema import validate_config
from rl_server.algorithms import create_net, default_registry, set_context_from_config
from rl_server.plugins import bootstrap_plugins
from rl_server.workers.sampler import SamplerWorker
from rl_server.workers.trainer import TrainerWorker
from rl_server.workers.checker import CheckerWorker
from tensorboardX import SummaryWriter


def parse_args():
    """解析命令行参数。

    Returns:
        ``argparse.Namespace``：含 ``config``、``override``、``env_name``、``prefix``、``version``。
    """
    parser = argparse.ArgumentParser(description='RL Server Training')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')
    parser.add_argument('--override', type=str, default=None,
                        help='Path to override config YAML file')
    parser.add_argument('--env-name', type=str, default=None,
                        help='Override environment name from config')
    parser.add_argument('--prefix', type=str, default='train_main_local',
                        help='Model file prefix')
    parser.add_argument('--version', type=str, default=None,
                        help='Model version to load')
    return parser.parse_args()


def main():
    """加载配置、启动子进程、在主循环中聚合梯度并处理优雅退出。"""
    args = parse_args()

    setup_mp()
    setup_seed()
    setup_signal_handlers()

    config_path = args.config or default_config_path()
    config = load_config(config_path, args.override)
    validate_config(config, mode='local')

    train_log = Log("train_main_local")
    bootstrap_plugins(config, default_registry, train_log)

    env_name = args.env_name or config.get('training', {}).get('env_name', 'DQNGymClassic')
    model_prefix = args.prefix
    model_version = args.version

    train_log.log_info(f"Current training algo_env is {env_name}")

    training_cfg = config.get('training', {})
    queues_cfg = config.get('queues', {})
    num_trainers = training_cfg.get('num_trainers', 1)
    num_samplers = training_cfg.get('num_samplers', 2)
    num_update_grads = training_cfg.get('num_update_grads', 1)
    checkpoint_interval = training_cfg.get('checkpoint_interval', 100)
    max_versions = training_cfg.get('max_versions', 10000)
    max_gradient_staleness = training_cfg.get('max_gradient_staleness', 10)
    enable_checker = training_cfg.get('enable_checker', True)

    grads_queue = mp.Queue(maxsize=queues_cfg.get('len_grads_queue', 1000))
    sample_queue = mp.Queue(maxsize=queues_cfg.get('len_sample_queue', 1000))

    device_str = training_cfg.get('device', 'cpu')
    set_context_from_config(env_name, config)
    train_log.log_info(f"Using device: {device_str}")

    train_net = create_net(env_name)
    if next(train_net.parameters()).device.type == 'cpu':
        train_net.share_memory()
    else:
        train_log.log_info("GPU mode: skipping share_memory (workers sync via load_state_dict)")

    current_train_version = load_model(train_net, f"{model_prefix}_{env_name}", model_version)
    if current_train_version is None:
        train_log.log_info("No existing model data, starting fresh training")
        current_train_version = 0
    else:
        current_train_version = int(current_train_version)
        train_log.log_info(f"Resumed from version {current_train_version}")

    model_dict = mp.Manager().dict()
    model_dict['is_exit'] = False
    model_dict['TRAIN_VERSION'] = current_train_version

    trainers = []
    samplers = []

    for i in range(num_trainers):
        t = TrainerWorker(
            idx=i,
            model_dict=model_dict,
            share_model=train_net,
            sample_queue=sample_queue,
            grads_queue=grads_queue,
            env_name=env_name,
            log=train_log
        )
        trainers.append(t)
        t.run()

    for i in range(num_samplers):
        s = SamplerWorker(
            idx=i,
            model_dict=model_dict,
            share_model=train_net,
            sample_queue=sample_queue,
            env_name=env_name,
            log=train_log
        )
        samplers.append(s)
        s.run()

    train_checker = None
    if enable_checker:
        train_checker = CheckerWorker(
            model_dict=model_dict,
            share_model=train_net,
            env_name=env_name,
            log=train_log
        )
        train_checker.run("_algo_env_mixed")

    train_log.log_info("Started train_main_local")

    # Training metrics writer for TensorBoard
    train_writer = SummaryWriter(comment="train")

    grads_buffer = None
    grads_count = 0

    while True:
        try:
            if should_exit():
                train_log.log_info("Shutting down train_main_local")

                save_model(train_net, f"{model_prefix}_{env_name}", str(current_train_version))
                model_dict['is_exit'] = True

                for s in samplers:
                    s.stop()
                for t in trainers:
                    t.stop()
                if train_checker:
                    train_checker.stop()

                train_writer.close()
                train_log.log_info("Shutdown complete")
                break

            if grads_count >= num_update_grads:
                current_train_version += 1
                train_net.update_state(
                    current_train_version,
                    average_gradients(grads_buffer, grads_count),
                )
                model_dict['TRAIN_VERSION'] = current_train_version

                # Write training metrics to TensorBoard
                metrics = model_dict.get('trainer_metrics', None)
                if metrics is not None and metrics.get('train_version') == current_train_version:
                    for key in ['policy_loss', 'value_loss', 'entropy', 'gradient_norm']:
                        if key in metrics:
                            train_writer.add_scalar(f"train/{key}", metrics[key], current_train_version)
                    train_writer.flush()

                if current_train_version % 10 == 0:
                    train_log.log_info(f"Version {current_train_version}")

                if (checkpoint_interval > 0
                        and current_train_version % checkpoint_interval == 0):
                    save_model(train_net, f"{model_prefix}_{env_name}",
                               str(current_train_version), max_versions=max_versions)
                    train_log.log_info(f"Checkpoint saved at version {current_train_version}")

                grads_count = 0
                grads_buffer = None
            else:
                try:
                    grads_info = grads_queue.get(block=False)
                    grads_item = grads_info['grads']
                    if (
                        is_stale(grads_info.get('grads_version'), current_train_version, max_gradient_staleness)
                        or is_stale(grads_info.get('sample_version'), current_train_version, max_gradient_staleness)
                    ):
                        train_log.warning('Discarding stale gradient payload')
                        continue
                    grads_buffer = accumulate_gradients(grads_buffer, grads_item)
                    grads_count += 1
                except queue.Empty:
                    pass
            if current_train_version > 0 and current_train_version % 10 == 0:
                now = time.time()
                for i in range(num_trainers):
                    hb = model_dict.get(f'trainer_heartbeat_{i}', 0)
                    if now - hb > 30:
                        train_log.log_info(f"Trainer {i} heartbeat stale ({now - hb:.0f}s since last)")
            time.sleep(0.01)
        except Exception:
            train_log.log_exception()

    train_log.log_info("Exit OK")


if __name__ == '__main__':
    main()
