# Repository Guidelines

## Project Structure & Module Organization

`rl_server/` contains the Python package. Algorithms live under `rl_server/algorithms/` (`dqn`, `ppo`, `sac`, and `td3`) and load through the registry in `algorithms/__init__.py`. Shared abstractions are in `core/`; orchestration is split between `workers/` and CLI modules in `entrypoints/`. Redis communication belongs in `transport/`, with configuration and helpers in `config/` and `utils/`.

Tests are grouped by scope: `tests/unit/` for isolated components, `tests/smoke/` for algorithm/network checks, and `tests/integration/` for pipeline flows. Documentation is in `docs/`, `README.md`, and `TUTORIAL.md`.

## Build, Test, and Development Commands

- `pip install -r requirements-dev.txt` installs runtime and test dependencies.
- `pytest tests/ -v` runs the complete suite with the configured 30-second per-test timeout.
- `pytest tests/unit/ -v` runs the fast unit suite; use `pytest tests/ -k "forward" -v` for focused work.
- `python -m rl_server.entrypoints.train --env-name DQNGymClassic` starts local multiprocess training without Redis.
- `python run_ppo_swimmer.py` performs a quick single-process PPO smoke run (MuJoCo dependencies required).
- `docker compose up --build redis grads sampler` builds and starts the distributed Redis pipeline. Add `--profile monitor` to include the checker.

## Coding Style & Naming Conventions

Target Python 3.10+. Use four-space indentation, concise docstrings, and type hints for public contracts. Follow existing naming: `snake_case` for functions/modules, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for shared constants. Keep algorithm-specific Net/Agent/Calculate classes together and register environment keys lazily. No formatter or linter is configured; match nearby code.

## Testing Guidelines

Pytest discovers `test_*.py` files under `tests/`. Place reusable fixtures in `tests/conftest.py`, avoid real external services in unit tests, and mark service-dependent cases with `@pytest.mark.integration`. Add regression tests for fixes and cover both success and shutdown/error paths when changing multiprocessing or Redis code. There is no enforced coverage percentage.

## Commit & Pull Request Guidelines

Recent history uses short, imperative Conventional Commit subjects such as `feat: add ...`, `fix: restore ...`, and `docs: rewrite ...`; also use scoped categories like `perf:` or `refactor:` when appropriate. Keep commits focused. Pull requests should explain the behavior change, list validation commands, note configuration or dependency changes, and link relevant issues. Include logs or screenshots only when training metrics, TensorBoard output, or UI-facing documentation changes.

## Configuration & Security

Use `rl_server/config/dev.yaml` for local overrides. Supply Redis hosts and passwords through environment variables; never commit credentials, generated checkpoints under `models/`, or runtime logs.
