---
layout: default
title: Algorithm Factory and Plugins
description: Instance-based factories, lazy built-ins, and external discovery
---

# Algorithm Factory and Plugins

Algorithm construction is split into three responsibilities:

- `AlgorithmSpec` is the immutable Net / Agent / Learner construction contract.
- `AlgorithmRegistry` stores specs or lazy providers and enforces name/API conflicts.
- `AlgorithmFactory` resolves a spec, creates components, checks their types, and applies `AlgorithmContext.device`.

The compatibility functions remain available:

```python
from rl_server.algorithms import create_net, create_agent, create_calculate

net = create_net('DQNGymClassic')
agent = create_agent('DQNGymClassic', net)
learner = create_calculate('DQNGymClassic', net)
```

They delegate to `default_factory`; new application code should inject its own registry and factory to avoid global test or process state.

## Isolated Factory

```python
from rl_server.contracts import AlgorithmContext, AlgorithmSpec
from rl_server.factories import AlgorithmFactory, AlgorithmRegistry

registry = AlgorithmRegistry()
registry.register(AlgorithmSpec(
    name='MyAlgo',
    create_net=lambda ctx: MyNet(),
    create_agent=lambda ctx, net, check: MyAgent(net, check),
    create_learner=lambda ctx, net: MyLearner(net),
))
factory = AlgorithmFactory(registry)
net = factory.create_net('MyAlgo', AlgorithmContext(device='cpu'))
```

Duplicate names are rejected unless an explicit replacement policy is used. API major versions other than `1` are rejected.

## External Plugins

An external package exposes an `AlgorithmSpec` or zero-argument provider:

```toml
[project.entry-points."rl_server.algorithms"]
my_algo = "my_package.plugin:plugin"
```

Imports must not connect services, create environments, or allocate GPU memory. Construction belongs inside the spec callables. Diagnose installed plugins with:

```bash
rl-server-plugins list
rl-server-plugins validate
python -m rl_server.entrypoints.plugins validate --module my_package.plugin
```

`PluginManager` supports allowlists, explicit override policy, failure isolation, and development-module loading. Built-in algorithms remain lazy through the declarative providers in `rl_server/algorithms/builtin.py`.
