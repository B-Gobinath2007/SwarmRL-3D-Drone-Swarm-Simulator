# SwarmRL — System Architecture

> [!NOTE]
> This document describes the SwarmRL architecture across Parts 1–4. As of **Day 64**, the simulation environment, custom PyTorch MAPPO/PPO learning pipeline, FastAPI/WebSocket backend, and React + TypeScript + Three.js frontend are implemented (see [TASK_ROADMAP.md](TASK_ROADMAP.md) and [TECHNOLOGY_STACK.md](TECHNOLOGY_STACK.md)); **Day 65 (release readiness) remains pending**.

## 1. Implementation Order

SwarmRL follows a strict four-part build sequence:

1. **Part 1 — Foundation & Simulation (Days 1–18):** Project scaffold, core models, 2D discrete-grid PettingZoo/Gymnasium environment, collision/coverage mechanics, and deterministic tests.
2. **Part 2 — AI & Multi-Agent Training (Days 19–38):** Custom PyTorch MAPPO (decentralized actors + centralized critic), rollout buffer, training/evaluation pipeline, and checkpointing.
3. **Part 3 — Backend & Communication (Days 39–50):** FastAPI REST control plane, WebSocket state streaming, input/origin validation, and inference integration.
4. **Part 4 — Frontend & Integration (Days 51–65):** React + Three.js visualization dashboard, live telemetry, and end-to-end verification.

---

## 2. High-Level Architecture & Data Flow

```
┌─────────────────────────────┐
│  React + Three.js Frontend  │  (Phase 4: 3D/2D grid, drones, coverage, controls)
└──────────────┬──────────────┘
               │ REST (commands) / WebSocket (state stream)
┌──────────────▼──────────────┐
│   FastAPI + WS Backend      │  (Phase 3: Pydantic validation, origin & rate limits)
└──────────────┬──────────────┘
               │ Control & Telemetry
┌──────────────▼──────────────┐
│  Checkpoint & Inference API │  (Phase 2: Safe weight loading, action selection)
└──────────────┬──────────────┘
               │ Actions / Observations
┌──────────────▼──────────────┐       ┌──────────────────────────────┐
│ PettingZoo / Gymnasium Env  │◄─────►│ Custom PyTorch MAPPO Trainer │
│  - Drone State & Actions    │       │  - Decentralized Actors      │
│  - Reward & Coverage Calc   │       │  - Centralized Critic        │
└─────────────────────────────┘       └──────────────────────────────┘
  (Phase 1: Core Simulation)            (Phase 2: Training & Eval)
```

---

## 3. Component Responsibilities & Boundaries

1. **PettingZoo / Gymnasium Simulation (`ParallelEnv`):**
   - `SwarmDisasterEnv` (`src/swarmrl/env/swarm_env.py`) subclasses `ParallelEnv` and accepts `SimulationConfig` (`GridConfig`, `num_drones`, `max_steps`, optional `ObstacleMap`).
   - Day 8–9 implement discrete movement (`get_action_delta`), boundary enforcement, obstacle blocking (stay in place, `ACTIVE`), and simultaneous fixed-point drone-to-drone collision resolution (shared target, head-on swap, and blocked-chain conflicts transition involved drones to `DroneStatus.COLLIDED` in place). Coverage mask, local sensing windows, and rewards remain scheduled for Days 10–14.
   - **Boundary:** Depends only on standard Python, NumPy, Gymnasium, and PettingZoo. Never imports PyTorch, FastAPI, or UI code.
2. **Drone State, Observation, and Action Models:**
   - Pure dataclasses/typed schemas representing drone coordinates (`GridPosition`), grid bounds (`GridConfig`), static obstacles (`ObstacleMap`), active/collided status (`DroneStatus`, `DroneState`), and discrete action mappings (`DroneAction`: `STAY`, `UP`, `DOWN`, `LEFT`, `RIGHT`).
   - **Coordinate & Boundary Convention:** Top-left grid cell is `(0, 0)`, `x` increases right (`+1`), `y` increases down (`+1`). `GridConfig` enforces `width >= 1`, `height >= 1`, and valid bounds `0 <= x < width`, `0 <= y < height`. Action deltas: `STAY=(0, 0)`, `UP=(0, -1)`, `DOWN=(0, 1)`, `LEFT=(-1, 0)`, `RIGHT=(1, 0)`.
   - **Sensing & Collision Separation:** `build_local_observation()` / `build_all_observations()` (`src/swarmrl/env/observations.py`) build deterministic `(5, 5)` `int32` local windows (`radius = 2`) from final resolved state with `OUT_OF_BOUNDS=0`, `EMPTY=1`, `OBSTACLE=2`, `DRONE=3`, `COLLIDED_DRONE=4`, `SELF=5` without copying the full grid. Physical collision resolution, invalid-move clamping, and reward calculation remain separate stages in `ParallelEnv.step()`.
3. **Reward and Coverage Calculations:**
   - `CoverageTracker` (`src/swarmrl/domain/coverage.py`) maintains a `(height, width)` boolean exploration mask over traversable (non-obstacle) cells, updated in `SwarmDisasterEnv` after `reset()` and after simultaneous collision resolution in `step()`. Coverage ratio is `explored_traversable / total_traversable` (`0.0` when `total_traversable == 0`).
   - `RewardConfig` and `compute_step_rewards()` (`src/swarmrl/domain/rewards.py`) compute deterministic per-agent rewards from resolved step outcomes (`+1.0` newly explored traversable cell, `-100.0` drone-to-drone collision participant, `0.0` otherwise as initial baseline values). Starting cells on `reset()` and rejected destinations do not receive exploration rewards.
4. **Custom PyTorch MAPPO Actors and Centralized Critic:**
   - **Decentralized Actors:** Map each drone's local observation to a discrete action distribution (shared or per-agent parameters).
   - **Centralized Critic:** Consumes global state / joint observations during training to estimate state values `V(s)` and reduce non-stationarity.
5. **Training and Evaluation Pipeline:**
   - Manages rollout collection, Generalized Advantage Estimation (GAE), clipped PPO updates, deterministic seeding, metric logging, and evaluation against baselines.
   - Day 13 implements `EpisodeSummary` and `summarize_episode()` (`src/swarmrl/evaluation/metrics.py`) to deterministically aggregate episode length, coverage percentage, cumulative/per-agent rewards, and active/collided drone counts without mutating environment state.
   - Day 14 implements `RandomAgentPolicy` (`src/swarmrl/baselines/random_agent.py`, using an isolated seeded `np.random.Generator` and only `action_space`) and `run_random_baseline_episode()` (`src/swarmrl/evaluation/random_baseline.py`) returning `RandomBaselineResult(environment_seed, policy_seed, summary)` and closing the environment cleanly.
   - Day 15 implements `MetricStats`, `BenchmarkSummary`, `aggregate_metric()`, `summarize_benchmark()`, and `run_random_baseline_benchmark()` (`src/swarmrl/evaluation/benchmark.py`) to execute independent seeded episodes and compute exact `ddof=0` aggregate statistics.
   - Day 17 implements `LatencyStatsMs`, `PerformanceBenchmarkResult`, `benchmark_configuration()`, and `run_scaling_benchmark()` (`src/swarmrl/evaluation/performance.py`) to measure setup, reset, `env.step()` latency (ms, linear p95 for `samples >= 20`), and throughput (`steps_per_second`) across 1, 10, 25, and 50 drones on a shared `50x50` grid (`100` obstacles). Run via:
     ```powershell
     .\.venv\Scripts\python.exe -c "import json; from swarmrl.evaluation import run_scaling_benchmark; print(json.dumps([r.to_dict() for r in run_scaling_benchmark()], indent=2))"
     ```
     *Note:* Timing measurements are machine-dependent development baselines, not universal SLAs.
   - Minimal usage:
     ```python
     from swarmrl.domain import GridConfig
     from swarmrl.env import SimulationConfig
     from swarmrl.evaluation import run_random_baseline_benchmark

     cfg = SimulationConfig(grid=GridConfig(width=10, height=10), num_drones=5, max_steps=50)
     benchmark = run_random_baseline_benchmark(cfg, num_episodes=5, base_env_seed=42)
     ```
6. **Model Checkpoint and Inference Interfaces:**
   - Serializes/deserializes model weights safely (`safetensors` or `torch.load(..., weights_only=True)`) alongside model/env metadata, exposing a stateless `select_actions(observations)` interface.
7. **FastAPI Backend:**
   - Provides REST endpoints for health checks, simulation configuration, and lifecycle control (`start`, `pause`, `reset`, `step`) with strict Pydantic validation.
8. **WebSocket State Streaming:**
   - Streams serialized drone states, explored-cell updates, and episode metrics at a bounded rate to validated client connections.
9. **React and Three.js Visualization:**
   - Renders the disaster grid, obstacles, explored heatmap, drone meshes, and control panels.
10. **Testing and Security Checks:**
    - `pytest` unit/integration suites, `ruff` linting/formatting, `mypy` static type checking, and dependency/security auditing (`pip-audit`, `bandit`).
