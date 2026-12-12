# SwarmRL — Project Requirements

## 1. Objective and Scope

**Project Name:** SwarmRL

**Objective:** Build a production-oriented multi-agent deep reinforcement learning (MARL) simulator in which up to **50 autonomous drones** coordinate to explore a disaster zone, maximize search coverage, and minimize collisions.

### Initial Scope
- **Simulation:** 2D discrete-grid disaster zone using PettingZoo (`ParallelEnv`) and Gymnasium spaces.
- **RL Algorithm:** Custom PyTorch Multi-Agent Proximal Policy Optimization (MAPPO) with decentralized actors and a centralized critic.
- **Backend (Phase 3):** FastAPI and WebSockets for simulation lifecycle control and live state streaming.
- **Frontend (Phase 4):** React and Three.js visualization dashboard.
- **Out of Scope (Current):** MCP integrations, persistent databases (unless a demonstrated requirement emerges), and 3D continuous physics.

---

## 2. Functional Requirements

| ID | Requirement | Notes / Status |
|---|---|---|
| FR-1 | Simulate multiple autonomous drones (1 to 50) within a bounded 2D discrete-grid disaster zone. | Hard upper bound of 50 drones enforced by config/API validation. |
| FR-2 | Represent each drone's state (grid position, active/collided lifecycle status), local observation window, and discrete movement actions. | Action space and observation radius to be finalized in Phase 1. |
| FR-3 | Detect drone-to-drone, drone-to-obstacle, and boundary collisions, and enforce simulation boundaries. | Collided drones transition cleanly according to lifecycle rules. |
| FR-4 | Track explored grid cells and compute global search coverage percentage per step and episode. | Supports evaluation of exploration efficiency. |
| FR-5 | Compute per-agent and team reward signals for exploration and collision avoidance. | See Section 4 for initial reward hypotheses. |
| FR-6 | Train and evaluate decentralized actor / centralized critic policies using custom PyTorch MAPPO. | Phase 2 deliverable; not yet implemented. |
| FR-7 | Log and evaluate key metrics: coverage percentage, collision rate, mean episode reward, and training stability. | Reproducible evaluation harness required. |
| FR-8 | Expose FastAPI REST endpoints (start, pause, reset, step, config) and WebSocket state streaming. | Phase 3 deliverable; not yet implemented. |
| FR-9 | Render the grid, obstacles, explored cells, drones, and telemetry in a React + Three.js dashboard. | Phase 4 deliverable; not yet implemented. |

---

## 3. Non-Functional Requirements

- **Reproducibility:** Deterministic seeding via `gymnasium.utils.seeding.np_random` in `SwarmDisasterEnv.reset(seed=...)` (rejecting `bool`/non-`int`/negative seeds), deterministic episode metric aggregation (`EpisodeSummary`), an unlearned `RandomAgentPolicy` reference baseline (`run_random_baseline_episode`), and multi-episode benchmarking (`run_random_baseline_benchmark`) with explicit seed derivation (`base + i`, bounded by `MAX_SEED = 2**63 - 1`).
- **Modularity:** Strict separation of concerns between simulation, RL training/inference, backend API, and frontend UI.
- **Input Validation & Resource Control:** Strict schema validation (Pydantic) on all configs and API inputs; hard caps on drone count (`<= 50`), grid dimensions, and episode length.
- **Error Handling & Logging:** Structured logging with no secret leakage; explicit error handling for invalid configs, missing checkpoints, or malformed requests.
- **Testability:** Unit tests for grid mechanics, collisions, rewards, and config validation; smoke tests for MAPPO rollouts and API contracts.
- **Security:** Isolated Git repository, pinned/audited dependencies, safe checkpoint loading (`safetensors` or `torch.load(..., weights_only=True)`), and WebSocket origin validation.
- **Scalability Path:** Efficient vectorized NumPy/PyTorch state updates to support up to 50 concurrent drones. Performance and latency targets will be established via benchmarking in Phases 1–3 rather than assumed upfront.

---

## 4. Proposed Initial Reward Signals (Hypotheses)

> [!IMPORTANT]
> The following reward values are **initial hypotheses only** and require empirical validation during Phase 1–2 experiments:
> - **Newly explored coordinate:** `+1.0` per previously unexplored cell visited.
> - **Collision penalty:** `-100.0` per drone-to-drone collision participant (Day 11 baseline; boundary and obstacle attempts remain `0.0` and leave the drone in place).
> - **Step / revisit / completion shaping:** To be evaluated if agents stall or exhibit sparse-reward instability.

---

## 5. Simulation Design Decisions (Day 5)

### Confirmed Decisions
- **Coordinate Convention:** Top-left `(0, 0)`, `+x` right, `+y` down; `STAY=(0,0)`, `UP=(0,-1)`, `DOWN=(0,1)`, `LEFT=(-1,0)`, `RIGHT=(1,0)`.
- **Grid Dimensions (`GridConfig`):** Dimensions remain explicitly configurable (`width >= 1`, `height >= 1`) with no hardcoded global constants.
- **Obstacle Representation (`ObstacleMap`):** Static obstacles are represented as an immutable, deduplicated `frozenset[GridPosition]` validated against `GridConfig.contains()`, independent of rendering.
- **Separation of Concerns:** Physical collision detection, invalid movement handling, and reward penalties are kept conceptually separate. Failed moves (boundary or obstacle) leave the drone at its prior valid cell.

### Provisional Proposals (Pending Phase 1–2 Validation)
1. **Default Experiment Grid Size (Provisional):** `20x20` for fast unit/training iteration, scaling up to `50x50` for 50-drone benchmarks. *Trade-off:* smaller grids yield faster episodes and denser feedback; larger grids test long-horizon coordination and sparse rewards.
2. **Drone Sensing Radius (Day 12 Implemented):** Local `5x5` observation window (`radius = 2`, `shape=(5, 5)`, `dtype=int32`), indexed `[row, col]` = `[y + dy, x + dx]` for `dy, dx in -2..+2`. Cell encodings (`CellEncoding`): `OUT_OF_BOUNDS=0`, `EMPTY=1`, `OBSTACLE=2`, `DRONE=3` (other active drone), `COLLIDED_DRONE=4` (other collided drone), `SELF=5` (observing drone at `[2, 2]`). No persistent fog-of-war or inter-drone communication is included.
3. **Collision Lifecycle (Provisional):**
   - **Boundary / Obstacle Attempt:** Drone remains in place; whether it stays `ACTIVE` (penalty only) or transitions to `COLLIDED` is configurable and subject to Phase 1–2 ablation.
   - **Drone-to-Drone Collision (same target cell or entering an occupied cell):** Involved drones transition to `DroneStatus.COLLIDED` and remain in place.
   - **Episode Continuation:** Simulation continues until `max_steps`, 100% explorable coverage, or no `ACTIVE` drones remain.
4. **Reward Scaling & Communication (Unresolved):** Whether `+1` / `-100` requires normalization or step penalties, and whether drones exchange neighbor positions beyond local sensing + centralized critic.

---

## 6. Acceptance Criteria (Project-Level)

- Simulation passes deterministic unit tests for movement, boundary enforcement, collision detection, and coverage tracking up to 50 drones.
- Custom PyTorch MAPPO trains stably and outperforms a random-policy baseline on coverage and collision rate in evaluation.
- FastAPI + WebSocket backend streams valid simulation states under strict input/origin/resource controls.
- React + Three.js dashboard visualizes live or replayed multi-drone episodes end-to-end.
