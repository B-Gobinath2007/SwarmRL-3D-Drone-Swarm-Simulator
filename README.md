# SwarmRL

**SwarmRL** is a multi-agent deep reinforcement learning (MARL) simulator in which up to **50 autonomous drones** coordinate to explore a 2D discrete-grid disaster zone, maximize search coverage, and minimize collisions.

> [!IMPORTANT]
> **Current Project Status (Day 64):** Core simulation (Part 1, Days 1–18), custom PyTorch MAPPO/PPO learning pipeline (Part 2, Days 19–38), FastAPI + WebSocket backend (Part 3, Days 39–50), and React + TypeScript + Vite + Three.js frontend (Part 4, Days 51–64) are implemented and covered by automated unit/integration tests. **Day 65 (release readiness) has not started.** This repository is **not production-ready** for untrusted or public networks while open security prerequisites remain (see [Security & Deployment Prerequisites](#security--deployment-prerequisites)).

---

## Repository Structure

```text
B:\Swarm RL
├── configs/                # Example YAML experiment config (baseline_experiment.yaml)
├── docs/                   # Consolidated architecture, requirements, stack, roadmap, threat model
├── frontend/               # React 19 + TypeScript + Vite 6 + Three.js dashboard
│   ├── src/{components,config,services,types,visualization}/
│   └── tests/              # Node built-in test runner suite (`node --test`)
├── src/swarmrl/
│   ├── domain/             # Grid, obstacle, drone, coverage, reward models
│   ├── env/                # PettingZoo ParallelEnv (`SwarmDisasterEnv`) & observations
│   ├── baselines/          # Random baseline policy
│   ├── evaluation/         # Metrics, benchmark aggregation, scaling profiler
│   ├── learning/           # Actor/critic, GAE, PPO, rollout, trainer, checkpoints, YAML experiments
│   └── backend/            # FastAPI app, SimulationController, PolicyInferenceRunner, WebSockets
└── tests/
    ├── unit/               # Unit tests across simulation, learning, and backend
    └── integration/        # HTTP/WS, security negative/regression, and 50-drone contract tests
```

See [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md), [docs/TECHNOLOGY_STACK.md](docs/TECHNOLOGY_STACK.md), [docs/TASK_ROADMAP.md](docs/TASK_ROADMAP.md), and [docs/SECURITY_THREAT_MODEL.md](docs/SECURITY_THREAT_MODEL.md).

---

## Local Setup (Windows PowerShell)

### Backend & Simulation (Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[rl,experiments,backend,dev]"
```

Optional root environment file:
```powershell
Copy-Item .env.example .env
```

### Frontend (Node.js + npm)

```powershell
Set-Location frontend
npm install
Copy-Item .env.example .env.local
```

Frontend configuration keys from [frontend/.env.example](frontend/.env.example) (no secrets):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Base URL for `SwarmApiClient` HTTP requests |
| `VITE_WS_BASE_URL` | `ws://127.0.0.1:8000` | Base URL for `SwarmWebSocketClient` (`/ws/simulation`) |

### Running Locally

- **Frontend dev server** (configured in `frontend/package.json`):
  ```powershell
  Set-Location frontend
  npm run dev
  ```
- **Backend ASGI server:** *Unverified — no ASGI server (such as `uvicorn`) is installed in `.venv`.* When an ASGI server is installed separately, expose `swarmrl.backend:create_app` as a factory (`--factory`) bound to `127.0.0.1:8000`, set an explicit `allowed_checkpoint_dir`, and configure protocol-level WebSocket limits (e.g., `--ws-max-size 4096`).

---

## Backend HTTP & WebSocket Contract

| Method / Protocol | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, version, `max_drones` (`50`) |
| `GET` | `/simulation/state` | Current `SimulationStateResponse` snapshot |
| `POST` | `/simulation/start` | Initialize simulation (`grid_width`, `grid_height`, `num_drones`, `max_steps`, `seed`, `obstacles`) |
| `POST` | `/simulation/pause` | Pause a `running` simulation |
| `POST` | `/simulation/resume` | Resume a `paused` simulation |
| `POST` | `/simulation/reset` | Reset simulation to initial state (optional `seed`) |
| `POST` | `/simulation/step` | Advance one step with explicit per-agent discrete actions (`0..4`) |
| `GET` | `/simulation/inference/status` | Loaded actor status and architecture metadata |
| `POST` | `/simulation/inference/load` | Safely load a `safetensors` checkpoint (`checkpoint_path`, optional `expected_metadata`) |
| `POST` | `/simulation/inference/step` | Select actions via loaded actor (`deterministic` flag) and step |
| `WS` | `/ws/simulation` | Commands: `{"action": "get_state"}` / `{"action": "ping"}`; server emits `state`, `pong`, or `error` |

`SimulationStateResponse` exposes `lifecycle_state` (`idle`/`running`/`paused`/`ended`), `step_count`, `max_steps`, `grid_width`, `grid_height`, `obstacle_count`, `obstacles`, deterministic `(y, x)` `explored_cells`, `coverage_percentage`, `active_agents`, `drones` (`drone_id`, `x`, `y`, `status` in `active`/`collided`), `last_rewards`, `terminated`, and `truncated`.

---

## Training, Evaluation, Checkpoints & Profiling

- **Config-driven training:** `swarmrl.learning.experiment.run_experiment("configs/baseline_experiment.yaml")` runs `collect_rollout()` → `prepare_ppo_batch()` → optional `normalize_advantages()` → `train_ppo_epochs()` → optional `save_checkpoint()`.
- **Deterministic evaluation:** `swarmrl.learning.evaluation.evaluate_actor(actor, env, num_episodes=..., seed=...)`.
- **Safe checkpoints:** `safetensors`-only via `save_checkpoint()` / `load_checkpoint()` in `src/swarmrl/learning/checkpointing.py`.
- **Simulation scaling benchmark:**
  ```powershell
  .\.venv\Scripts\python.exe -c "import json; from swarmrl.evaluation import run_scaling_benchmark; print(json.dumps([r.to_dict() for r in run_scaling_benchmark()], indent=2))"
  ```

---

## Verification Commands

```powershell
# Python backend, learning, and simulation checks
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\python.exe -m pip check

# Frontend checks (from frontend/)
Set-Location frontend
npm test
npm run typecheck
npm run lint
npm run build
```

*(Note: `pip-audit` is installed in `.venv`, and `npm audit` is available with npm, but online vulnerability database queries have not been executed in the offline environment.)*

---

## Day 62 Performance Benchmarks (Development Baselines)

Measured on Windows / Python `3.11.9` / Node `v24.14.0`. These are **microbenchmarks and in-process baselines, not production SLAs**:

| Drones | Mean Step Time | P95 Step Time | Steps/Second |
| ---: | ---: | ---: | ---: |
| 1 | 0.109 ms | 0.135 ms | 8,420.18 |
| 10 | 0.870 ms | 1.018 ms | 1,085.04 |
| 25 | 2.207 ms | 2.426 ms | 429.74 |
| 50 | 4.740 ms | 5.042 ms | 200.87 |

- **Conditions:** `50×50` grid, `100` obstacles, `3 × 100` steps per drone count via `run_scaling_benchmark()`.
- **Backend in-process `TestClient`:** `50` drones, `50×50` grid, `100` obstacles, `50` steps — `start`: `53.766 ms`; `step`: `9.815 ms` mean / `81.796 ms` max; payload: `16,126` bytes mean / `19,258` bytes final at `846` explored cells. *In-process only, not live Uvicorn network measurements.*
- **Frontend CPU layer construction (`node`, 50 iterations, `50×50` grid):** `createObstacleGroup`: `0.464 ms`; `createExploredCellsGroup`: `0.491 ms`; `createDroneGroup`: `0.320 ms`; `deriveTelemetrySummary`: `0.036 ms`. *Measures CPU geometry/matrix creation and disposal, not browser GPU frame rates.*
- **Memory:** RSS/heap usage was not collected (`memory_measurement: "not_collected"`).

---

## Security & Deployment Prerequisites

> [!CAUTION]
> **Documentation does not remediate security vulnerabilities.** Do not expose SwarmRL to public or untrusted networks until the open blockers in [docs/SECURITY_THREAT_MODEL.md](docs/SECURITY_THREAT_MODEL.md) are implemented and verified.

- **T-06 (High when network-exposed — Open):** HTTP simulation/inference routes and `WS /ws/simulation` have no authentication or authorization.
- **T-07 (Residual Medium — Open):** `max_ws_message_bytes` (`4096`) is checked after `receive_text()` buffers the full frame; deploy behind an ASGI server configured with a protocol-level limit (e.g., `uvicorn --ws-max-size 4096`).
- **T-04 (Residual Medium — Open):** `create_app()` defaults `allowed_checkpoint_dir=None`; explicitly configure it in any non-dev deployment.
- **T-08 (Residual Low–Medium — Open):** No HTTP/WebSocket rate limiting is implemented.
- **T-13 (Low — Open):** Frontend defaults to plaintext `http://127.0.0.1:8000` / `ws://127.0.0.1:8000` and does not enforce `https://`/`wss://` for remote hosts.
- **T-14 (Low — Open):** `step_simulation_with_inference()` acquires `controller._lock` separately across observation read, active-agent read, and `step()` (mitigated by `409`/`422` validation on state drift).
- **Secrets & Git:** Never commit `.env` files, keys, or tokens; verify `git rev-parse --show-toplevel` returns `B:/Swarm RL`.

---

## Known Limitations

- Live browser WebGL rendering and live `uvicorn` WebSocket traffic have not been verified in this environment (tests run in Node `node --test` and FastAPI `TestClient`).
- Pre-existing diagnostics: `src/swarmrl/__init__.py:18: new blank line at EOF.` (`git diff --check`) and `StarletteDeprecationWarning` (`httpx` vs `httpx2`) during `TestClient` runs.
- `pip-audit` / `npm audit` online CVE scans were not executed due to offline execution.
