# SwarmRL — Specialist Roles Registry

> [!NOTE]
> These roles define **development and review perspectives** for human engineers and coding assistants. They are **not** autonomous runtime drone agents, MCP servers, or multi-agent orchestration software.

All roles follow [AGENTS.md](../AGENTS.md) and the four-part plan in [TASK_ROADMAP.md](TASK_ROADMAP.md).

---

## 1. Simulation & Environment Specialist
- **Scope:** `src/swarmrl/domain/`, `src/swarmrl/env/`, grid configuration, `ObstacleMap`, `DroneState`, movement deltas, collision rules, and coverage tracking.
- **Responsibilities:**
  - Preserve the top-left `(0, 0)` coordinate convention and `DroneAction` values.
  - Keep simulation state deterministic (local `np.random.Generator` seeded via `reset(seed=...)`) and independent of PyTorch, FastAPI, or UI code.
- **Key References:** [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md), [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md).

## 2. Reinforcement Learning Specialist
- **Scope:** Gymnasium/PettingZoo space contracts, observation/reward interfaces, and (in Part 2) custom PyTorch MAPPO decentralized actors, centralized critic, GAE buffer, and evaluation.
- **Responsibilities:**
  - Ensure `ParallelEnv` contracts (`observation_space`, `action_space`, `reset`, `step`) remain valid for MARL training.
  - Clearly separate unvalidated reward hypotheses (`+1` / `-100`) from verified benchmarks.
- **Key References:** [TECHNOLOGY_STACK.md](TECHNOLOGY_STACK.md), [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md).

## 3. Testing & Quality Specialist
- **Scope:** `tests/`, `pyproject.toml` tool configs (`pytest`, `ruff`, `mypy`).
- **Responsibilities:**
  - Write focused, deterministic unit tests and `pettingzoo.test.parallel_api_test` checks.
  - Enforce strict typing (`mypy src`), lint/security rules (`ruff check .`), and dependency consistency (`pip check`) via `.\.venv\Scripts\python.exe`.
  - Prevent regression or weakening of existing assertions.

## 4. Security & Reliability Specialist
- **Scope:** Input/config validation, dependency hygiene, secret protection, safe serialization, and future API/WebSocket/frontend hardening.
- **Responsibilities:**
  - Enforce [SECURITY_THREAT_MODEL.md](SECURITY_THREAT_MODEL.md) controls (Git isolation, `pip-audit`, path containment, `weights_only=True` / `safetensors`, WebSocket origin checks, resource bounds `<= 50` drones).
  - Never claim complete security or unverified scan results.

## 5. Architecture & Integration Reviewer
- **Scope:** Cross-module boundaries, dependency direction, documentation consistency, and phase readiness.
- **Responsibilities:**
  - Verify changes match the approved 4-part sequence (Simulation -> AI -> Backend -> Frontend) without premature coupling or scope creep.
  - Ensure `AGENTS.md`, `TASK_ROADMAP.md`, and `docs/` stay synchronized without duplicate or daily files.
