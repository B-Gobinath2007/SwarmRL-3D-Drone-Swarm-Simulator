# SwarmRL — 65-Day Task Roadmap

This single consolidated roadmap tracks the four-part SwarmRL build plan across 65 days.

## Status Legend
- `[x]` Completed / Audited
- `[-]` In Progress
- `[ ]` Planned

---

## Part 1 — Foundation & Simulation (Days 1–18)
- `[x]` **Day 1:** Repository audit, initial requirements, system architecture, and security threat assessment.
- `[x]` **Day 2:** Workspace re-inspection, Git isolation (`B:\Swarm RL`), foundational docs, minimal `src/swarmrl` package scaffold, quality config, and `README.md`.
- `[x]` **Day 3:** Python 3.11 `.venv` creation, `dev` dependency verification, `pip-audit` baseline, and core domain models (`GridPosition`, `DroneState`, `DroneStatus`, `DroneAction`).
- `[x]` **Day 4:** Top-left `(0, 0)` coordinate convention, `GridConfig` with boundary validation (`contains()`), and `ACTION_DELTAS` mapping.
- `[x]` **Day 5:** Simulation design decisions (grid defaults, `ObstacleMap`, sensing radius, collision lifecycle) and PettingZoo/Gymnasium Python 3.11 compatibility verification.
- `[x]` **Day 6:** Install & verify `pettingzoo`, `gymnasium`, `numpy`; implement `SimulationConfig` and minimal `SwarmDisasterEnv` (`ParallelEnv`) skeleton.
- `[x]` **Day 7:** Specialist development roles (`docs/AGENT_REGISTRY.md`), reusable workflow skills (`docs/SKILLS_REGISTRY.md`), and repository instruction hierarchy (`AGENTS.md`).
- `[x]` **Day 8:** Grid movement (`get_action_delta`) and boundary enforcement (stay in place) in `SwarmDisasterEnv.step()`.
- `[x]` **Day 9:** Obstacle blocking (`ObstacleMap`) and deterministic simultaneous drone-to-drone collision resolution (`DroneStatus.COLLIDED`).
- `[x]` **Day 10:** `CoverageTracker` domain model and `SwarmDisasterEnv` exploration coverage mask & percentage tracking.
- `[x]` **Day 11:** Baseline reward module (`src/swarmrl/domain/rewards.py`) and `SwarmDisasterEnv` reward integration (`+1.0` new cell, `-100.0` collision, `0.0` otherwise).
- `[x]` **Day 12:** `5x5` local observation windows (`src/swarmrl/env/observations.py`) and `SwarmDisasterEnv` observation space integration.
- `[x]` **Day 13:** Gymnasium `seeding.np_random` validation and deterministic episode evaluation utilities (`src/swarmrl/evaluation/metrics.py`).
- `[x]` **Day 14:** Seeded `RandomAgentPolicy` (`src/swarmrl/baselines/random_agent.py`) and reproducible single-episode runner (`src/swarmrl/evaluation/random_baseline.py`).
- `[x]` **Day 15:** Multi-episode random-baseline benchmarking and statistical summaries (`src/swarmrl/evaluation/benchmark.py`).
- `[x]` **Day 16:** Property-based and invariant testing across grid, obstacles, movement, collisions, coverage, observations, and lifecycle (`tests/unit/test_simulation_properties.py`).
- `[x]` **Day 17:** Controlled scaling and performance benchmark (`src/swarmrl/evaluation/performance.py`) across 1, 10, 25, and 50 drones.
- `[x]` **Day 18:** Phase 1 review and readiness audit (**GO** for Part 2 / Day 19; `141` tests, `ruff`, `mypy`, `pip check`, and `pip-audit` passing under Python `3.11.9`).

---

## Part 2 — AI & Multi-Agent Training (Days 19–38)
- `[x]` **Day 19:** PyTorch & `safetensors` environment readiness audit, hardware/CUDA check, and Phase 2 CPU-first dependency plan (`CONDITIONAL READY` pending `torch`/`safetensors` installation).
- `[x]` **Day 20:** Isolated `.venv-torch-test` (`Python 3.11.9`) validated with `torch 2.15.0+cpu`, `safetensors 0.8.0`, and `numpy 2.4.6` (tensor/autograd, `safetensors` round-trip, and `pip check` passed; original `.venv` Phase 1 regression `141` tests, `ruff`, `mypy`, and `pip check` passed).
- `[x]` **Day 21:** Verified `torch 2.15.0+cpu` + `safetensors 0.8.0` metadata, documented dependency integration strategy (pending approval for `.venv` & `pyproject.toml`), and verified Phase 1->2 AI simulation contract (**READY**).
- `[x]` **Day 22:** Integrated `torch==2.15.0+cpu` + `safetensors==0.8.0` into `B:\Swarm RL\.venv`, declared `[project.optional-dependencies].rl` in `pyproject.toml`, and verified autograd, `safetensors` round-trip, and `141` Phase 1 regression tests.
- `[x]` **Day 23:** Implemented `DecentralizedActor` (`src/swarmrl/learning/actor.py`) and `CentralizedCritic` (`src/swarmrl/learning/critic.py`) PyTorch `nn.Module` foundations with CPU unit tests.
- `[x]` **Day 24:** Implemented `build_joint_state()` (`src/swarmrl/learning/joint_state.py`) with deterministic slot ordering, validation, and `CentralizedCritic` integration tests.
- `[x]` **Day 25:** Implemented `RolloutStep` and `RolloutBuffer` (`src/swarmrl/learning/rollout_buffer.py`) with strict validation, defensive copying, and `CentralizedCritic` compatibility tests.
- `[x]` **Day 26:** Implemented Generalized Advantage Estimation (`compute_gae()`, `GAEResult` in `src/swarmrl/learning/gae.py`) with distinct termination/truncation masking and hand-computed unit tests.
- `[x]` **Day 27:** Implemented PPO clipped policy objective, MSE value loss, categorical entropy, and combined `PPOLossBreakdown` (`src/swarmrl/learning/ppo.py`) with hand-calculated unit tests.
- `[x]` **Day 28:** Implemented `normalize_advantages()` and `iter_minibatch_indices()` (`src/swarmrl/learning/minibatch.py`) with population std-dev normalization and deterministic minibatch sampling tests.
- `[x]` **Day 29:** Implemented single-minibatch `ppo_update_step()` and `PPOUpdateMetrics` (`src/swarmrl/learning/ppo_update.py`) with gradient clipping and pre-step atomicity checks.
- `[x]` **Day 30:** Implemented `PPOTrainingBatch`, `PPOEpochMetrics`, `PPOTrainingResult`, and `train_ppo_epochs()` (`src/swarmrl/learning/trainer.py`) with sample-weighted metric aggregation and multi-epoch tests.
- `[x]` **Day 31:** Implemented `collect_rollout()` and `RolloutCollectionSummary` (`src/swarmrl/learning/rollout_collector.py`) connecting `SwarmDisasterEnv`, `DecentralizedActor`, `CentralizedCritic`, and `RolloutBuffer` with pre-reset truncation bootstrap support.
- `[x]` **Day 32:** Implemented `prepare_ppo_batch()` (`src/swarmrl/learning/batch_preparation.py`) to validate collected `RolloutStep` records, compute GAE/returns via `compute_gae()`, and produce aligned `PPOTrainingBatch` tensors.
- `[x]` **Day 33:** Implemented safe `safetensors` model checkpointing and restoration (`save_checkpoint()`, `load_checkpoint()` in `src/swarmrl/learning/checkpointing.py`) with atomic temp-file replacement, strict metadata/key/shape/dtype/finiteness validation, and pre-mutation atomicity.
- `[x]` **Day 34:** Implemented `run_training_iteration()` and `PPOTrainingIterationResult` (`src/swarmrl/learning/training_pipeline.py`) orchestrating `collect_rollout()` -> `prepare_ppo_batch()` -> optional `normalize_advantages()` -> `train_ppo_epochs()` -> optional `save_checkpoint()`.
- `[x]` **Day 35:** Implemented YAML experiment configuration (`load_experiment_config()`, `ExperimentConfig`) and experiment runner (`run_experiment()`, `ExperimentRunResult`) (`src/swarmrl/learning/experiment.py`, `configs/baseline_experiment.yaml`) using `yaml.safe_load` and `run_training_iteration()`.
- `[x]` **Day 36:** Implemented deterministic evaluation harness (`evaluate_actor()`, `EpisodeEvaluation`, `EvaluationSummary` in `src/swarmrl/learning/evaluation.py`) using greedy `argmax` logits under `torch.no_grad()` in `eval()` mode with population return std dev and mode restoration.
- `[x]` **Day 37:** Implemented opt-in reward-shaping strategies (`RewardShapingConfig`, `RewardShapedSwarmEnv`, `evaluate_with_reward_shaping()`, `RewardComparisonEntry` in `src/swarmrl/learning/reward_shaping.py`) supporting baseline `"none"`, `"step_penalty"`, and `"potential_coverage"` with YAML/experiment integration and separated base/shaping reward tracking.
- `[x]` **Day 38:** Implemented `benchmark_learning_scaling()` (1, 10, 25, and 50 drones) and `compare_actor_with_random_baseline()` (`src/swarmrl/learning/benchmarking.py`), completing **Part 2 (AI & Multi-Agent Training, Days 19–38)** ready for Phase 2 review.

---

## Part 3 — Backend & Communication (Days 39–50)
- `[x]` **Day 39:** Implemented FastAPI backend foundation (`src/swarmrl/backend/{__init__,app,routes,schemas}.py`) with `create_app()`, `HealthResponse`, `GET /health`, OpenAPI schema, and import-safety tests (`fastapi` in `backend` extra, `httpx` in `dev`).
- `[x]` **Day 40:** Implemented `SimulationController` and `SimulationLifecycleState` (`src/swarmrl/backend/controller.py`) with strict Pydantic request/response schemas and `/simulation/{state,start,pause,resume,reset,step}` routes.
- `[x]` **Day 41:** Hardened backend validation and concurrency safety (`ObstaclePositionSchema` + `ObstacleMap` support in `POST /simulation/start`, empty-body `POST /simulation/reset`, atomic failed-start state preservation, and `threading.RLock` in `SimulationController`).
- `[x]` **Day 42:** Completed Phase 3 controller review and finalization (`SimulationStateResponse.obstacles` deterministic ordering, `MAX_SEED` upper-bound validation, `ENDED` HTTP recovery tests, and `500` uninitialized-controller handling) prior to WebSocket streaming.
- `[x]` **Day 43:** Implemented WebSocket state streaming protocol (`WS /ws/simulation`, `WebSocketConnectionManager`, `SimulationStreamMessage`, `WebSocketCommandRequest`) integrated with `SimulationController` and HTTP lifecycle broadcasts.
- `[x]` **Day 44:** Implemented WebSocket `Origin` allowlist validation (`normalize_origin()`, `validate_allowed_origins()`, `is_websocket_origin_allowed()`, `DEFAULT_ALLOWED_WS_ORIGINS`) in `create_app()` and `WS /ws/simulation`, rejecting wildcards, malformed origins, disallowed origins, and missing origins (by default) with `1008` policy violation before registering connections.
- `[x]` **Day 45:** Implemented atomic per-app WebSocket connection limits (`max_ws_connections`, `DEFAULT_MAX_WS_CONNECTIONS=16`, `WS_1013_TRY_AGAIN_LATER` on capacity exhaustion) and message-size caps (`max_ws_message_bytes`, `DEFAULT_MAX_WS_MESSAGE_BYTES=4096`) in `WebSocketConnectionManager`, `create_app()`, and `WS /ws/simulation`.
- `[x]` **Day 46:** Implemented `PolicyInferenceRunner` (`src/swarmrl/backend/inference.py`) with `safetensors` checkpoint loading, `allowed_checkpoint_dir` path-traversal containment, `torch.no_grad()` deterministic/stochastic action selection, and `/simulation/inference/{status,load,step}` routes broadcasting updates over `WS /ws/simulation`.
- `[x]` **Day 47:** Added end-to-end API, inference, and WebSocket integration tests (`tests/integration/test_api_websocket_integration.py`) and sanitized HTTP 422 checkpoint error responses so host paths are not exposed.
- `[x]` **Day 48:** Added parametrized negative security tests (`tests/integration/test_security_negative.py`) covering hostile HTTP/schema inputs, `../` & outside-root path traversal, corrupt/NaN checkpoints with atomic status preservation, untrusted WebSocket origins, connection limits, and oversized/malformed WebSocket commands.
- `[x]` **Day 49:** Added Day 49 security regression tests (`tests/integration/test_security_regression.py`) verifying exact UTF-8 byte-boundary & multibyte Unicode WebSocket limits, failed-handshake reservation cleanup, and atomic failed-reload isolation, and documented ASGI server frame-limit & no-auth boundaries.
- `[x]` **Day 50:** Completed Phase 3 Backend & Communication review (`295` total tests, `ruff`, `mypy`, and `pip check` passing), verified application-level protections and deployment prerequisites (`T-06` auth, ASGI `--ws-max-size`), completing **Part 3 (Days 39–50)** ready for Part 4 approval.

---

## Part 4 — Frontend & Integration (Days 51–65)
- `[x]` **Day 51:** Established `frontend/` React + TypeScript + Vite + Three.js project scaffold (`package.json`, `package-lock.json`, `tsconfig.*.json`, `vite.config.ts`, `eslint.config.js`, `.env.example`, `src/{config,types,components,visualization}`) with `typecheck`, `lint`, and production `build` passing.
- `[x]` **Day 52:** Implemented typed `SwarmApiClient` (`frontend/src/services/apiClient.ts`) using native `fetch` against `/health`, `/simulation/*`, and `/simulation/inference/*` with runtime response validation, `ApiClientError`, React status/error integration in `App.tsx`/`AppShell.tsx`, and Node unit tests (`frontend/tests/apiClient.test.ts`).
- `[x]` **Day 53:** Implemented typed `SwarmWebSocketClient` (`frontend/src/services/wsClient.ts`) with discriminated union `SimulationStreamMessage`, runtime JSON/schema validation (`validation.ts`), idempotent `connect`/`disconnect`, listener unsubscribe, React StrictMode-safe lifecycle in `App.tsx`, and unit tests (`frontend/tests/wsClient.test.ts`).
- `[x]` **Day 54:** Implemented frontend simulation lifecycle controls (`Start`, `Pause`, `Resume`, `Reset`, WS reconnect) with `getLifecycleControlCapabilities()`, `validateStartFormInput()`, duplicate-action locking, and unit tests (`frontend/tests/lifecycleControls.test.ts`).
- `[x]` **Day 55:** Implemented conservative real-time state reconciliation (`reconcileSimulationState()`, `areSimulationSnapshotsEqual()` in `frontend/src/services/stateSync.ts`), WS-generation guarding for in-flight HTTP refreshes in `App.tsx`, and unit tests (`frontend/tests/stateSync.test.ts`), completing **Days 51–55**.
- `[x]` **Day 56:** Implemented Three.js disaster-zone grid visualization foundation (`frontend/src/visualization/gridGeometry.ts`, `frontend/src/components/GridViewport.tsx`) with top-left `(0, 0)` -> XZ world mapping, rectangular `OrthographicCamera` framing, `ResizeObserver` sizing, WebGL fallback, strict resource disposal, and unit tests (`frontend/tests/gridGeometry.test.ts`).
- `[x]` **Day 57:** Implemented Three.js obstacle visualization (`frontend/src/visualization/obstacleLayer.ts`) using `InstancedMesh` over `SimulationStateResponse.obstacles` + `cellToWorldPosition()`, strict bounds/duplicate/missing validation, incremental scene updates in `GridViewport.tsx`, and unit tests (`frontend/tests/obstacleLayer.test.ts`).
- `[x]` **Day 58:** Exposed deterministic `(y, x)` `explored_cells` from `SwarmDisasterEnv.get_coverage_mask()` in `SimulationStateResponse` (`CellPositionSchema` in `schemas.py`, `controller.py`, `tests/unit/test_backend_explored_cells.py`) and implemented Three.js explored-cell layer (`frontend/src/visualization/exploredCellsLayer.ts`, `GridViewport.tsx`, `frontend/tests/exploredCellsLayer.test.ts`).
- `[x]` **Day 59:** Implemented Three.js 50-drone visualization layer (`frontend/src/visualization/droneLayer.ts`, `GridViewport.tsx`, `AppShell.tsx`, `frontend/tests/droneLayer.test.ts`) using `InstancedMesh` with `cellToWorldPosition()`, strict coordinate/ID/status/capacity (`<= 50`) validation, and incremental scene updates.
- `[x]` **Day 60:** Implemented read-only Telemetry HUD (`frontend/src/services/telemetry.ts`, `frontend/src/components/TelemetryHud.tsx`, `frontend/src/components/AppShell.tsx`, `frontend/src/index.css`, `frontend/tests/telemetry.test.ts`) displaying authoritative lifecycle, step count, grid dimensions, drone counts (`active`/`collided`), backend `coverage_percentage`, and separate WebSocket connection status.
- `[x]` **Day 61:** Added end-to-end integration tests verifying the 50-drone backend HTTP/WebSocket contract (`tests/integration/test_frontend_backend_contract.py`) and the full frontend pipeline (`frontend/tests/endToEndIntegration.test.ts`: `SwarmApiClient` -> `SwarmWebSocketClient` -> `reconcileSimulationState()` -> `deriveTelemetrySummary()` -> Three.js layers).
- `[x]` **Day 62:** Completed performance profiling across simulation (`run_scaling_benchmark()` at 1/10/25/50 drones on `50×50` grid with `100` obstacles), backend HTTP `50`-drone stepping (`TestClient`), and frontend Three.js layer/telemetry construction (`node`); recorded bottlenecks (full `explored_cells` JSON serialization growth and `~4.74 ms` env step latency at 50 drones).
- `[x]` **Day 63:** Completed read-only security review of backend API, WebSocket, checkpoint loader, frontend config/source, and dependencies; documented findings, mitigations, and open deployment blockers (`T-06` auth, `T-07` ASGI `--ws-max-size`, `T-04` `allowed_checkpoint_dir` default, `T-08` rate limits, `T-13`/`T-14`) in `docs/SECURITY_THREAT_MODEL.md`.
- `[x]` **Day 64:** Finalized consolidated documentation (`README.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/TASK_ROADMAP.md`) covering architecture, local setup, HTTP/WS contract, training/evaluation commands, Day 62 benchmarks, open Day 63 security blockers, and Days 60–61 audit confirmation.
- `[ ]` **Day 65:** Release readiness review.
