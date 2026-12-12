# SwarmRL — Reusable Skills Registry

This document defines lightweight, repeatable procedures for SwarmRL development tasks. Every skill inherits the mandatory rules in [AGENTS.md](../AGENTS.md).

---

## Skill 1: Repository Audit & Change-Scope Verification
- **Purpose:** Verify workspace safety, Git isolation, and current task boundaries before any modification.
- **Prerequisites:** Workspace path `B:\Swarm RL` and task assignment.
- **Ordered Steps:**
  1. Confirm working directory is `B:\Swarm RL` and `git rev-parse --show-toplevel` returns `B:/Swarm RL`.
  2. Run `git status --short --branch` to record initial state.
  3. Read [TASK_ROADMAP.md](TASK_ROADMAP.md) and relevant `docs/` files to confirm the task matches the scheduled phase.
  4. Inspect target modules and tests before editing.
- **Checks & Security:** Abort immediately if Git root resolves above `B:\Swarm RL`.
- **Completion Criteria:** Exact scope, existing files, and any roadmap conflicts are identified before edits begin.
- **Failure Handling:** Stop and report any Git-root mismatch, unexpected file state, or scope ambiguity.

## Skill 2: Python Domain-Model Implementation & Validation
- **Purpose:** Implement small, immutable, strictly typed domain models under `src/swarmrl/domain/`.
- **Prerequisites:** Skill 1 complete; requirements confirmed in [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md).
- **Ordered Steps:**
  1. Use Python 3.11 standard-library dataclasses/enums (`frozen=True, slots=True` where appropriate).
  2. Validate types (explicitly rejecting `bool` for `int` fields) and value invariants in `__post_init__`.
  3. Export public symbols cleanly in `__init__.py` without duplicating logic.
  4. Add focused unit tests in `tests/unit/`.
- **Checks & Security:** Run `pytest`, `ruff check .`, and `mypy src` via `.\.venv\Scripts\python.exe`.
- **Completion Criteria:** All unit tests, lint rules, and strict `mypy` checks pass.
- **Failure Handling:** Fix root-cause type or validation errors without weakening tests or type strictness.

## Skill 3: PettingZoo / Gymnasium Environment Implementation & API Testing
- **Purpose:** Build and verify `ParallelEnv` simulation components under `src/swarmrl/env/`.
- **Prerequisites:** Skill 1 complete; `pettingzoo`, `gymnasium`, `numpy` installed in `.venv`.
- **Ordered Steps:**
  1. Validate configuration via `SimulationConfig` (`1 <= num_drones <= 50`).
  2. Maintain `possible_agents`, `agents`, `observation_space(agent)`, `action_space(agent)`, `reset(seed=...)`, `step(actions)`, and `close()`.
  3. Use local `np.random.Generator` seeded in `reset()`; avoid global RNG state.
  4. Run unit tests and `pettingzoo.test.parallel_api_test`.
- **Checks & Security:** Validate action keys/types/bounds; avoid exposing mutable internal state; run Skill 4 checks.
- **Completion Criteria:** Environment tests and `parallel_api_test` pass with zero API violations.
- **Failure Handling:** If `parallel_api_test` requires deferred features, document the exact limitation rather than bypassing checks silently.

## Skill 4: Test, Lint, Type-Check & Dependency Verification
- **Purpose:** Run the standard quality gate using the project's Python 3.11 virtual environment.
- **Prerequisites:** `B:\Swarm RL\.venv` exists and contains project + `dev` dependencies.
- **Ordered Steps:**
  1. Verify interpreter: `.\.venv\Scripts\python.exe --version` (`3.11.x`).
  2. Run `.\.venv\Scripts\python.exe -m pytest -q`.
  3. Run `.\.venv\Scripts\python.exe -m ruff check .`.
  4. Run `.\.venv\Scripts\python.exe -m mypy src`.
  5. Run `.\.venv\Scripts\python.exe -m pip check`.
- **Checks & Security:** Never substitute global Python 3.13 or global `pytest`.
- **Completion Criteria:** All executed commands exit `0` with inspected outputs.
- **Failure Handling:** Report exact failing command, exit code, and output; fix only justified issues within task scope.

## Skill 5: Security Review & Dependency-Risk Assessment
- **Purpose:** Verify changes against [SECURITY_THREAT_MODEL.md](SECURITY_THREAT_MODEL.md).
- **Prerequisites:** Changed files identified; `.venv` available for `pip_audit`.
- **Ordered Steps:**
  1. Check diffs for hardcoded secrets, `.env` exposure, unsafe file paths, unbounded inputs, or unsafe deserialization (`pickle`/`torch.load` without `weights_only=True`).
  2. Verify `.gitignore` continues to exclude `.env*`, `.venv/`, logs, and checkpoints.
  3. Run `.\.venv\Scripts\python.exe -m pip_audit` when dependencies change (requires network access).
- **Checks & Security:** Distinguish confirmed findings from potential risks and audit limitations (e.g., offline environments).
- **Completion Criteria:** Threat controls verified for modified components; no unapproved secrets or vulnerabilities introduced.
- **Failure Handling:** Report exact `pip_audit` CVEs or offline limitations; never claim complete security.

## Skill 6: Documentation Update & Task-Completion Reporting
- **Purpose:** Keep consolidated documentation accurate and deliver an evidence-based stop report.
- **Prerequisites:** Verification checks (Skill 4) complete.
- **Ordered Steps:**
  1. Update only relevant existing docs (`TASK_ROADMAP.md`, `SYSTEM_ARCHITECTURE.md`, `TECHNOLOGY_STACK.md`, etc.).
  2. Confirm no daily Markdown files (`DAY_XX.md`) were created.
  3. Confirm `git status --short --branch` shows no unintended commits, staging, or pushes.
  4. Present concise final report citing only observed outputs and file paths, then stop for approval.
- **Completion Criteria:** Docs match actual implementation state; future days remain unmarked.
- **Failure Handling:** Clearly list any incomplete criteria or unresolved decisions instead of marking tasks done.
