# SwarmRL — Repository Agent Instructions

This file is the authoritative repository-level instruction set for coding and review tasks in **SwarmRL** (`B:\Swarm RL`).

## 1. Instruction Hierarchy

When instructions overlap, follow this precedence order (highest to lowest):

1. **Explicit User Request** for the current approved task.
2. **`AGENTS.md`** (this file — repository workflow, safety, and quality rules).
3. **Authoritative Design Docs:**
   - [docs/PROJECT_REQUIREMENTS.md](docs/PROJECT_REQUIREMENTS.md)
   - [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)
   - [docs/SECURITY_THREAT_MODEL.md](docs/SECURITY_THREAT_MODEL.md)
   - [docs/TECHNOLOGY_STACK.md](docs/TECHNOLOGY_STACK.md)
   - [docs/TASK_ROADMAP.md](docs/TASK_ROADMAP.md)
4. **Role & Skill Guides:** [docs/AGENT_REGISTRY.md](docs/AGENT_REGISTRY.md) and [docs/SKILLS_REGISTRY.md](docs/SKILLS_REGISTRY.md).

> [!NOTE]
> **Tooling Compatibility:** SwarmRL stores instructions and skills in plain, tool-agnostic Markdown (`AGENTS.md` and `docs/`) rather than tool-specific directories. Do not assume any coding agent automatically loads external skill-file formats unless explicitly instructed.

---

## 2. Mandatory Workflow & Safety Rules

1. **Inspect First:** Before editing any file, confirm the working directory is `B:\Swarm RL`, verify `git rev-parse --show-toplevel` returns `B:/Swarm RL`, and check `git status --short --branch`.
2. **One Approved Task at a Time:** Work strictly within the current approved day/task in [docs/TASK_ROADMAP.md](docs/TASK_ROADMAP.md) (4 parts, 65 days). Do not start future days or speculative features.
3. **Preserve Existing Work:** Do not delete or overwrite useful code, tests, or documentation. Avoid broad destructive commands (`rm -rf`, `git reset --hard`, `git clean`).
4. **Python 3.11 Virtual Environment (Windows):**
   - Keep `pyproject.toml` compatible with Python `>=3.11,<3.12`.
   - Run all Python commands via `.\.venv\Scripts\python.exe` (never global Python 3.13 or global `pip`).
5. **Preserve Approved Boundaries:**
   - No MCP servers or unnecessary agent frameworks.
   - No database without a demonstrated requirement.
   - Keep simulation (`src/swarmrl/domain/`, `src/swarmrl/env/`), future MAPPO, future FastAPI/WS, and future React/Three.js strictly decoupled.
6. **Quality & Verification Gate:** After code changes, run and inspect:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -q
   .\.venv\Scripts\python.exe -m ruff check .
   .\.venv\Scripts\python.exe -m mypy src
   .\.venv\Scripts\python.exe -m pip check
   ```
   Never claim a test, lint, type check, or security scan passed unless you executed it after the final edit and observed the output.
7. **Security & Secret Hygiene:** Follow [docs/SECURITY_THREAT_MODEL.md](docs/SECURITY_THREAT_MODEL.md). Never hardcode secrets, API keys, or tokens; never commit `.env`; validate all boundaries and inputs.
8. **Documentation Discipline:** Update existing consolidated docs under `docs/` when decisions or status change. **Never create daily Markdown files** (e.g., `DAY_07.md`).
9. **Git Discipline:** Never run `git add .`, `git commit`, or `git push` without explicit user approval.
10. **Stop & Report:** After completing the approved task and verifying results, stop and wait for explicit user approval before proceeding.
