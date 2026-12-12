# SwarmRL — Security Threat Model

> [!NOTE]
> This threat model distinguishes **confirmed findings** from the Day 1–2 workspace audit and **potential future risks** that apply as simulation, ML, backend, and frontend components are built. It does not claim vulnerability elimination or security certification.

## 1. Confirmed Findings (Day 1–2)

| ID | Threat | Affected Component | Impact | Mitigation | Verification | Status |
|---|---|---|---|---|---|---|
| T-01 | **Parent-drive Git exposure** (`B:\.git` resolved above `B:\Swarm RL`) | Workspace / Git | Accidental staging or committing of unrelated `B:\` files | Run `git init` inside `B:\Swarm RL` and maintain a strict `.gitignore` | `git rev-parse --show-toplevel` returns `B:/Swarm RL` | **Mitigated on Day 2** (verified isolated repo) |

---

## 2. Potential Future Risks (Design & Implementation Phases)

| ID | Threat | Affected Component | Potential Impact | Likelihood & Rationale | Proposed Mitigation | Verification Method | Status |
|---|---|---|---|---|---|---|---|
| T-02 | **Dependency supply-chain risks** | Python (`pip`) & Node (`npm`) dependencies | Arbitrary code execution or known CVEs via compromised/outdated packages | **Medium** — ML and JS ecosystems have deep transitive trees | Pin dependency versions; separate runtime vs dev deps; run `pip-audit` and `npm audit` | Periodic audit runs and CI dependency checks | Potential |
| T-03 | **Secrets & configuration exposure** | `.env`, config files, logs | Leakage of API keys, tokens, or private paths | **Low–Medium** — no external APIs yet, but misconfiguration is common | Ignore `.env*` in `.gitignore`; provide `.env.example` with placeholders only; redact secrets in logs | Secret-scanning regex / `gitleaks` check | Potential |
| T-04 | **Path traversal** | Checkpoint loader, config loader, API | Reading or overwriting arbitrary host files via `../` paths | **Medium** — if API or CLI accepts user-supplied file paths | Restrict file access to allowlisted base directories; resolve canonical paths and verify containment | Negative unit tests with `../` and absolute path payloads | **Mitigated in backend** (`allowed_checkpoint_dir` containment) |
| T-05 | **Untrusted / malformed API input** | FastAPI REST & WebSocket endpoints | Server crashes, invalid simulation states, or unexpected behavior | **Medium** — external JSON payloads from clients | Enforce strict Pydantic schemas with explicit type and range constraints (e.g., `1 <= drones <= 50`) | FastAPI `TestClient` negative/boundary tests | **Mitigated at API/WS boundary** (`extra="forbid"`, `strict=True`) |
| T-06 | **Missing authentication & authorization** | FastAPI & WebSocket server | Unauthorized clients starting, stopping, or altering simulations | **Low (localhost) / High (if networked)** | Bind to `127.0.0.1` by default; require token/bearer auth before any non-local deployment | Config inspection and unauthorized-access tests | **Open** (no auth implemented; localhost-only) |
| T-07 | **WebSocket origin & connection abuse** | WebSocket broadcaster | Cross-Site WebSocket Hijacking (CSWSH) or connection exhaustion | **Medium** — browsers automatically attach `Origin` headers | Enforce an explicit `Origin` allowlist; cap maximum concurrent WebSocket connections and message sizes | WebSocket handshake tests with disallowed `Origin` | **Mitigated at app layer** (server `--ws-max-size` still needed in prod) |
| T-08 | **Resource exhaustion / DoS** | Simulation, MAPPO trainer, API | CPU, RAM, or GPU exhaustion from oversized grids, `>50` drones, or unbounded training | **Medium–High** — 50-agent MARL is compute-intensive | Enforce hard upper bounds on drone count (`50`), grid size, episode steps, and API request rates | Boundary tests exceeding configured caps | Potential |
| T-09 | **Unsafe checkpoint deserialization** | Model checkpoint loader (`PyTorch`) | Remote code execution via `pickle` payloads in `torch.load` | **High** — `torch.load` without `weights_only=True` executes arbitrary pickle opcodes | Prefer `safetensors` or mandate `torch.load(..., weights_only=True)` | Static analysis (`bandit`) and unit tests | **Mitigated** (`safetensors` only) |
| T-10 | **Sensitive logging** | Backend, trainer, error handlers | Exposure of internal stack traces, host paths, or credentials in logs | **Low–Medium** | Use structured logging; suppress raw tracebacks in production responses; never log env secrets | Log output review in integration tests | **Mitigated in API responses** (sanitized 404/422) |
| T-11 | **Frontend XSS & unsafe rendering** | React + Three.js dashboard | Script execution in user browser if untrusted strings render as HTML | **Low** — primary telemetry is numeric, unless user labels are added | Rely on React JSX escaping; forbid `dangerouslySetInnerHTML`; configure Content-Security-Policy (CSP) | ESLint security rules and UI review | Potential |
| T-12 | **CI/CD permissions & token exposure** | GitHub Actions workflows | Unauthorized repository writes or secret exfiltration | **Low (no CI workflows yet)** | Set `permissions: read-all` by default; pin third-party actions by commit SHA; minimize secrets | Workflow YAML review | Potential |

---

## 3. Day 63 Security Review Findings (Read-Only Audit)

- **Audit Scope:** `src/swarmrl/backend/{app,routes,websocket,inference,controller,schemas}.py`, `frontend/src/config/env.ts`, `frontend/src/**/*.{ts,tsx}`, `pyproject.toml`, `frontend/package.json`, and existing security/integration suites (`tests/integration/test_security_{negative,regression}.py`, `tests/integration/test_api_websocket_integration.py`, `tests/integration/test_frontend_backend_contract.py`).
- **Source Checks:** Regex scan of `frontend/src/**/*.{ts,tsx}` found no `dangerouslySetInnerHTML`, `eval(`, `new Function`, or hardcoded secrets/tokens/API keys (only `container.innerHTML = ""` in `GridViewport.tsx:102` to clear the Three.js mount node).
- **Network Limitation:** `pip-audit` (`2.10.1`) is installed in `.venv` but was not run against external vulnerability databases (offline/no external network access); `npm audit` was likewise not run online.

| ID | Severity | Likelihood | Finding & Evidence | Existing Mitigation & Limitation | Recommended Remediation | Status |
|---|---|---|---|---|---|---|
| T-06 | **High (if networked)** | High (remote) / Low (localhost) | All HTTP endpoints (`/simulation/*`, `/simulation/inference/*`) and `WS /ws/simulation` lack authentication/authorization (`routes.py`). | Localhost defaults and WS `Origin` validation do **not** authenticate callers. | Add token/bearer auth (e.g., OAuth2/JWT or API key middleware) and WS auth before any non-local deployment. | **Open — Deployment Blocker** |
| T-07 (residual) | **Medium** | Medium | `max_ws_message_bytes` (`4096`) is checked in `routes.py:384-385` **after** `await websocket.receive_text()` buffers the full frame; no ASGI server (`uvicorn`) is installed in `.venv`. | Application-layer size cap and atomic `max_ws_connections=16` limit are active and tested. | Run behind an ASGI server with protocol-level limits (e.g., `uvicorn --ws-max-size 4096`). | **Open — Production Prereq** |
| T-04 (residual) | **Medium** | Low–Medium | `create_app()` defaults `allowed_checkpoint_dir=None` (`app.py:28`), disabling `_resolve_within_allowed_dir()` containment when omitted (`inference.py:30-40`). | Containment, `safetensors`-only loading, atomic swap on failure, and sanitized 404/422 errors work when `allowed_checkpoint_dir` is set. | Require or explicitly configure `allowed_checkpoint_dir` in production startup scripts/env. | **Open — Config Hardening** |
| T-08 (residual) | **Low–Medium** | Medium | No HTTP/WS rate limiting; repeated `POST /simulation/start` or `step` can consume CPU. `explored_cells` full-list JSON reached `19,258` bytes at `846` cells (Day 62). | Hard schema bounds (`grid <= 200x200`, `drones <= 50`, `max_steps <= 10000`, `max_ws_connections=16`). | Add reverse-proxy/app rate limiting and consider delta/RLE encoding for `explored_cells`. | **Open** |
| T-13 | **Low** | Medium (prod) | `frontend/src/config/env.ts` defaults to plaintext `http://127.0.0.1:8000` / `ws://127.0.0.1:8000` and does not require `https://`/`wss://` for non-localhost URLs. | Local dev only; no secrets embedded in client config. | Enforce TLS (`https://`, `wss://`) and CSP headers at deployment time. | **Open** |
| T-14 | **Low** | Low | `step_simulation_with_inference()` (`routes.py:308-334`) reads `get_observations()`, `get_state().active_agents`, and calls `controller.step(actions)` under separate lock acquisitions. | `controller.step()` rejects stale/mismatched agent sets (`422`) or invalid lifecycle states (`409`). | Add a single atomic snapshot helper returning `(observations, active_agents)` under `controller._lock` if concurrent inference stepping is added. | **Open** |
