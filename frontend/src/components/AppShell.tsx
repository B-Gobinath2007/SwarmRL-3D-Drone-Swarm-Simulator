import type { FrontendConfig } from "../config/env";
import {
  getLifecycleControlCapabilities,
  type StartFormValues,
} from "../services/lifecycleControls";
import type {
  HealthResponse,
  SimulationStateSnapshot,
  WebSocketConnectionStatus,
} from "../types/simulation";
import type { VisualizationEngineInfo } from "../visualization";
import type { DroneTrailHistory } from "../visualization/droneRig";
import { DroneInspector } from "./DroneInspector";
import { GridViewport } from "./GridViewport";
import { TelemetryHud } from "./TelemetryHud";

export type RequestStatus = "idle" | "loading" | "success" | "error";
export type StepMode = "explore_random" | "right" | "down" | "left" | "up" | "stay";

interface AppShellProps {
  readonly config: FrontendConfig;
  readonly visualization: VisualizationEngineInfo;
  readonly status: RequestStatus;
  readonly wsStatus: WebSocketConnectionStatus;
  readonly isActionPending: boolean;
  readonly health: HealthResponse | null;
  readonly simulation: SimulationStateSnapshot | null;
  readonly errorMessage: string | null;
  readonly formValues: StartFormValues;
  readonly selectedDroneId: string | null;
  readonly trailHistory: DroneTrailHistory;
  readonly isAutoStepping: boolean;
  readonly stepIntervalMs: number;
  readonly stepMode: StepMode;
  readonly onFormChange: (next: StartFormValues) => void;
  readonly onSelectDrone: (droneId: string | null) => void;
  readonly onToggleAutoStep: () => void;
  readonly onStepIntervalChange: (ms: number) => void;
  readonly onStepModeChange: (mode: StepMode) => void;
  readonly onStepOnce: () => void;
  readonly onRefresh: () => void;
  readonly onReconnectWs: () => void;
  readonly onStart: () => void;
  readonly onPause: () => void;
  readonly onResume: () => void;
  readonly onReset: () => void;
}

export function AppShell({
  config,
  visualization,
  status,
  wsStatus,
  isActionPending,
  health,
  simulation,
  errorMessage,
  formValues,
  selectedDroneId,
  trailHistory,
  isAutoStepping,
  stepIntervalMs,
  stepMode,
  onFormChange,
  onSelectDrone,
  onToggleAutoStep,
  onStepIntervalChange,
  onStepModeChange,
  onStepOnce,
  onRefresh,
  onReconnectWs,
  onStart,
  onPause,
  onResume,
  onReset,
}: AppShellProps) {
  const lifecycle = simulation?.lifecycle_state ?? null;
  const capabilities = getLifecycleControlCapabilities(
    lifecycle,
    status === "loading" || isActionPending,
  );
  const canStep =
    lifecycle === "running" &&
    (simulation?.active_agents.length ?? 0) > 0 &&
    !isActionPending;
  const collidedCount =
    simulation?.drones.filter((d) => d.status === "collided").length ?? 0;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <div className="brand-logo" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
              <circle cx="6" cy="6" r="3" stroke="currentColor" strokeWidth="2" />
              <circle cx="18" cy="6" r="3" stroke="currentColor" strokeWidth="2" />
              <circle cx="6" cy="18" r="3" stroke="currentColor" strokeWidth="2" />
              <circle cx="18" cy="18" r="3" stroke="currentColor" strokeWidth="2" />
              <path d="M8.5 8.5L15.5 15.5M15.5 8.5L8.5 15.5" stroke="currentColor" strokeWidth="2" />
              <rect x="9.5" y="9.5" width="5" height="5" rx="1" fill="currentColor" />
            </svg>
          </div>
          <div>
            <h1>SwarmRL</h1>
            <p className="brand-subtitle">
              Multi-Agent Disaster-Response Drone Command Center
            </p>
          </div>
        </div>

        <div className="status-cluster">
          <span
            className={`pill ${
              lifecycle === "running"
                ? "pill-purple"
                : lifecycle === "paused"
                  ? "pill-warning"
                  : lifecycle === "ended"
                    ? "pill-neutral"
                    : "pill-neutral"
            }`}
          >
            Sim: {lifecycle ?? "unknown"}
          </span>
          <span
            className={`pill ${
              status === "success"
                ? "pill-info"
                : status === "error"
                  ? "pill-danger"
                  : "pill-neutral"
            }`}
            title={`API: ${config.apiBaseUrl}`}
          >
            HTTP: {health !== null ? "ok" : status}
          </span>
          <span
            className={`pill ${
              wsStatus === "connected"
                ? "pill-info"
                : wsStatus === "error"
                  ? "pill-danger"
                  : wsStatus === "connecting"
                    ? "pill-warning"
                    : "pill-neutral"
            }`}
            title={`WS: ${config.wsBaseUrl}`}
          >
            WS: {wsStatus}
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={onRefresh}
            disabled={status === "loading" || isActionPending}
          >
            {status === "loading" ? "Checking..." : "Refresh"}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={onReconnectWs}
            disabled={wsStatus === "connecting" || wsStatus === "connected"}
          >
            Reconnect WS
          </button>
        </div>
      </header>

      {errorMessage !== null && (
        <div className="alert-banner alert-danger" role="alert">
          {errorMessage}
        </div>
      )}

      {collidedCount > 0 && (
        <div className="alert-banner alert-warning" role="status">
          Collision alert: {collidedCount} drone(s) reported in{" "}
          <strong>collided</strong> state by the backend.
        </div>
      )}

      <TelemetryHud simulation={simulation} wsStatus={wsStatus} />

      <div className="workspace-grid">
        <div className="workspace-main">
          <GridViewport
            gridWidth={simulation?.grid_width ?? null}
            gridHeight={simulation?.grid_height ?? null}
            obstacles={simulation?.obstacles ?? null}
            exploredCells={simulation?.explored_cells ?? null}
            drones={simulation?.drones ?? null}
            lifecycleState={lifecycle}
            stepCount={simulation?.step_count ?? 0}
            selectedDroneId={selectedDroneId}
            trailHistory={trailHistory}
          />
        </div>

        <aside className="workspace-sidebar">
          <section
            className="card controls-card"
            aria-label="Simulation lifecycle controls"
          >
            <div className="card-header">
              <h2>Simulation Controls</h2>
              <span className="pill pill-neutral">
                {visualization.renderer} r{visualization.threeRevision}
              </span>
            </div>

            <div className="form-grid">
              <label className="form-field">
                <span>Grid Width</span>
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={formValues.gridWidth}
                  onChange={(e) =>
                    onFormChange({ ...formValues, gridWidth: Number(e.target.value) })
                  }
                />
              </label>
              <label className="form-field">
                <span>Grid Height</span>
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={formValues.gridHeight}
                  onChange={(e) =>
                    onFormChange({ ...formValues, gridHeight: Number(e.target.value) })
                  }
                />
              </label>
              <label className="form-field">
                <span>Drones</span>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={formValues.numDrones}
                  onChange={(e) =>
                    onFormChange({ ...formValues, numDrones: Number(e.target.value) })
                  }
                />
              </label>
              <label className="form-field">
                <span>Max Steps</span>
                <input
                  type="number"
                  min={1}
                  max={10000}
                  value={formValues.maxSteps}
                  onChange={(e) =>
                    onFormChange({ ...formValues, maxSteps: Number(e.target.value) })
                  }
                />
              </label>
              <label className="form-field field-span-2">
                <span>Seed (optional)</span>
                <input
                  type="text"
                  inputMode="numeric"
                  placeholder="e.g. 42"
                  value={formValues.seedText}
                  onChange={(e) =>
                    onFormChange({ ...formValues, seedText: e.target.value })
                  }
                />
              </label>
              <label className="form-field field-span-2">
                <span>Obstacles (x,y; x,y)</span>
                <input
                  type="text"
                  placeholder="e.g. 2,2; 2,3; 6,5; 7,5"
                  value={formValues.obstaclesText ?? ""}
                  onChange={(e) =>
                    onFormChange({ ...formValues, obstaclesText: e.target.value })
                  }
                />
              </label>
            </div>

            <div className="button-group">
              <button
                type="button"
                className="btn btn-primary"
                onClick={onStart}
                disabled={!capabilities.canStart}
              >
                Start
              </button>
              <button
                type="button"
                className="btn"
                onClick={onPause}
                disabled={!capabilities.canPause}
              >
                Pause
              </button>
              <button
                type="button"
                className="btn"
                onClick={onResume}
                disabled={!capabilities.canResume}
              >
                Resume
              </button>
              <button
                type="button"
                className="btn"
                onClick={onReset}
                disabled={!capabilities.canReset}
              >
                Reset
              </button>
            </div>

            <div className="step-controls-box">
              <div className="step-controls-header">
                <span className="step-controls-title">Manual Step Progression</span>
                <span className="step-controls-note">Not MAPPO policy</span>
              </div>
              <div className="step-controls-row">
                <label className="form-field">
                  <span>Action</span>
                  <select
                    value={stepMode}
                    onChange={(e) => onStepModeChange(e.target.value as StepMode)}
                  >
                    <option value="explore_random">Random Valid (0–4)</option>
                    <option value="right">All Right (+X)</option>
                    <option value="down">All Down (+Y)</option>
                    <option value="left">All Left (−X)</option>
                    <option value="up">All Up (−Y)</option>
                    <option value="stay">All Stay</option>
                  </select>
                </label>
                <label className="form-field">
                  <span>Speed</span>
                  <select
                    value={stepIntervalMs}
                    onChange={(e) => onStepIntervalChange(Number(e.target.value))}
                  >
                    <option value={1000}>1× (1.0s)</option>
                    <option value={500}>2× (0.5s)</option>
                    <option value={250}>4× (0.25s)</option>
                  </select>
                </label>
              </div>
              <div className="button-group">
                <button
                  type="button"
                  className="btn btn-outline-purple"
                  onClick={onStepOnce}
                  disabled={!canStep}
                >
                  Step +1
                </button>
                <button
                  type="button"
                  className={`btn ${isAutoStepping ? "btn-danger-outline" : "btn-outline-blue"}`}
                  onClick={onToggleAutoStep}
                  disabled={!isAutoStepping && !canStep}
                >
                  {isAutoStepping ? "Stop Auto-Step" : "Auto-Step"}
                </button>
              </div>
            </div>
          </section>

          <DroneInspector
            drones={simulation?.drones ?? []}
            selectedDroneId={selectedDroneId}
            onSelectDrone={onSelectDrone}
            trailHistory={trailHistory}
          />
        </aside>
      </div>
    </div>
  );
}
