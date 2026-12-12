import { deriveTelemetrySummary } from "../services/telemetry";
import type {
  SimulationStateSnapshot,
  WebSocketConnectionStatus,
} from "../types/simulation";

interface TelemetryHudProps {
  readonly simulation: SimulationStateSnapshot | null;
  readonly wsStatus: WebSocketConnectionStatus;
}

export function TelemetryHud({ simulation, wsStatus }: TelemetryHudProps) {
  const telemetry = deriveTelemetrySummary(simulation, wsStatus);
  const exploredCountLabel =
    simulation !== null && Array.isArray(simulation.explored_cells)
      ? String(simulation.explored_cells.length)
      : "Unavailable";

  const hasCollisions =
    telemetry.collidedDronesLabel !== "Unavailable" &&
    Number(telemetry.collidedDronesLabel) > 0;

  return (
    <section
      className="telemetry-strip"
      aria-label="Simulation telemetry"
    >
      <dl className="telemetry-grid">
        <div className="telemetry-item">
          <dt className="telemetry-label">Lifecycle</dt>
          <dd className="telemetry-value">{telemetry.lifecycleLabel}</dd>
        </div>
        <div className="telemetry-item">
          <dt className="telemetry-label">Step</dt>
          <dd className="telemetry-value">{telemetry.stepLabel}</dd>
        </div>
        <div className="telemetry-item accent-purple">
          <dt className="telemetry-label">Coverage</dt>
          <dd className="telemetry-value">{telemetry.coverageLabel}</dd>
        </div>
        <div className="telemetry-item">
          <dt className="telemetry-label">Explored Cells</dt>
          <dd className="telemetry-value">{exploredCountLabel}</dd>
        </div>
        <div className="telemetry-item">
          <dt className="telemetry-label">Grid</dt>
          <dd className="telemetry-value">{telemetry.gridDimensionsLabel}</dd>
        </div>
        <div className="telemetry-item">
          <dt className="telemetry-label">Total Drones</dt>
          <dd className="telemetry-value">{telemetry.totalDronesLabel}</dd>
        </div>
        <div className="telemetry-item accent-blue">
          <dt className="telemetry-label">Active</dt>
          <dd className="telemetry-value">{telemetry.activeDronesLabel}</dd>
        </div>
        <div className={`telemetry-item ${hasCollisions ? "accent-red" : ""}`}>
          <dt className="telemetry-label">Collided</dt>
          <dd className="telemetry-value">{telemetry.collidedDronesLabel}</dd>
        </div>
      </dl>

      {telemetry.hasInvalidDrones && (
        <p className="alert-banner alert-danger" role="alert">
          Drone telemetry is invalid or incomplete; drone counts are unavailable.
        </p>
      )}
    </section>
  );
}
