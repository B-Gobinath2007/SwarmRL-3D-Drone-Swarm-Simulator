import type {
  SimulationLifecycleState,
  SimulationStateSnapshot,
  WebSocketConnectionStatus,
} from "../types/simulation.ts";

export interface TelemetrySummary {
  readonly lifecycleLabel: string;
  readonly stepLabel: string;
  readonly gridDimensionsLabel: string;
  readonly totalDronesLabel: string;
  readonly activeDronesLabel: string;
  readonly collidedDronesLabel: string;
  readonly coverageLabel: string;
  readonly connectionLabel: string;
  readonly isAvailable: boolean;
  readonly hasInvalidDrones: boolean;
}

const UNAVAILABLE = "Unavailable";

export function formatLifecycleState(
  state: SimulationLifecycleState | null | undefined,
): string {
  switch (state) {
    case "idle":
      return "IDLE";
    case "running":
      return "RUNNING";
    case "paused":
      return "PAUSED";
    case "ended":
      return "ENDED";
    default:
      return UNAVAILABLE;
  }
}

export function formatConnectionStatus(
  wsStatus: WebSocketConnectionStatus,
): string {
  switch (wsStatus) {
    case "connected":
      return "Connected";
    case "connecting":
      return "Connecting";
    case "disconnected":
      return "Disconnected";
    case "error":
      return "Error";
  }
}

function summarizeDrones(
  drones: unknown,
): { total: number; active: number; collided: number } | null {
  if (!Array.isArray(drones)) {
    return null;
  }

  const seenIds = new Set<string>();
  let active = 0;
  let collided = 0;

  for (const entry of drones) {
    if (typeof entry !== "object" || entry === null) {
      return null;
    }
    const candidate = entry as { drone_id?: unknown; status?: unknown };
    if (
      typeof candidate.drone_id !== "string" ||
      candidate.drone_id.trim().length === 0 ||
      seenIds.has(candidate.drone_id)
    ) {
      return null;
    }
    if (
      typeof candidate.status !== "string" ||
      candidate.status.trim().length === 0
    ) {
      return null;
    }

    seenIds.add(candidate.drone_id);
    if (candidate.status === "active") {
      active += 1;
    } else if (candidate.status === "collided") {
      collided += 1;
    }
  }

  return { total: drones.length, active, collided };
}

/**
 * Derive display-ready telemetry strings strictly from the authoritative
 * backend simulation snapshot and WebSocket connection state.
 */
export function deriveTelemetrySummary(
  simulation: SimulationStateSnapshot | null,
  wsStatus: WebSocketConnectionStatus,
): TelemetrySummary {
  const connectionLabel = formatConnectionStatus(wsStatus);

  if (simulation === null) {
    return {
      lifecycleLabel: UNAVAILABLE,
      stepLabel: UNAVAILABLE,
      gridDimensionsLabel: UNAVAILABLE,
      totalDronesLabel: UNAVAILABLE,
      activeDronesLabel: UNAVAILABLE,
      collidedDronesLabel: UNAVAILABLE,
      coverageLabel: UNAVAILABLE,
      connectionLabel,
      isAvailable: false,
      hasInvalidDrones: false,
    };
  }

  const lifecycleLabel = formatLifecycleState(simulation.lifecycle_state);

  const stepLabel =
    Number.isInteger(simulation.step_count) && simulation.step_count >= 0
      ? String(simulation.step_count)
      : UNAVAILABLE;

  const hasValidGrid =
    simulation.grid_width !== null &&
    simulation.grid_height !== null &&
    Number.isInteger(simulation.grid_width) &&
    Number.isInteger(simulation.grid_height) &&
    simulation.grid_width >= 1 &&
    simulation.grid_height >= 1;
  const gridDimensionsLabel = hasValidGrid
    ? `${simulation.grid_width} × ${simulation.grid_height}`
    : UNAVAILABLE;

  const droneCounts = summarizeDrones(simulation.drones);
  const hasInvalidDrones = droneCounts === null;

  const coverageLabel =
    typeof simulation.coverage_percentage === "number" &&
    Number.isFinite(simulation.coverage_percentage) &&
    simulation.coverage_percentage >= 0 &&
    simulation.coverage_percentage <= 100
      ? `${simulation.coverage_percentage.toFixed(1)}%`
      : UNAVAILABLE;

  return {
    lifecycleLabel,
    stepLabel,
    gridDimensionsLabel,
    totalDronesLabel: droneCounts !== null ? String(droneCounts.total) : UNAVAILABLE,
    activeDronesLabel: droneCounts !== null ? String(droneCounts.active) : UNAVAILABLE,
    collidedDronesLabel:
      droneCounts !== null ? String(droneCounts.collided) : UNAVAILABLE,
    coverageLabel,
    connectionLabel,
    isAvailable: true,
    hasInvalidDrones,
  };
}
