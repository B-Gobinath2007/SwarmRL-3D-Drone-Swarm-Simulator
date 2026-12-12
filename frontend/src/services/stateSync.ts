import type { SimulationStateSnapshot } from "../types/simulation.ts";

export type StateUpdateSource = "http_refresh" | "http_lifecycle" | "ws_stream";

export function areSimulationSnapshotsEqual(
  a: SimulationStateSnapshot,
  b: SimulationStateSnapshot,
): boolean {
  if (
    a.lifecycle_state !== b.lifecycle_state ||
    a.step_count !== b.step_count ||
    a.max_steps !== b.max_steps ||
    a.grid_width !== b.grid_width ||
    a.grid_height !== b.grid_height ||
    a.obstacle_count !== b.obstacle_count ||
    a.coverage_percentage !== b.coverage_percentage ||
    a.terminated !== b.terminated ||
    a.truncated !== b.truncated ||
    a.active_agents.length !== b.active_agents.length ||
    a.drones.length !== b.drones.length ||
    a.obstacles.length !== b.obstacles.length ||
    a.explored_cells.length !== b.explored_cells.length
  ) {
    return false;
  }

  for (let i = 0; i < a.active_agents.length; i += 1) {
    if (a.active_agents[i] !== b.active_agents[i]) {
      return false;
    }
  }
  for (let i = 0; i < a.drones.length; i += 1) {
    const da = a.drones[i];
    const db = b.drones[i];
    if (
      da.drone_id !== db.drone_id ||
      da.x !== db.x ||
      da.y !== db.y ||
      da.status !== db.status
    ) {
      return false;
    }
  }
  for (let i = 0; i < a.obstacles.length; i += 1) {
    if (
      a.obstacles[i].x !== b.obstacles[i].x ||
      a.obstacles[i].y !== b.obstacles[i].y
    ) {
      return false;
    }
  }
  for (let i = 0; i < a.explored_cells.length; i += 1) {
    if (
      a.explored_cells[i].x !== b.explored_cells[i].x ||
      a.explored_cells[i].y !== b.explored_cells[i].y
    ) {
      return false;
    }
  }

  const aKeys = Object.keys(a.last_rewards);
  const bKeys = Object.keys(b.last_rewards);
  if (aKeys.length !== bKeys.length) {
    return false;
  }
  for (const key of aKeys) {
    if (a.last_rewards[key] !== b.last_rewards[key]) {
      return false;
    }
  }

  return true;
}

/**
 * Reconcile an incoming backend snapshot with the current UI snapshot.
 *
 * Because the backend protocol does not include monotonic sequence numbers,
 * ordering uses conservative invariants:
 * - Explicit ``http_lifecycle`` responses (start/pause/resume/reset) are authoritative.
 * - ``ws_stream`` and ``http_refresh`` updates with ``step_count > 0`` that are
 *   strictly behind ``current.step_count`` in the same non-ended lifecycle state
 *   are treated as stale and ignored (preserving ``step_count === 0`` for resets).
 * - Identical snapshots return the existing reference to avoid redundant renders.
 */
export function reconcileSimulationState(
  current: SimulationStateSnapshot | null,
  incoming: SimulationStateSnapshot,
  source: StateUpdateSource,
): SimulationStateSnapshot {
  if (current === null) {
    return incoming;
  }

  if (areSimulationSnapshotsEqual(current, incoming)) {
    return current;
  }

  if (source === "http_lifecycle") {
    return incoming;
  }

  if (
    incoming.step_count > 0 &&
    incoming.step_count < current.step_count &&
    incoming.lifecycle_state === current.lifecycle_state &&
    !incoming.terminated &&
    !incoming.truncated
  ) {
    return current;
  }

  return incoming;
}
