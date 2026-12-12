import type { SimulationStateSnapshot } from "../types/simulation.ts";

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isSimulationStateSnapshot(
  data: unknown,
): data is SimulationStateSnapshot {
  return (
    isRecord(data) &&
    (data.lifecycle_state === "idle" ||
      data.lifecycle_state === "running" ||
      data.lifecycle_state === "paused" ||
      data.lifecycle_state === "ended") &&
    typeof data.step_count === "number" &&
    typeof data.coverage_percentage === "number" &&
    Array.isArray(data.active_agents) &&
    Array.isArray(data.drones) &&
    Array.isArray(data.obstacles) &&
    Array.isArray(data.explored_cells) &&
    isRecord(data.last_rewards) &&
    typeof data.terminated === "boolean" &&
    typeof data.truncated === "boolean"
  );
}
