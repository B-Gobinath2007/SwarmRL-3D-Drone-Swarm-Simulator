import assert from "node:assert/strict";
import test from "node:test";
import { reconcileSimulationState } from "../src/services/stateSync.ts";
import {
  deriveTelemetrySummary,
  formatConnectionStatus,
  formatLifecycleState,
} from "../src/services/telemetry.ts";
import type { SimulationStateSnapshot } from "../src/types/simulation.ts";

function makeSnapshot(
  overrides: Partial<SimulationStateSnapshot> = {},
): SimulationStateSnapshot {
  return {
    lifecycle_state: "idle",
    step_count: 0,
    max_steps: null,
    grid_width: null,
    grid_height: null,
    obstacle_count: 0,
    obstacles: [],
    explored_cells: [],
    coverage_percentage: 0,
    active_agents: [],
    drones: [],
    last_rewards: {},
    terminated: false,
    truncated: false,
    ...overrides,
  };
}

test("deriveTelemetrySummary handles missing snapshot and valid idle state separately from connection status", () => {
  const missing = deriveTelemetrySummary(null, "disconnected");
  assert.equal(missing.isAvailable, false);
  assert.equal(missing.lifecycleLabel, "Unavailable");
  assert.equal(missing.stepLabel, "Unavailable");
  assert.equal(missing.gridDimensionsLabel, "Unavailable");
  assert.equal(missing.totalDronesLabel, "Unavailable");
  assert.equal(missing.activeDronesLabel, "Unavailable");
  assert.equal(missing.collidedDronesLabel, "Unavailable");
  assert.equal(missing.coverageLabel, "Unavailable");
  assert.equal(missing.connectionLabel, "Disconnected");
  assert.equal(missing.hasInvalidDrones, false);

  const idle = deriveTelemetrySummary(makeSnapshot(), "connected");
  assert.equal(idle.isAvailable, true);
  assert.equal(idle.lifecycleLabel, "IDLE");
  assert.equal(idle.stepLabel, "0");
  assert.equal(idle.gridDimensionsLabel, "Unavailable");
  assert.equal(idle.totalDronesLabel, "0");
  assert.equal(idle.activeDronesLabel, "0");
  assert.equal(idle.collidedDronesLabel, "0");
  assert.equal(idle.coverageLabel, "0.0%");
  assert.equal(idle.connectionLabel, "Connected");

  assert.equal(formatLifecycleState("running"), "RUNNING");
  assert.equal(formatLifecycleState("paused"), "PAUSED");
  assert.equal(formatLifecycleState("ended"), "ENDED");
  assert.equal(formatConnectionStatus("connecting"), "Connecting");
  assert.equal(formatConnectionStatus("error"), "Error");
});

test("deriveTelemetrySummary computes drone counts, uses backend coverage_percentage, and handles transitions and reset", () => {
  const running = makeSnapshot({
    lifecycle_state: "running",
    step_count: 14,
    max_steps: 100,
    grid_width: 10,
    grid_height: 8,
    explored_cells: [{ x: 0, y: 0 }], // intentionally inconsistent with coverage_percentage
    coverage_percentage: 37.5,
    drones: [
      { drone_id: "drone_0", x: 0, y: 0, status: "active" },
      { drone_id: "drone_1", x: 1, y: 0, status: "active" },
      { drone_id: "drone_2", x: 2, y: 0, status: "collided" },
      { drone_id: "drone_3", x: 3, y: 0, status: "standby" },
    ],
  });

  const runningSummary = deriveTelemetrySummary(running, "connected");
  assert.equal(runningSummary.lifecycleLabel, "RUNNING");
  assert.equal(runningSummary.stepLabel, "14");
  assert.equal(runningSummary.gridDimensionsLabel, "10 × 8");
  assert.equal(runningSummary.totalDronesLabel, "4");
  assert.equal(runningSummary.activeDronesLabel, "2");
  assert.equal(runningSummary.collidedDronesLabel, "1");
  assert.equal(runningSummary.coverageLabel, "37.5%");
  assert.equal(runningSummary.hasInvalidDrones, false);

  // Reset via reconcileSimulationState clears stale metrics
  const resetSnap = reconcileSimulationState(
    running,
    makeSnapshot({
      lifecycle_state: "running",
      step_count: 0,
      max_steps: 100,
      grid_width: 10,
      grid_height: 8,
      coverage_percentage: 0,
      drones: [{ drone_id: "drone_0", x: 0, y: 0, status: "active" }],
    }),
    "http_lifecycle",
  );
  const resetSummary = deriveTelemetrySummary(resetSnap, "error");
  assert.equal(resetSummary.stepLabel, "0");
  assert.equal(resetSummary.totalDronesLabel, "1");
  assert.equal(resetSummary.activeDronesLabel, "1");
  assert.equal(resetSummary.collidedDronesLabel, "0");
  assert.equal(resetSummary.coverageLabel, "0.0%");
  assert.equal(resetSummary.connectionLabel, "Error");
});

test("deriveTelemetrySummary marks invalid drone lists and invalid numeric fields as Unavailable", () => {
  const duplicateDrones = makeSnapshot({
    lifecycle_state: "running",
    step_count: -3,
    grid_width: 10,
    grid_height: null,
    coverage_percentage: 120,
    drones: [
      { drone_id: "drone_0", x: 0, y: 0, status: "active" },
      { drone_id: "drone_0", x: 1, y: 0, status: "collided" },
    ],
  });

  const summary = deriveTelemetrySummary(duplicateDrones, "connected");
  assert.equal(summary.stepLabel, "Unavailable");
  assert.equal(summary.gridDimensionsLabel, "Unavailable");
  assert.equal(summary.coverageLabel, "Unavailable");
  assert.equal(summary.totalDronesLabel, "Unavailable");
  assert.equal(summary.activeDronesLabel, "Unavailable");
  assert.equal(summary.collidedDronesLabel, "Unavailable");
  assert.equal(summary.hasInvalidDrones, true);

  const emptyStatus = makeSnapshot({
    drones: [{ drone_id: "drone_0", x: 0, y: 0, status: "   " }],
  });
  assert.equal(deriveTelemetrySummary(emptyStatus, "disconnected").hasInvalidDrones, true);
});
