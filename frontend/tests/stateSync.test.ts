import assert from "node:assert/strict";
import test from "node:test";
import {
  areSimulationSnapshotsEqual,
  reconcileSimulationState,
} from "../src/services/stateSync.ts";
import type { SimulationStateSnapshot } from "../src/types/simulation.ts";

function makeSnapshot(
  overrides: Partial<SimulationStateSnapshot> = {},
): SimulationStateSnapshot {
  return {
    lifecycle_state: "running",
    step_count: 1,
    max_steps: 20,
    grid_width: 5,
    grid_height: 5,
    obstacle_count: 0,
    obstacles: [],
    explored_cells: [],
    coverage_percentage: 12,
    active_agents: ["drone_0"],
    drones: [{ drone_id: "drone_0", x: 1, y: 2, status: "active" }],
    last_rewards: { drone_0: 1.0 },
    terminated: false,
    truncated: false,
    ...overrides,
  };
}

test("reconcileSimulationState accepts initial state and returns same ref on duplicates", () => {
  const s1 = makeSnapshot({ step_count: 2 });
  assert.equal(reconcileSimulationState(null, s1, "ws_stream"), s1);

  const duplicate = makeSnapshot({ step_count: 2 });
  assert.equal(areSimulationSnapshotsEqual(s1, duplicate), true);
  assert.equal(reconcileSimulationState(s1, duplicate, "ws_stream"), s1);
});

test("reconcileSimulationState blocks stale in-episode updates while allowing resets", () => {
  const newer = makeSnapshot({ lifecycle_state: "running", step_count: 5 });
  const stale = makeSnapshot({ lifecycle_state: "running", step_count: 3 });

  assert.equal(reconcileSimulationState(newer, stale, "ws_stream"), newer);
  assert.equal(reconcileSimulationState(newer, stale, "http_refresh"), newer);

  // Legitimate reset to step_count=0 via WS or HTTP lifecycle must be accepted
  const resetViaWs = makeSnapshot({ lifecycle_state: "running", step_count: 0 });
  assert.equal(
    reconcileSimulationState(newer, resetViaWs, "ws_stream"),
    resetViaWs,
  );

  const resetViaHttp = makeSnapshot({ lifecycle_state: "running", step_count: 0 });
  assert.equal(
    reconcileSimulationState(newer, resetViaHttp, "http_lifecycle"),
    resetViaHttp,
  );
});

test("reconcileSimulationState accepts lifecycle transitions such as pause and ended", () => {
  const running = makeSnapshot({ lifecycle_state: "running", step_count: 5 });
  const paused = makeSnapshot({ lifecycle_state: "paused", step_count: 5 });
  const ended = makeSnapshot({
    lifecycle_state: "ended",
    step_count: 6,
    truncated: true,
    active_agents: [],
  });

  assert.equal(reconcileSimulationState(running, paused, "http_lifecycle"), paused);
  assert.equal(reconcileSimulationState(paused, ended, "ws_stream"), ended);
});
