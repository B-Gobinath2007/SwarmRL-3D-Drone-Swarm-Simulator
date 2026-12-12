import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { SwarmApiClient } from "../src/services/apiClient.ts";
import {
  getLifecycleControlCapabilities,
  validateStartFormInput,
} from "../src/services/lifecycleControls.ts";
import { reconcileSimulationState } from "../src/services/stateSync.ts";
import { deriveTelemetrySummary } from "../src/services/telemetry.ts";
import {
  SwarmWebSocketClient,
  type WebSocketLike,
} from "../src/services/wsClient.ts";
import type {
  DroneStateSnapshot,
  SimulationStateSnapshot,
} from "../src/types/simulation.ts";
import {
  createDisasterGridObject,
  createDroneGroup,
  createExploredCellsGroup,
  createObstacleGroup,
  disposeThreeObject,
  MAX_SUPPORTED_DRONES,
} from "../src/visualization/index.ts";

class FakeSocket implements WebSocketLike {
  readyState = 0;
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { readonly code?: number; readonly reason?: string }) => void) | null = null;

  send(): void {}
  close(): void {
    this.readyState = 3;
    this.onclose?.({ code: 1000, reason: "normal" });
  }
  open(): void {
    this.readyState = 1;
    this.onopen?.({});
  }
  receive(payload: unknown): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
  receiveRaw(raw: string): void {
    this.onmessage?.({ data: raw });
  }
}

function makeFiftyDrones(collidedIndices: Set<number> = new Set()): DroneStateSnapshot[] {
  return Array.from({ length: MAX_SUPPORTED_DRONES }, (_, i) => ({
    drone_id: `drone_${i}`,
    x: i % 10,
    y: Math.floor(i / 10),
    status: collidedIndices.has(i) ? "collided" : "active",
  }));
}

function makeSnapshot(overrides: Partial<SimulationStateSnapshot> = {}): SimulationStateSnapshot {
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

test("end-to-end frontend pipeline synchronizes HTTP, WS, lifecycle controls, telemetry, and Three.js layers for 50 drones", async () => {
  const idleState = makeSnapshot();
  const startDrones = makeFiftyDrones();
  const runningStep0 = makeSnapshot({
    lifecycle_state: "running",
    step_count: 0,
    max_steps: 10,
    grid_width: 10,
    grid_height: 10,
    obstacle_count: 2,
    obstacles: [
      { x: 0, y: 0 },
      { x: 9, y: 9 },
    ],
    explored_cells: [{ x: 1, y: 0 }],
    coverage_percentage: 1.02,
    active_agents: startDrones.map((d) => d.drone_id),
    drones: startDrones,
  });
  const step1Drones = makeFiftyDrones(new Set([0, 1]));
  const runningStep1 = makeSnapshot({
    ...runningStep0,
    step_count: 1,
    explored_cells: [
      { x: 1, y: 0 },
      { x: 2, y: 0 },
    ],
    coverage_percentage: 2.04,
    active_agents: step1Drones.filter((d) => d.status === "active").map((d) => d.drone_id),
    drones: step1Drones,
  });
  const pausedStep1 = makeSnapshot({ ...runningStep1, lifecycle_state: "paused" });
  const resetStep0 = makeSnapshot({ ...runningStep0 });

  const responses: Record<string, unknown> = {
    "GET /simulation/state": idleState,
    "POST /simulation/start": runningStep0,
    "POST /simulation/pause": pausedStep1,
    "POST /simulation/resume": runningStep1,
    "POST /simulation/reset": resetStep0,
  };

  const api = new SwarmApiClient("http://127.0.0.1:8000", async (input, init) => {
    const url = new URL(String(input));
    const key = `${init?.method ?? "GET"} ${url.pathname}`;
    const body = responses[key];
    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  });

  let socket: FakeSocket | null = null;
  const ws = new SwarmWebSocketClient("ws://127.0.0.1:8000", () => {
    socket = new FakeSocket();
    return socket;
  });

  let currentState: SimulationStateSnapshot | null = null;
  let wsStatus: "disconnected" | "connecting" | "connected" | "error" = "disconnected";
  ws.onStatus((next) => {
    wsStatus = next;
  });
  ws.onMessage((msg) => {
    if (msg.type === "state") {
      currentState = reconcileSimulationState(currentState, msg.state, "ws_stream");
    }
  });

  // 1. Initial HTTP fetch + WS connect
  currentState = reconcileSimulationState(
    currentState,
    await api.getSimulationState(),
    "http_refresh",
  );
  ws.connect();
  assert.ok(socket !== null);
  (socket as FakeSocket).open();
  assert.equal(wsStatus, "connected");
  assert.equal(getLifecycleControlCapabilities("idle", false).canStart, true);

  // 2. Validate start form for 50 drones & start via HTTP
  const form = validateStartFormInput({
    gridWidth: 10,
    gridHeight: 10,
    numDrones: MAX_SUPPORTED_DRONES,
    maxSteps: 10,
    seedText: "42",
  });
  assert.equal(form.ok, true);
  if (!form.ok) {
    return;
  }
  currentState = reconcileSimulationState(
    currentState,
    await api.startSimulation(form.payload),
    "http_lifecycle",
  );

  // 3. Receive step 1 over WS + ignore malformed message
  (socket as FakeSocket).receive({ type: "state", state: runningStep1, detail: null });
  (socket as FakeSocket).receiveRaw("{not-valid-json");
  assert.equal(currentState.step_count, 1);

  // 4. Verify telemetry matches authoritative backend state
  const telemetry1 = deriveTelemetrySummary(currentState, wsStatus);
  assert.equal(telemetry1.lifecycleLabel, "RUNNING");
  assert.equal(telemetry1.stepLabel, "1");
  assert.equal(telemetry1.gridDimensionsLabel, "10 × 10");
  assert.equal(telemetry1.totalDronesLabel, "50");
  assert.equal(telemetry1.activeDronesLabel, "48");
  assert.equal(telemetry1.collidedDronesLabel, "2");
  assert.equal(telemetry1.coverageLabel, "2.0%");
  assert.equal(telemetry1.connectionLabel, "Connected");

  // 5. Render all Three.js layers from the reconciled state and dispose cleanly
  const scene = new THREE.Scene();
  const grid = createDisasterGridObject(currentState.grid_width!, currentState.grid_height!);
  const obstacles = createObstacleGroup(
    currentState.obstacles,
    currentState.grid_width!,
    currentState.grid_height!,
  );
  const explored = createExploredCellsGroup(
    currentState.explored_cells,
    currentState.grid_width!,
    currentState.grid_height!,
  );
  const drones = createDroneGroup(
    currentState.drones,
    currentState.grid_width!,
    currentState.grid_height!,
  );
  scene.add(grid, obstacles, explored, drones);
  assert.equal(scene.children.length, 4);
  disposeThreeObject(scene);

  // 6. Pause -> Resume -> Reset clears stale metrics
  currentState = reconcileSimulationState(
    currentState,
    await api.pauseSimulation(),
    "http_lifecycle",
  );
  assert.equal(deriveTelemetrySummary(currentState, wsStatus).lifecycleLabel, "PAUSED");

  currentState = reconcileSimulationState(
    currentState,
    await api.resumeSimulation(),
    "http_lifecycle",
  );
  assert.equal(deriveTelemetrySummary(currentState, wsStatus).lifecycleLabel, "RUNNING");

  currentState = reconcileSimulationState(
    currentState,
    await api.resetSimulation({ seed: 42 }),
    "http_lifecycle",
  );
  const resetTelemetry = deriveTelemetrySummary(currentState, wsStatus);
  assert.equal(resetTelemetry.stepLabel, "0");
  assert.equal(resetTelemetry.activeDronesLabel, "50");
  assert.equal(resetTelemetry.collidedDronesLabel, "0");
  assert.equal(resetTelemetry.coverageLabel, "1.0%");

  ws.disconnect();
  assert.equal(wsStatus, "disconnected");
});
