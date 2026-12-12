import assert from "node:assert/strict";
import test from "node:test";
import { SwarmApiClient } from "../src/services/apiClient.ts";
import {
  getLifecycleControlCapabilities,
  validateStartFormInput,
} from "../src/services/lifecycleControls.ts";

test("getLifecycleControlCapabilities enforces valid transitions and busy lock", () => {
  assert.deepEqual(getLifecycleControlCapabilities(null, false), {
    canStart: true,
    canPause: false,
    canResume: false,
    canReset: false,
  });

  assert.deepEqual(getLifecycleControlCapabilities("idle", false), {
    canStart: true,
    canPause: false,
    canResume: false,
    canReset: false,
  });

  assert.deepEqual(getLifecycleControlCapabilities("running", false), {
    canStart: true,
    canPause: true,
    canResume: false,
    canReset: true,
  });

  assert.deepEqual(getLifecycleControlCapabilities("paused", false), {
    canStart: true,
    canPause: false,
    canResume: true,
    canReset: true,
  });

  assert.deepEqual(getLifecycleControlCapabilities("ended", false), {
    canStart: true,
    canPause: false,
    canResume: false,
    canReset: true,
  });

  assert.deepEqual(getLifecycleControlCapabilities("running", true), {
    canStart: false,
    canPause: false,
    canResume: false,
    canReset: false,
  });
});

test("validateStartFormInput validates bounds and optional seed", () => {
  const valid = validateStartFormInput({
    gridWidth: 10,
    gridHeight: 10,
    numDrones: 4,
    maxSteps: 100,
    seedText: "42",
  });
  assert.equal(valid.ok, true);
  if (valid.ok) {
    assert.deepEqual(valid.payload, {
      grid_width: 10,
      grid_height: 10,
      num_drones: 4,
      max_steps: 100,
      seed: 42,
    });
  }

  const noSeed = validateStartFormInput({
    gridWidth: 5,
    gridHeight: 5,
    numDrones: 2,
    maxSteps: 20,
    seedText: "   ",
  });
  assert.equal(noSeed.ok, true);
  if (noSeed.ok) {
    assert.equal(noSeed.payload.seed, null);
  }

  const tooManyDrones = validateStartFormInput({
    gridWidth: 2,
    gridHeight: 2,
    numDrones: 5,
    maxSteps: 10,
    seedText: "",
  });
  assert.equal(tooManyDrones.ok, false);

  const overMaxDrones = validateStartFormInput({
    gridWidth: 20,
    gridHeight: 20,
    numDrones: 51,
    maxSteps: 10,
    seedText: "",
  });
  assert.equal(overMaxDrones.ok, false);

  const badSeed = validateStartFormInput({
    gridWidth: 5,
    gridHeight: 5,
    numDrones: 2,
    maxSteps: 10,
    seedText: "-1",
  });
  assert.equal(badSeed.ok, false);

  const withObstacles = validateStartFormInput({
    gridWidth: 10,
    gridHeight: 10,
    numDrones: 4,
    maxSteps: 50,
    seedText: "42",
    obstaclesText: "2,2; 2,3; 6,5",
  });
  assert.equal(withObstacles.ok, true);
  if (withObstacles.ok) {
    assert.deepEqual(withObstacles.payload.obstacles, [
      { x: 2, y: 2 },
      { x: 2, y: 3 },
      { x: 6, y: 5 },
    ]);
  }

  const outOfBoundsObs = validateStartFormInput({
    gridWidth: 5,
    gridHeight: 5,
    numDrones: 2,
    maxSteps: 10,
    seedText: "",
    obstaclesText: "5,0",
  });
  assert.equal(outOfBoundsObs.ok, false);

  const duplicateObs = validateStartFormInput({
    gridWidth: 5,
    gridHeight: 5,
    numDrones: 2,
    maxSteps: 10,
    seedText: "",
    obstaclesText: "1,1; 1,1",
  });
  assert.equal(duplicateObs.ok, false);
});

test("SwarmApiClient executes start -> pause -> resume -> reset lifecycle sequence", async () => {
  const endpoints: string[] = [];
  const mockFetch: typeof fetch = async (input) => {
    const url = typeof input === "string" ? input : input.toString();
    endpoints.push(url);
    const lifecycle = url.endsWith("/pause")
      ? "paused"
      : "running";
    return new Response(
      JSON.stringify({
        lifecycle_state: lifecycle,
        step_count: 0,
        max_steps: 10,
        grid_width: 5,
        grid_height: 5,
        obstacle_count: 0,
        obstacles: [],
        explored_cells: [],
        coverage_percentage: 8,
        active_agents: ["drone_0", "drone_1"],
        drones: [],
        last_rewards: {},
        terminated: false,
        truncated: false,
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const client = new SwarmApiClient("http://127.0.0.1:8000", mockFetch);
  const s1 = await client.startSimulation({ grid_width: 5, grid_height: 5, num_drones: 2 });
  assert.equal(s1.lifecycle_state, "running");
  const s2 = await client.pauseSimulation();
  assert.equal(s2.lifecycle_state, "paused");
  const s3 = await client.resumeSimulation();
  assert.equal(s3.lifecycle_state, "running");
  const s4 = await client.resetSimulation({ seed: 7 });
  assert.equal(s4.lifecycle_state, "running");

  assert.deepEqual(endpoints, [
    "http://127.0.0.1:8000/simulation/start",
    "http://127.0.0.1:8000/simulation/pause",
    "http://127.0.0.1:8000/simulation/resume",
    "http://127.0.0.1:8000/simulation/reset",
  ]);
});
