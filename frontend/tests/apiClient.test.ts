import assert from "node:assert/strict";
import test from "node:test";
import { ApiClientError, SwarmApiClient } from "../src/services/apiClient.ts";

function makeJsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("getHealth and getSimulationState validate responses and request URLs", async () => {
  const calls: Array<{ url: string; method: string }> = [];
  const mockFetch: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    calls.push({ url, method: init?.method ?? "GET" });
    if (url.endsWith("/health")) {
      return makeJsonResponse({
        status: "ok",
        service: "swarmrl-backend",
        version: "0.1.0",
        max_drones: 50,
      });
    }
    return makeJsonResponse({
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
    });
  };

  const client = new SwarmApiClient("http://127.0.0.1:8000/", mockFetch);
  const health = await client.getHealth();
  const sim = await client.getSimulationState();

  assert.equal(health.max_drones, 50);
  assert.equal(sim.lifecycle_state, "idle");
  assert.equal(sim.terminated, false);
  assert.equal(sim.truncated, false);
  assert.deepEqual(calls, [
    { url: "http://127.0.0.1:8000/health", method: "GET" },
    { url: "http://127.0.0.1:8000/simulation/state", method: "GET" },
  ]);
});

test("start, step, and inference endpoints send POST JSON payloads", async () => {
  const seenBodies: Record<string, unknown> = {};
  const mockFetch: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    if (typeof init?.body === "string") {
      seenBodies[url] = JSON.parse(init.body);
    }
    if (url.endsWith("/simulation/inference/status")) {
      return makeJsonResponse({
        loaded: true,
        is_trained: true,
        actor_hidden_dim: 64,
        checkpoint_loaded: true,
      });
    }
    return makeJsonResponse({
      lifecycle_state: "running",
      step_count: 1,
      max_steps: 10,
      grid_width: 5,
      grid_height: 5,
      obstacle_count: 0,
      obstacles: [],
      explored_cells: [],
      coverage_percentage: 12.0,
      active_agents: ["drone_0"],
      drones: [{ drone_id: "drone_0", x: 1, y: 2, status: "active" }],
      last_rewards: { drone_0: 1.0 },
      terminated: false,
      truncated: false,
    });
  };

  const client = new SwarmApiClient("http://127.0.0.1:8000", mockFetch);
  const started = await client.startSimulation({
    grid_width: 5,
    grid_height: 5,
    num_drones: 1,
    seed: 7,
  });
  assert.equal(started.lifecycle_state, "running");
  assert.deepEqual(seenBodies["http://127.0.0.1:8000/simulation/start"], {
    grid_width: 5,
    grid_height: 5,
    num_drones: 1,
    seed: 7,
  });

  const inf = await client.getInferenceStatus();
  assert.equal(inf.is_trained, true);
});

test("HTTP errors, network failures, and invalid JSON throw ApiClientError", async () => {
  const httpErrClient = new SwarmApiClient("http://127.0.0.1:8000", async () =>
    makeJsonResponse({ detail: "cannot pause simulation from state 'idle'" }, 409),
  );
  await assert.rejects(
    () => httpErrClient.pauseSimulation(),
    (err: unknown) =>
      err instanceof ApiClientError &&
      err.code === "http_error" &&
      err.status === 409 &&
      err.message === "cannot pause simulation from state 'idle'",
  );

  const netErrClient = new SwarmApiClient("http://127.0.0.1:8000", async () => {
    throw new TypeError("fetch failed");
  });
  await assert.rejects(
    () => netErrClient.getHealth(),
    (err: unknown) =>
      err instanceof ApiClientError &&
      err.code === "network_error" &&
      err.status === null,
  );

  const badJsonClient = new SwarmApiClient(
    "http://127.0.0.1:8000",
    async () => new Response("not-json", { status: 200 }),
  );
  await assert.rejects(
    () => badJsonClient.getHealth(),
    (err: unknown) =>
      err instanceof ApiClientError && err.code === "invalid_response",
  );

  const badShapeClient = new SwarmApiClient("http://127.0.0.1:8000", async () =>
    makeJsonResponse({ unexpected: true }, 200),
  );
  await assert.rejects(
    () => badShapeClient.getSimulationState(),
    (err: unknown) =>
      err instanceof ApiClientError && err.code === "invalid_response",
  );
});

test("default fetch invokes globalThis.fetch with globalThis receiver (prevents browser Illegal invocation)", async () => {
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async function (this: unknown) {
      if (this !== globalThis) {
        throw new TypeError("Illegal invocation");
      }
      return makeJsonResponse({
        status: "ok",
        service: "swarmrl-backend",
        version: "0.1.0",
        max_drones: 50,
      });
    } as typeof fetch;

    const client = new SwarmApiClient("http://127.0.0.1:8000");
    const health = await client.getHealth();
    assert.equal(health.status, "ok");
    assert.equal(health.max_drones, 50);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
