import assert from "node:assert/strict";
import test from "node:test";
import {
  SwarmWebSocketClient,
  WS_READY_STATE_OPEN,
  type WebSocketLike,
} from "../src/services/wsClient.ts";
import type {
  SimulationStreamMessage,
  WebSocketConnectionStatus,
} from "../src/types/simulation.ts";

class MockWebSocket implements WebSocketLike {
  readyState = 0;
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { readonly code?: number; readonly reason?: string }) => void) | null =
    null;
  readonly sent: string[] = [];
  closeCalls = 0;

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.closeCalls += 1;
    this.readyState = 3;
  }

  triggerOpen(): void {
    this.readyState = WS_READY_STATE_OPEN;
    this.onopen?.({});
  }

  triggerMessage(data: unknown): void {
    this.onmessage?.({ data });
  }

  triggerClose(code = 1000): void {
    this.readyState = 3;
    this.onclose?.({ code });
  }
}

function makeValidStatePayload() {
  return {
    type: "state",
    state: {
      lifecycle_state: "running",
      step_count: 2,
      max_steps: 10,
      grid_width: 5,
      grid_height: 5,
      obstacle_count: 0,
      obstacles: [],
      explored_cells: [],
      coverage_percentage: 20,
      active_agents: ["drone_0"],
      drones: [{ drone_id: "drone_0", x: 1, y: 1, status: "active" }],
      last_rewards: { drone_0: 1.0 },
      terminated: false,
      truncated: false,
    },
    detail: null,
  };
}

test("connects using configured URL, avoids duplicate connections, and handles state/pong", () => {
  const createdUrls: string[] = [];
  const sockets: MockWebSocket[] = [];
  const client = new SwarmWebSocketClient("ws://127.0.0.1:8000/", (url) => {
    createdUrls.push(url);
    const ws = new MockWebSocket();
    sockets.push(ws);
    return ws;
  });

  const statuses: WebSocketConnectionStatus[] = [];
  const messages: SimulationStreamMessage[] = [];
  client.onStatus((s) => statuses.push(s));
  client.onMessage((m) => messages.push(m));

  client.connect();
  client.connect(); // duplicate connect while connecting must be ignored
  assert.deepEqual(createdUrls, ["ws://127.0.0.1:8000/ws/simulation"]);

  sockets[0].triggerOpen();
  client.connect(); // duplicate connect while connected must be ignored
  assert.equal(sockets.length, 1);
  assert.deepEqual(statuses, ["connecting", "connected"]);

  assert.equal(client.sendCommand({ action: "ping" }), true);
  assert.equal(client.sendCommand({ action: "get_state" }), true);
  assert.deepEqual(sockets[0].sent, [
    '{"action":"ping"}',
    '{"action":"get_state"}',
  ]);

  sockets[0].triggerMessage(JSON.stringify({ type: "pong", state: null, detail: null }));
  sockets[0].triggerMessage(JSON.stringify(makeValidStatePayload()));
  assert.equal(messages.length, 2);
  assert.equal(messages[0].type, "pong");
  assert.equal(messages[1].type, "state");
});

test("rejects malformed server JSON/shapes, unsupported commands, and disconnected sends", () => {
  const sockets: MockWebSocket[] = [];
  const client = new SwarmWebSocketClient("ws://127.0.0.1:8000", () => {
    const ws = new MockWebSocket();
    sockets.push(ws);
    return ws;
  });

  const errors: string[] = [];
  const messages: SimulationStreamMessage[] = [];
  client.onError((e) => errors.push(e));
  client.onMessage((m) => messages.push(m));

  // Send while disconnected
  assert.equal(client.sendCommand({ action: "ping" }), false);
  assert.equal(errors.length, 1);

  assert.throws(
    () => client.sendCommand({ action: "step" } as never),
    /Unsupported WebSocket command/,
  );

  client.connect();
  sockets[0].triggerOpen();

  sockets[0].triggerMessage("{not-json");
  sockets[0].triggerMessage(JSON.stringify({ type: "state", state: { bad: true } }));
  sockets[0].triggerMessage(
    JSON.stringify({ type: "error", state: null, detail: "invalid websocket command" }),
  );

  assert.equal(messages.length, 1);
  assert.equal(messages[0].type, "error");
  assert.deepEqual(errors, [
    "Cannot send command while WebSocket is disconnected.",
    "Received malformed WebSocket message from server.",
    "Received malformed WebSocket message from server.",
    "invalid websocket command",
  ]);
});

test("handles close codes 1008/1013, listener removal, and idempotent disconnect", () => {
  const sockets: MockWebSocket[] = [];
  const client = new SwarmWebSocketClient("ws://127.0.0.1:8000", () => {
    const ws = new MockWebSocket();
    sockets.push(ws);
    return ws;
  });

  const statuses: WebSocketConnectionStatus[] = [];
  const offStatus = client.onStatus((s) => statuses.push(s));

  client.connect();
  sockets[0].triggerClose(1008);
  assert.equal(client.connectionStatus, "error");

  client.connect();
  sockets[1].triggerClose(1013);
  assert.equal(client.connectionStatus, "error");

  offStatus();
  const countBefore = statuses.length;
  client.connect();
  sockets[2].triggerOpen();
  assert.equal(statuses.length, countBefore);

  client.disconnect();
  client.disconnect(); // idempotent second disconnect
  assert.equal(sockets[2].closeCalls, 1);
  assert.equal(client.connectionStatus, "disconnected");
});
