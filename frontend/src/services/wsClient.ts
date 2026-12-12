import type {
  SimulationStreamMessage,
  WebSocketClientCommand,
  WebSocketConnectionStatus,
} from "../types/simulation.ts";
import { isRecord, isSimulationStateSnapshot } from "./validation.ts";

export const WS_READY_STATE_OPEN = 1;

export interface WebSocketLike {
  readonly readyState: number;
  onopen: ((event: unknown) => void) | null;
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  onerror: ((event: unknown) => void) | null;
  onclose: ((event: { readonly code?: number; readonly reason?: string }) => void) | null;
  send(data: string): void;
  close(code?: number, reason?: string): void;
}

export type WebSocketFactory = (url: string) => WebSocketLike;
export type MessageListener = (message: SimulationStreamMessage) => void;
export type StatusListener = (
  status: WebSocketConnectionStatus,
  detail?: string,
) => void;
export type ErrorListener = (detail: string) => void;

export function parseSimulationStreamMessage(
  rawData: unknown,
): SimulationStreamMessage | null {
  if (typeof rawData !== "string") {
    return null;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawData);
  } catch {
    return null;
  }
  if (!isRecord(parsed) || typeof parsed.type !== "string") {
    return null;
  }

  if (parsed.type === "state") {
    if (!isSimulationStateSnapshot(parsed.state)) {
      return null;
    }
    return {
      type: "state",
      state: parsed.state,
      detail: null,
    };
  }

  if (parsed.type === "pong") {
    if (parsed.state !== null && parsed.state !== undefined) {
      return null;
    }
    return {
      type: "pong",
      state: null,
      detail: null,
    };
  }

  if (parsed.type === "error") {
    if (typeof parsed.detail !== "string" || parsed.detail.length === 0) {
      return null;
    }
    return {
      type: "error",
      state: null,
      detail: parsed.detail,
    };
  }

  return null;
}

function defaultWebSocketFactory(url: string): WebSocketLike {
  return new WebSocket(url) as unknown as WebSocketLike;
}

export class SwarmWebSocketClient {
  private readonly wsUrl: string;
  private readonly factory: WebSocketFactory;
  private socket: WebSocketLike | null = null;
  private status: WebSocketConnectionStatus = "disconnected";
  private readonly messageListeners = new Set<MessageListener>();
  private readonly statusListeners = new Set<StatusListener>();
  private readonly errorListeners = new Set<ErrorListener>();

  constructor(wsBaseUrl: string, factory: WebSocketFactory = defaultWebSocketFactory) {
    const normalized = wsBaseUrl.replace(/\/+$/, "");
    this.wsUrl = `${normalized}/ws/simulation`;
    this.factory = factory;
  }

  get url(): string {
    return this.wsUrl;
  }

  get connectionStatus(): WebSocketConnectionStatus {
    return this.status;
  }

  onMessage(listener: MessageListener): () => void {
    this.messageListeners.add(listener);
    return () => {
      this.messageListeners.delete(listener);
    };
  }

  onStatus(listener: StatusListener): () => void {
    this.statusListeners.add(listener);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  onError(listener: ErrorListener): () => void {
    this.errorListeners.add(listener);
    return () => {
      this.errorListeners.delete(listener);
    };
  }

  private setStatus(next: WebSocketConnectionStatus, detail?: string): void {
    this.status = next;
    for (const listener of [...this.statusListeners]) {
      listener(next, detail);
    }
  }

  private emitError(detail: string): void {
    for (const listener of [...this.errorListeners]) {
      listener(detail);
    }
  }

  connect(): void {
    if (
      this.socket !== null &&
      (this.status === "connecting" || this.status === "connected")
    ) {
      return;
    }

    this.setStatus("connecting");
    let socket: WebSocketLike;
    try {
      socket = this.factory(this.wsUrl);
    } catch {
      this.socket = null;
      this.setStatus("error", "Unable to open WebSocket connection.");
      this.emitError("Unable to open WebSocket connection.");
      return;
    }

    this.socket = socket;

    socket.onopen = () => {
      if (this.socket !== socket) {
        return;
      }
      this.setStatus("connected");
    };

    socket.onmessage = (event) => {
      if (this.socket !== socket) {
        return;
      }
      const message = parseSimulationStreamMessage(event.data);
      if (message === null) {
        this.emitError("Received malformed WebSocket message from server.");
        return;
      }
      if (message.type === "error") {
        this.emitError(message.detail);
      }
      for (const listener of [...this.messageListeners]) {
        listener(message);
      }
    };

    socket.onerror = () => {
      if (this.socket !== socket) {
        return;
      }
      this.setStatus("error", "WebSocket transport error.");
      this.emitError("WebSocket transport error.");
    };

    socket.onclose = (event) => {
      if (this.socket !== socket) {
        return;
      }
      this.detachSocket(socket);
      this.socket = null;
      const code = typeof event?.code === "number" ? event.code : undefined;
      if (code === 1008) {
        this.setStatus("error", "WebSocket rejected by origin policy (1008).");
        this.emitError("WebSocket rejected by origin policy (1008).");
        return;
      }
      if (code === 1013) {
        this.setStatus("error", "WebSocket connection limit reached (1013).");
        this.emitError("WebSocket connection limit reached (1013).");
        return;
      }
      this.setStatus("disconnected");
    };
  }

  sendCommand(command: WebSocketClientCommand): boolean {
    if (command.action !== "get_state" && command.action !== "ping") {
      throw new TypeError(`Unsupported WebSocket command: ${String((command as { action?: unknown }).action)}`);
    }
    if (
      this.socket === null ||
      this.status !== "connected" ||
      this.socket.readyState !== WS_READY_STATE_OPEN
    ) {
      this.emitError("Cannot send command while WebSocket is disconnected.");
      return false;
    }
    try {
      this.socket.send(JSON.stringify({ action: command.action }));
      return true;
    } catch {
      this.emitError("Failed to send WebSocket command.");
      return false;
    }
  }

  disconnect(): void {
    const current = this.socket;
    if (current === null) {
      if (this.status !== "disconnected") {
        this.setStatus("disconnected");
      }
      return;
    }
    this.detachSocket(current);
    this.socket = null;
    try {
      current.close(1000, "client disconnect");
    } catch {
      // Ignore close errors during idempotent cleanup
    }
    this.setStatus("disconnected");
  }

  private detachSocket(socket: WebSocketLike): void {
    socket.onopen = null;
    socket.onmessage = null;
    socket.onerror = null;
    socket.onclose = null;
  }
}
