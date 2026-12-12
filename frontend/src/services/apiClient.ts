import type {
  HealthResponse,
  InferenceLoadRequest,
  InferenceStatusResponse,
  InferenceStepRequest,
  SimulationResetRequest,
  SimulationStartRequest,
  SimulationStateSnapshot,
  SimulationStepRequest,
} from "../types/simulation.ts";
import { isRecord, isSimulationStateSnapshot } from "./validation.ts";

export type ApiErrorCode = "network_error" | "invalid_response" | "http_error";

export class ApiClientError extends Error {
  readonly status: number | null;
  readonly code: ApiErrorCode;

  constructor(message: string, code: ApiErrorCode, status: number | null = null) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
  }
}

function assertHealthResponse(data: unknown): HealthResponse {
  if (
    !isRecord(data) ||
    data.status !== "ok" ||
    typeof data.service !== "string" ||
    typeof data.version !== "string" ||
    typeof data.max_drones !== "number"
  ) {
    throw new ApiClientError(
      "Received unexpected health response format from backend.",
      "invalid_response",
    );
  }
  return data as unknown as HealthResponse;
}

function assertSimulationStateSnapshot(data: unknown): SimulationStateSnapshot {
  if (!isSimulationStateSnapshot(data)) {
    throw new ApiClientError(
      "Received unexpected simulation state format from backend.",
      "invalid_response",
    );
  }
  return data;
}

function assertInferenceStatusResponse(data: unknown): InferenceStatusResponse {
  if (
    !isRecord(data) ||
    typeof data.loaded !== "boolean" ||
    typeof data.is_trained !== "boolean" ||
    typeof data.checkpoint_loaded !== "boolean" ||
    (data.actor_hidden_dim !== null && typeof data.actor_hidden_dim !== "number")
  ) {
    throw new ApiClientError(
      "Received unexpected inference status format from backend.",
      "invalid_response",
    );
  }
  return data as unknown as InferenceStatusResponse;
}

export class SwarmApiClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch;

  constructor(
    baseUrl: string,
    fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init),
  ) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.fetchImpl = fetchImpl;
  }

  private async request<T>(
    path: string,
    init: RequestInit,
    validator: (data: unknown) => T,
  ): Promise<T> {
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        ...init,
        headers: {
          Accept: "application/json",
          ...(init.body !== undefined ? { "Content-Type": "application/json" } : {}),
          ...(init.headers ?? {}),
        },
      });
    } catch {
      throw new ApiClientError(
        "Unable to reach the SwarmRL backend service.",
        "network_error",
      );
    }

    let parsedBody: unknown = null;
    const rawText = await response.text();
    if (rawText.length > 0) {
      try {
        parsedBody = JSON.parse(rawText);
      } catch {
        if (!response.ok) {
          throw new ApiClientError(
            `Backend request failed with HTTP ${response.status}.`,
            "http_error",
            response.status,
          );
        }
        throw new ApiClientError(
          "Backend returned invalid JSON.",
          "invalid_response",
          response.status,
        );
      }
    }

    if (!response.ok) {
      const detail =
        isRecord(parsedBody) && typeof parsedBody.detail === "string"
          ? parsedBody.detail
          : `Backend request failed with HTTP ${response.status}.`;
      throw new ApiClientError(detail, "http_error", response.status);
    }

    return validator(parsedBody);
  }

  getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    return this.request("/health", { method: "GET", signal }, assertHealthResponse);
  }

  getSimulationState(signal?: AbortSignal): Promise<SimulationStateSnapshot> {
    return this.request(
      "/simulation/state",
      { method: "GET", signal },
      assertSimulationStateSnapshot,
    );
  }

  startSimulation(
    payload: SimulationStartRequest = {},
    signal?: AbortSignal,
  ): Promise<SimulationStateSnapshot> {
    return this.request(
      "/simulation/start",
      { method: "POST", body: JSON.stringify(payload), signal },
      assertSimulationStateSnapshot,
    );
  }

  pauseSimulation(signal?: AbortSignal): Promise<SimulationStateSnapshot> {
    return this.request(
      "/simulation/pause",
      { method: "POST", signal },
      assertSimulationStateSnapshot,
    );
  }

  resumeSimulation(signal?: AbortSignal): Promise<SimulationStateSnapshot> {
    return this.request(
      "/simulation/resume",
      { method: "POST", signal },
      assertSimulationStateSnapshot,
    );
  }

  resetSimulation(
    payload: SimulationResetRequest = {},
    signal?: AbortSignal,
  ): Promise<SimulationStateSnapshot> {
    return this.request(
      "/simulation/reset",
      { method: "POST", body: JSON.stringify(payload), signal },
      assertSimulationStateSnapshot,
    );
  }

  stepSimulation(
    payload: SimulationStepRequest,
    signal?: AbortSignal,
  ): Promise<SimulationStateSnapshot> {
    return this.request(
      "/simulation/step",
      { method: "POST", body: JSON.stringify(payload), signal },
      assertSimulationStateSnapshot,
    );
  }

  getInferenceStatus(signal?: AbortSignal): Promise<InferenceStatusResponse> {
    return this.request(
      "/simulation/inference/status",
      { method: "GET", signal },
      assertInferenceStatusResponse,
    );
  }

  loadInferenceCheckpoint(
    payload: InferenceLoadRequest,
    signal?: AbortSignal,
  ): Promise<InferenceStatusResponse> {
    return this.request(
      "/simulation/inference/load",
      { method: "POST", body: JSON.stringify(payload), signal },
      assertInferenceStatusResponse,
    );
  }

  stepInference(
    payload: InferenceStepRequest = {},
    signal?: AbortSignal,
  ): Promise<SimulationStateSnapshot> {
    return this.request(
      "/simulation/inference/step",
      { method: "POST", body: JSON.stringify(payload), signal },
      assertSimulationStateSnapshot,
    );
  }
}
