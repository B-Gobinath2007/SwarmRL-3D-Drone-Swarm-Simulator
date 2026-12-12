export type SimulationLifecycleState = "idle" | "running" | "paused" | "ended";

export interface CellPosition {
  readonly x: number;
  readonly y: number;
}

export type ObstaclePosition = CellPosition;

export interface DroneStateSnapshot {
  readonly drone_id: string;
  readonly x: number;
  readonly y: number;
  readonly status: string;
}

export interface SimulationStateSnapshot {
  readonly lifecycle_state: SimulationLifecycleState;
  readonly step_count: number;
  readonly max_steps: number | null;
  readonly grid_width: number | null;
  readonly grid_height: number | null;
  readonly obstacle_count: number;
  readonly obstacles: readonly ObstaclePosition[];
  readonly explored_cells: readonly CellPosition[];
  readonly coverage_percentage: number;
  readonly active_agents: readonly string[];
  readonly drones: readonly DroneStateSnapshot[];
  readonly last_rewards: Readonly<Record<string, number>>;
  readonly terminated: boolean;
  readonly truncated: boolean;
}

export interface HealthResponse {
  readonly status: "ok";
  readonly service: string;
  readonly version: string;
  readonly max_drones: number;
}

export type WebSocketConnectionStatus =
  | "disconnected"
  | "connecting"
  | "connected"
  | "error";

export type WebSocketClientCommand =
  | { readonly action: "get_state" }
  | { readonly action: "ping" };

export type SimulationStreamMessage =
  | {
      readonly type: "state";
      readonly state: SimulationStateSnapshot;
      readonly detail: null;
    }
  | {
      readonly type: "pong";
      readonly state: null;
      readonly detail: null;
    }
  | {
      readonly type: "error";
      readonly state: null;
      readonly detail: string;
    };

export interface SimulationStartRequest {
  readonly grid_width?: number;
  readonly grid_height?: number;
  readonly num_drones?: number;
  readonly max_steps?: number;
  readonly seed?: number | null;
  readonly obstacles?: readonly ObstaclePosition[];
}

export interface SimulationResetRequest {
  readonly seed?: number | null;
}

export interface SimulationStepRequest {
  readonly actions: Readonly<Record<string, number>>;
}

export interface InferenceLoadRequest {
  readonly checkpoint_path: string;
  readonly expected_metadata?: Readonly<Record<string, string>> | null;
}

export interface InferenceStepRequest {
  readonly deterministic?: boolean;
}

export interface InferenceStatusResponse {
  readonly loaded: boolean;
  readonly is_trained: boolean;
  readonly actor_hidden_dim: number | null;
  readonly checkpoint_loaded: boolean;
}
