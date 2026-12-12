import type {
  ObstaclePosition,
  SimulationLifecycleState,
  SimulationStartRequest,
} from "../types/simulation.ts";

export interface LifecycleControlCapabilities {
  readonly canStart: boolean;
  readonly canPause: boolean;
  readonly canResume: boolean;
  readonly canReset: boolean;
}

export interface StartFormValues {
  readonly gridWidth: number;
  readonly gridHeight: number;
  readonly numDrones: number;
  readonly maxSteps: number;
  readonly seedText: string;
  readonly obstaclesText?: string;
}

export type StartValidationResult =
  | { readonly ok: true; readonly payload: SimulationStartRequest }
  | { readonly ok: false; readonly error: string };

export function getLifecycleControlCapabilities(
  lifecycleState: SimulationLifecycleState | null,
  isBusy: boolean,
): LifecycleControlCapabilities {
  if (isBusy) {
    return {
      canStart: false,
      canPause: false,
      canResume: false,
      canReset: false,
    };
  }
  return {
    canStart: true,
    canPause: lifecycleState === "running",
    canResume: lifecycleState === "paused",
    canReset: lifecycleState !== null && lifecycleState !== "idle",
  };
}

export function validateStartFormInput(
  values: StartFormValues,
): StartValidationResult {
  const { gridWidth, gridHeight, numDrones, maxSteps, seedText } = values;

  if (!Number.isInteger(gridWidth) || gridWidth < 1 || gridWidth > 200) {
    return { ok: false, error: "Grid width must be an integer between 1 and 200." };
  }
  if (!Number.isInteger(gridHeight) || gridHeight < 1 || gridHeight > 200) {
    return { ok: false, error: "Grid height must be an integer between 1 and 200." };
  }
  if (!Number.isInteger(numDrones) || numDrones < 1 || numDrones > 50) {
    return { ok: false, error: "Drone count must be an integer between 1 and 50." };
  }
  if (numDrones > gridWidth * gridHeight) {
    return {
      ok: false,
      error: `Drone count (${numDrones}) exceeds grid capacity (${gridWidth * gridHeight}).`,
    };
  }
  if (!Number.isInteger(maxSteps) || maxSteps < 1 || maxSteps > 10000) {
    return { ok: false, error: "Max steps must be an integer between 1 and 10000." };
  }

  const trimmedSeed = seedText.trim();
  let seed: number | null = null;
  if (trimmedSeed.length > 0) {
    const parsed = Number(trimmedSeed);
    if (!Number.isInteger(parsed) || parsed < 0) {
      return { ok: false, error: "Seed must be a non-negative integer." };
    }
    seed = parsed;
  }

  const trimmedObstacles = (values.obstaclesText ?? "").trim();
  const obstacles: ObstaclePosition[] = [];
  if (trimmedObstacles.length > 0) {
    const seen = new Set<string>();
    const tokens = trimmedObstacles
      .split(/[;\n]+/)
      .map((t) => t.trim())
      .filter((t) => t.length > 0);
    for (const token of tokens) {
      const parts = token.split(",").map((p) => p.trim());
      if (parts.length !== 2) {
        return {
          ok: false,
          error: `Invalid obstacle "${token}". Use "x,y; x,y" format.`,
        };
      }
      const x = Number(parts[0]);
      const y = Number(parts[1]);
      if (!Number.isInteger(x) || !Number.isInteger(y)) {
        return {
          ok: false,
          error: `Obstacle "${token}" must use integer coordinates.`,
        };
      }
      if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) {
        return {
          ok: false,
          error: `Obstacle (${x}, ${y}) is outside the ${gridWidth}×${gridHeight} grid.`,
        };
      }
      const key = `${x},${y}`;
      if (seen.has(key)) {
        return {
          ok: false,
          error: `Duplicate obstacle coordinate (${x}, ${y}).`,
        };
      }
      seen.add(key);
      obstacles.push({ x, y });
    }
    const freeCells = gridWidth * gridHeight - obstacles.length;
    if (numDrones > freeCells) {
      return {
        ok: false,
        error: `Drone count (${numDrones}) exceeds free cells (${freeCells}) after obstacles.`,
      };
    }
  }

  return {
    ok: true,
    payload: {
      grid_width: gridWidth,
      grid_height: gridHeight,
      num_drones: numDrones,
      max_steps: maxSteps,
      seed,
      ...(obstacles.length > 0 ? { obstacles } : {}),
    },
  };
}
