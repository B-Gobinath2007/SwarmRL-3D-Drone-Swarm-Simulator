import * as THREE from "three";

export {
  cellToWorldPosition,
  computeGridCameraFraming,
  createDisasterGridObject,
  disposeThreeObject,
  validateGridDimensions,
  type GridCameraFraming,
} from "./gridGeometry.ts";

export {
  createObstacleGroup,
  validateObstacles,
} from "./obstacleLayer.ts";

export {
  createExploredCellsGroup,
  validateExploredCells,
} from "./exploredCellsLayer.ts";

export {
  createDroneGroup,
  DRONE_LAYER_Y,
  getDroneStatusColor,
  MAX_SUPPORTED_DRONES,
  validateDrones,
} from "./droneLayer.ts";

export {
  computeDroneVisualOffsets,
  computeHeadingAngle,
  createQuadcopterModel,
  DRONE_THEME_COLORS,
  formatDroneLabel,
  formatHeadingDegrees,
  interpolateNumber,
  MAX_TRAIL_POINTS,
  updateTrailHistory,
  type DroneTrailHistory,
  type QuadcopterRig,
  type TrailPoint,
} from "./droneRig.ts";

export interface VisualizationEngineInfo {
  readonly renderer: "three.js";
  readonly threeRevision: string;
}

export function getVisualizationEngineInfo(): VisualizationEngineInfo {
  return {
    renderer: "three.js",
    threeRevision: THREE.REVISION,
  };
}
