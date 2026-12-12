import * as THREE from "three";
import type { DroneStateSnapshot } from "../types/simulation.ts";
import { cellToWorldPosition, validateGridDimensions } from "./gridGeometry.ts";

export const MAX_SUPPORTED_DRONES = 50;
export const DRONE_LAYER_Y = 0.55;

const DRONE_STATUS_COLORS = {
  active: 0x38bdf8,
  collided: 0xef4444,
  fallback: 0x94a3b8,
} as const;

export function getDroneStatusColor(status: string): number {
  if (status === "active") {
    return DRONE_STATUS_COLORS.active;
  }
  if (status === "collided") {
    return DRONE_STATUS_COLORS.collided;
  }
  return DRONE_STATUS_COLORS.fallback;
}

export function validateDrones(
  drones: readonly DroneStateSnapshot[] | null | undefined,
  gridWidth: number,
  gridHeight: number,
  maxDrones: number = MAX_SUPPORTED_DRONES,
): readonly DroneStateSnapshot[] {
  validateGridDimensions(gridWidth, gridHeight);
  if (drones === null || drones === undefined) {
    throw new TypeError("Drone data is missing.");
  }
  if (!Array.isArray(drones)) {
    throw new TypeError("Drones must be an array.");
  }
  if (!Number.isInteger(maxDrones) || maxDrones < 1) {
    throw new RangeError(`maxDrones must be a positive integer, got ${maxDrones}.`);
  }
  if (drones.length > maxDrones) {
    throw new RangeError(
      `Drone count (${drones.length}) exceeds maximum supported (${maxDrones}).`,
    );
  }

  const seenIds = new Set<string>();
  const validated: DroneStateSnapshot[] = [];
  for (let i = 0; i < drones.length; i += 1) {
    const drone = drones[i];
    if (typeof drone !== "object" || drone === null) {
      throw new RangeError(`Drone[${i}] must be a non-null object.`);
    }
    if (typeof drone.drone_id !== "string" || drone.drone_id.trim().length === 0) {
      throw new RangeError(`Drone[${i}] must have a non-empty string drone_id.`);
    }
    if (seenIds.has(drone.drone_id)) {
      throw new RangeError(`Duplicate drone_id "${drone.drone_id}".`);
    }
    if (!Number.isInteger(drone.x) || !Number.isInteger(drone.y)) {
      throw new RangeError(
        `Drone "${drone.drone_id}" must have integer x and y coordinates.`,
      );
    }
    if (
      drone.x < 0 ||
      drone.x >= gridWidth ||
      drone.y < 0 ||
      drone.y >= gridHeight
    ) {
      throw new RangeError(
        `Drone "${drone.drone_id}" (${drone.x}, ${drone.y}) is outside ${gridWidth}x${gridHeight} grid.`,
      );
    }
    if (typeof drone.status !== "string" || drone.status.trim().length === 0) {
      throw new RangeError(
        `Drone "${drone.drone_id}" must have a non-empty string status.`,
      );
    }

    seenIds.add(drone.drone_id);
    validated.push({
      drone_id: drone.drone_id,
      x: drone.x,
      y: drone.y,
      status: drone.status,
    });
  }
  return validated;
}

/**
 * Build an instanced Three.js group for validated drones on the XZ grid.
 * Placed at y=0.55 (above floor y=0, explored cells y=0.005, grid lines y=0.01, and obstacles y<=0.4).
 */
export function createDroneGroup(
  drones: readonly DroneStateSnapshot[],
  gridWidth: number,
  gridHeight: number,
): THREE.Group {
  const validated = validateDrones(drones, gridWidth, gridHeight);
  const group = new THREE.Group();
  group.name = "disaster-zone-drones";

  if (validated.length === 0) {
    return group;
  }

  const geometry = new THREE.CylinderGeometry(0.28, 0.28, 0.18, 20);
  const material = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const instanced = new THREE.InstancedMesh(geometry, material, validated.length);
  instanced.name = "drone-instances";

  const matrix = new THREE.Matrix4();
  const color = new THREE.Color();
  for (let i = 0; i < validated.length; i += 1) {
    const [wx, , wz] = cellToWorldPosition(
      validated[i].x,
      validated[i].y,
      gridWidth,
      gridHeight,
    );
    matrix.makeTranslation(wx, DRONE_LAYER_Y, wz);
    instanced.setMatrixAt(i, matrix);
    color.setHex(getDroneStatusColor(validated[i].status));
    instanced.setColorAt(i, color);
  }
  instanced.instanceMatrix.needsUpdate = true;
  if (instanced.instanceColor !== null) {
    instanced.instanceColor.needsUpdate = true;
  }
  instanced.computeBoundingSphere();

  group.add(instanced);
  return group;
}
