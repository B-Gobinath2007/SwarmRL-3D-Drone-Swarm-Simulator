import * as THREE from "three";
import type { ObstaclePosition } from "../types/simulation.ts";
import { cellToWorldPosition, validateGridDimensions } from "./gridGeometry.ts";

export function validateObstacles(
  obstacles: readonly ObstaclePosition[] | null | undefined,
  gridWidth: number,
  gridHeight: number,
): readonly ObstaclePosition[] {
  validateGridDimensions(gridWidth, gridHeight);
  if (obstacles === null || obstacles === undefined) {
    throw new TypeError("Obstacle data is missing.");
  }
  if (!Array.isArray(obstacles)) {
    throw new TypeError("Obstacles must be an array.");
  }

  const seen = new Set<string>();
  const validated: ObstaclePosition[] = [];
  for (let i = 0; i < obstacles.length; i += 1) {
    const obs = obstacles[i];
    if (
      typeof obs !== "object" ||
      obs === null ||
      !Number.isInteger(obs.x) ||
      !Number.isInteger(obs.y)
    ) {
      throw new RangeError(`Obstacle[${i}] must have integer x and y coordinates.`);
    }
    if (obs.x < 0 || obs.x >= gridWidth || obs.y < 0 || obs.y >= gridHeight) {
      throw new RangeError(
        `Obstacle[${i}] (${obs.x}, ${obs.y}) is outside ${gridWidth}x${gridHeight} grid.`,
      );
    }
    const key = `${obs.x},${obs.y}`;
    if (seen.has(key)) {
      throw new RangeError(`Duplicate obstacle coordinate (${obs.x}, ${obs.y}).`);
    }
    seen.add(key);
    validated.push({ x: obs.x, y: obs.y });
  }
  return validated;
}

/**
 * Build an instanced Three.js group for validated obstacle cells on the XZ grid.
 */
export function createObstacleGroup(
  obstacles: readonly ObstaclePosition[],
  gridWidth: number,
  gridHeight: number,
): THREE.Group {
  const validated = validateObstacles(obstacles, gridWidth, gridHeight);
  const group = new THREE.Group();
  group.name = "disaster-zone-obstacles";

  if (validated.length === 0) {
    return group;
  }

  const geometry = new THREE.BoxGeometry(0.84, 0.4, 0.84);
  const material = new THREE.MeshBasicMaterial({ color: 0xc95b2b });
  const instanced = new THREE.InstancedMesh(geometry, material, validated.length);
  instanced.name = "obstacle-instances";

  const matrix = new THREE.Matrix4();
  for (let i = 0; i < validated.length; i += 1) {
    const [wx, , wz] = cellToWorldPosition(
      validated[i].x,
      validated[i].y,
      gridWidth,
      gridHeight,
    );
    matrix.makeTranslation(wx, 0.2, wz);
    instanced.setMatrixAt(i, matrix);
  }
  instanced.instanceMatrix.needsUpdate = true;
  instanced.computeBoundingSphere();

  group.add(instanced);
  return group;
}
