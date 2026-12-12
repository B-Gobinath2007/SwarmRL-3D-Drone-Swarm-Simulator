import * as THREE from "three";
import type { CellPosition } from "../types/simulation.ts";
import { cellToWorldPosition, validateGridDimensions } from "./gridGeometry.ts";

export function validateExploredCells(
  cells: readonly CellPosition[] | null | undefined,
  gridWidth: number,
  gridHeight: number,
): readonly CellPosition[] {
  validateGridDimensions(gridWidth, gridHeight);
  if (cells === null || cells === undefined) {
    throw new TypeError("Explored-cell data is missing.");
  }
  if (!Array.isArray(cells)) {
    throw new TypeError("Explored cells must be an array.");
  }

  const seen = new Set<string>();
  const validated: CellPosition[] = [];
  for (let i = 0; i < cells.length; i += 1) {
    const cell = cells[i];
    if (
      typeof cell !== "object" ||
      cell === null ||
      !Number.isInteger(cell.x) ||
      !Number.isInteger(cell.y)
    ) {
      throw new RangeError(
        `ExploredCell[${i}] must have integer x and y coordinates.`,
      );
    }
    if (cell.x < 0 || cell.x >= gridWidth || cell.y < 0 || cell.y >= gridHeight) {
      throw new RangeError(
        `ExploredCell[${i}] (${cell.x}, ${cell.y}) is outside ${gridWidth}x${gridHeight} grid.`,
      );
    }
    const key = `${cell.x},${cell.y}`;
    if (seen.has(key)) {
      throw new RangeError(
        `Duplicate explored-cell coordinate (${cell.x}, ${cell.y}).`,
      );
    }
    seen.add(key);
    validated.push({ x: cell.x, y: cell.y });
  }
  return validated;
}

/**
 * Build an instanced Three.js group for explored cells on the XZ grid.
 * Placed at y=0.005 (above the floor at y=0, below grid lines at y=0.01 and obstacles at y=0.2).
 */
export function createExploredCellsGroup(
  cells: readonly CellPosition[],
  gridWidth: number,
  gridHeight: number,
): THREE.Group {
  const validated = validateExploredCells(cells, gridWidth, gridHeight);
  const group = new THREE.Group();
  group.name = "disaster-zone-explored-cells";

  if (validated.length === 0) {
    return group;
  }

  const geometry = new THREE.PlaneGeometry(0.92, 0.92);
  geometry.rotateX(-Math.PI / 2);
  const material = new THREE.MeshBasicMaterial({
    color: 0x1d5c48,
    side: THREE.DoubleSide,
  });
  const instanced = new THREE.InstancedMesh(geometry, material, validated.length);
  instanced.name = "explored-cell-instances";

  const matrix = new THREE.Matrix4();
  for (let i = 0; i < validated.length; i += 1) {
    const [wx, , wz] = cellToWorldPosition(
      validated[i].x,
      validated[i].y,
      gridWidth,
      gridHeight,
    );
    matrix.makeTranslation(wx, 0.005, wz);
    instanced.setMatrixAt(i, matrix);
  }
  instanced.instanceMatrix.needsUpdate = true;
  instanced.computeBoundingSphere();

  group.add(instanced);
  return group;
}
