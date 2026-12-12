import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  cellToWorldPosition,
  computeGridCameraFraming,
  createDisasterGridObject,
  disposeThreeObject,
  validateGridDimensions,
} from "../src/visualization/gridGeometry.ts";

test("cellToWorldPosition maps top-left (0,0) and bottom-right consistently", () => {
  assert.deepEqual(cellToWorldPosition(0, 0, 10, 10), [-4.5, 0, -4.5]);
  assert.deepEqual(cellToWorldPosition(9, 9, 10, 10), [4.5, 0, 4.5]);
  assert.deepEqual(cellToWorldPosition(0, 0, 6, 4), [-2.5, 0, -1.5]);
  assert.deepEqual(cellToWorldPosition(5, 3, 6, 4), [2.5, 0, 1.5]);

  assert.throws(() => validateGridDimensions(0, 5), RangeError);
  assert.throws(() => validateGridDimensions(5, -1), RangeError);
  assert.throws(() => validateGridDimensions(2.5, 4), RangeError);
  assert.throws(() => cellToWorldPosition(Number.NaN, 0, 4, 4), RangeError);
});

test("computeGridCameraFraming frames rectangular grids with top-down -Z up", () => {
  const framing = computeGridCameraFraming(12, 8);
  assert.deepEqual(framing.target, [0, 0, 0]);
  assert.deepEqual(framing.up, [0, 0, -1]);
  assert.equal(framing.position[1], 12);
  assert.ok(framing.frustumHalfSpan > 6);
});

test("createDisasterGridObject builds floor + rectangular grid lines and disposes cleanly", () => {
  const grid = createDisasterGridObject(6, 4);
  assert.equal(grid instanceof THREE.Group, true);
  assert.equal(grid.children.length, 2);

  const floor = grid.getObjectByName("grid-floor") as THREE.Mesh;
  const lines = grid.getObjectByName("grid-lines") as THREE.LineSegments;
  assert.equal(floor instanceof THREE.Mesh, true);
  assert.equal(lines instanceof THREE.LineSegments, true);

  // (6 + 1) vertical lines + (4 + 1) horizontal lines = 12 segments = 24 vertices
  const posAttr = lines.geometry.getAttribute("position");
  assert.equal(posAttr.count, 24);

  disposeThreeObject(grid);
});
