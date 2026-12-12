import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { cellToWorldPosition, disposeThreeObject } from "../src/visualization/gridGeometry.ts";
import {
  createObstacleGroup,
  validateObstacles,
} from "../src/visualization/obstacleLayer.ts";

test("validateObstacles distinguishes missing, empty, valid, and invalid coordinates", () => {
  assert.throws(() => validateObstacles(null, 5, 5), TypeError);
  assert.throws(() => validateObstacles(undefined, 5, 5), TypeError);
  assert.deepEqual(validateObstacles([], 5, 5), []);

  const valid = validateObstacles(
    [
      { x: 0, y: 0 },
      { x: 4, y: 3 },
    ],
    5,
    4,
  );
  assert.equal(valid.length, 2);

  assert.throws(() => validateObstacles([{ x: 5, y: 0 }], 5, 4), RangeError);
  assert.throws(() => validateObstacles([{ x: 0, y: -1 }], 5, 4), RangeError);
  assert.throws(() => validateObstacles([{ x: 1.5, y: 0 }], 5, 4), RangeError);
  assert.throws(
    () =>
      validateObstacles(
        [
          { x: 1, y: 1 },
          { x: 1, y: 1 },
        ],
        5,
        4,
      ),
    RangeError,
  );
});

test("createObstacleGroup maps obstacle positions via cellToWorldPosition and disposes", () => {
  const emptyGroup = createObstacleGroup([], 6, 4);
  assert.equal(emptyGroup.children.length, 0);

  const obstacles = [
    { x: 0, y: 0 },
    { x: 5, y: 3 },
  ];
  const group = createObstacleGroup(obstacles, 6, 4);
  const instanced = group.getObjectByName(
    "obstacle-instances",
  ) as THREE.InstancedMesh;
  assert.equal(instanced instanceof THREE.InstancedMesh, true);
  assert.equal(instanced.count, 2);

  const m = new THREE.Matrix4();
  const pos = new THREE.Vector3();
  for (let i = 0; i < obstacles.length; i += 1) {
    instanced.getMatrixAt(i, m);
    pos.setFromMatrixPosition(m);
    const [wx, , wz] = cellToWorldPosition(obstacles[i].x, obstacles[i].y, 6, 4);
    assert.equal(pos.x, wx);
    assert.equal(pos.z, wz);
  }

  disposeThreeObject(group);
});
