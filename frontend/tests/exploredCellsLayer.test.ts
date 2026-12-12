import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { createExploredCellsGroup, validateExploredCells } from "../src/visualization/exploredCellsLayer.ts";
import { cellToWorldPosition, disposeThreeObject } from "../src/visualization/gridGeometry.ts";

test("validateExploredCells distinguishes missing, empty, valid, and invalid coordinates", () => {
  assert.throws(() => validateExploredCells(null, 5, 5), TypeError);
  assert.throws(() => validateExploredCells(undefined, 5, 5), TypeError);
  assert.deepEqual(validateExploredCells([], 5, 5), []);

  const valid = validateExploredCells(
    [
      { x: 0, y: 0 },
      { x: 3, y: 2 },
    ],
    5,
    4,
  );
  assert.equal(valid.length, 2);

  assert.throws(() => validateExploredCells([{ x: 5, y: 0 }], 5, 4), RangeError);
  assert.throws(() => validateExploredCells([{ x: 0, y: -1 }], 5, 4), RangeError);
  assert.throws(() => validateExploredCells([{ x: 1.5, y: 0 }], 5, 4), RangeError);
  assert.throws(
    () =>
      validateExploredCells(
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

test("createExploredCellsGroup maps cells via cellToWorldPosition and disposes cleanly", () => {
  const emptyGroup = createExploredCellsGroup([], 6, 4);
  assert.equal(emptyGroup.children.length, 0);

  const cells = [
    { x: 1, y: 0 },
    { x: 4, y: 2 },
  ];
  const group = createExploredCellsGroup(cells, 6, 4);
  const instanced = group.getObjectByName(
    "explored-cell-instances",
  ) as THREE.InstancedMesh;
  assert.equal(instanced instanceof THREE.InstancedMesh, true);
  assert.equal(instanced.count, 2);

  const m = new THREE.Matrix4();
  const pos = new THREE.Vector3();
  for (let i = 0; i < cells.length; i += 1) {
    instanced.getMatrixAt(i, m);
    pos.setFromMatrixPosition(m);
    const [wx, , wz] = cellToWorldPosition(cells[i].x, cells[i].y, 6, 4);
    assert.equal(pos.x, wx);
    assert.equal(pos.z, wz);
    assert.ok(pos.y > 0 && pos.y < 0.01);
  }

  disposeThreeObject(group);
});
