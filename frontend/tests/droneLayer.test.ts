import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  createDisasterGridObject,
  createDroneGroup,
  createExploredCellsGroup,
  createObstacleGroup,
  DRONE_LAYER_Y,
  getDroneStatusColor,
  MAX_SUPPORTED_DRONES,
  validateDrones,
} from "../src/visualization/index.ts";
import { cellToWorldPosition, disposeThreeObject } from "../src/visualization/gridGeometry.ts";
import type { DroneStateSnapshot } from "../src/types/simulation.ts";

test("validateDrones distinguishes missing, empty, valid, duplicate, and invalid drone entries", () => {
  assert.throws(() => validateDrones(null, 10, 10), TypeError);
  assert.throws(() => validateDrones(undefined, 10, 10), TypeError);
  assert.deepEqual(validateDrones([], 10, 10), []);

  const valid = validateDrones(
    [
      { drone_id: "drone_0", x: 0, y: 0, status: "active" },
      { drone_id: "drone_1", x: 4, y: 3, status: "collided" },
    ],
    5,
    4,
  );
  assert.equal(valid.length, 2);

  // Out-of-bounds and non-integer coordinates
  assert.throws(
    () => validateDrones([{ drone_id: "drone_0", x: 5, y: 0, status: "active" }], 5, 4),
    RangeError,
  );
  assert.throws(
    () => validateDrones([{ drone_id: "drone_0", x: 0, y: -1, status: "active" }], 5, 4),
    RangeError,
  );
  assert.throws(
    () => validateDrones([{ drone_id: "drone_0", x: 1.5, y: 0, status: "active" }], 5, 4),
    RangeError,
  );

  // Empty drone_id, empty status, duplicate drone_id
  assert.throws(
    () => validateDrones([{ drone_id: "   ", x: 0, y: 0, status: "active" }], 5, 4),
    RangeError,
  );
  assert.throws(
    () => validateDrones([{ drone_id: "drone_0", x: 0, y: 0, status: "" }], 5, 4),
    RangeError,
  );
  assert.throws(
    () =>
      validateDrones(
        [
          { drone_id: "drone_0", x: 1, y: 1, status: "active" },
          { drone_id: "drone_0", x: 2, y: 2, status: "active" },
        ],
        5,
        4,
      ),
    RangeError,
  );
});

test("createDroneGroup maps single, overlapping, and 50 drones accurately and applies status colors", () => {
  const emptyGroup = createDroneGroup([], 10, 10);
  assert.equal(emptyGroup.children.length, 0);
  disposeThreeObject(emptyGroup);

  // Single drone + overlapping cell + status colors
  const drones: DroneStateSnapshot[] = [
    { drone_id: "drone_0", x: 1, y: 2, status: "active" },
    { drone_id: "drone_1", x: 1, y: 2, status: "collided" },
  ];
  const group = createDroneGroup(drones, 6, 4);
  const instanced = group.getObjectByName("drone-instances") as THREE.InstancedMesh;
  assert.equal(instanced instanceof THREE.InstancedMesh, true);
  assert.equal(instanced.count, 2);

  const m = new THREE.Matrix4();
  const pos = new THREE.Vector3();
  const color = new THREE.Color();
  const [expectedX, , expectedZ] = cellToWorldPosition(1, 2, 6, 4);

  for (let i = 0; i < drones.length; i += 1) {
    instanced.getMatrixAt(i, m);
    pos.setFromMatrixPosition(m);
    assert.equal(pos.x, expectedX);
    assert.equal(pos.z, expectedZ);
    assert.ok(Math.abs(pos.y - DRONE_LAYER_Y) < 1e-6);
    assert.ok(pos.y > 0.4);

    instanced.getColorAt(i, color);
    assert.equal(color.getHex(), getDroneStatusColor(drones[i].status));
  }
  disposeThreeObject(group);

  // Maximum 50 drones
  const fiftyDrones: DroneStateSnapshot[] = Array.from(
    { length: MAX_SUPPORTED_DRONES },
    (_, i) => ({
      drone_id: `drone_${i}`,
      x: i % 10,
      y: Math.floor(i / 10),
      status: i % 5 === 0 ? "collided" : "active",
    }),
  );
  const fiftyGroup = createDroneGroup(fiftyDrones, 10, 10);
  const fiftyInstanced = fiftyGroup.getObjectByName(
    "drone-instances",
  ) as THREE.InstancedMesh;
  assert.equal(fiftyInstanced.count, MAX_SUPPORTED_DRONES);
  disposeThreeObject(fiftyGroup);

  // Reject > 50 drones
  const fiftyOneDrones: DroneStateSnapshot[] = [
    ...fiftyDrones,
    { drone_id: "drone_50", x: 9, y: 9, status: "active" },
  ];
  assert.throws(() => createDroneGroup(fiftyOneDrones, 10, 10), RangeError);
});

test("createDroneGroup supports state updates, reset, and coexists cleanly with grid, obstacles, and explored cells", () => {
  const scene = new THREE.Scene();
  const grid = createDisasterGridObject(8, 8);
  const obstacles = createObstacleGroup([{ x: 3, y: 3 }], 8, 8);
  const explored = createExploredCellsGroup([{ x: 0, y: 0 }, { x: 1, y: 0 }], 8, 8);
  let drones = createDroneGroup(
    [{ drone_id: "drone_0", x: 0, y: 0, status: "active" }],
    8,
    8,
  );
  scene.add(grid, obstacles, explored, drones);
  assert.equal(scene.children.length, 4);

  // Update drone position after step
  scene.remove(drones);
  disposeThreeObject(drones);
  drones = createDroneGroup(
    [{ drone_id: "drone_0", x: 1, y: 0, status: "collided" }],
    8,
    8,
  );
  scene.add(drones);
  const updatedInstanced = drones.getObjectByName(
    "drone-instances",
  ) as THREE.InstancedMesh;
  const m = new THREE.Matrix4();
  const pos = new THREE.Vector3();
  updatedInstanced.getMatrixAt(0, m);
  pos.setFromMatrixPosition(m);
  const [wx, , wz] = cellToWorldPosition(1, 0, 8, 8);
  assert.equal(pos.x, wx);
  assert.equal(pos.z, wz);

  // Reset / empty drones
  scene.remove(drones);
  disposeThreeObject(drones);
  drones = createDroneGroup([], 8, 8);
  scene.add(drones);
  assert.equal(drones.children.length, 0);

  disposeThreeObject(scene);
});
