import assert from "node:assert/strict";
import test from "node:test";
import {
  computeDroneVisualOffsets,
  computeHeadingAngle,
  createQuadcopterModel,
  disposeThreeObject,
  DRONE_THEME_COLORS,
  formatDroneLabel,
  formatHeadingDegrees,
  interpolateNumber,
  updateTrailHistory,
} from "../src/visualization/index.ts";

test("formatDroneLabel provides stable human-readable identifiers", () => {
  assert.equal(formatDroneLabel("drone_0"), "Drone 01");
  assert.equal(formatDroneLabel("drone_9"), "Drone 10");
  assert.equal(formatDroneLabel("drone_49"), "Drone 50");
  assert.equal(formatDroneLabel("custom_alpha"), "custom_alpha");
});

test("computeDroneVisualOffsets keeps single drones centered and separates overlapping drones deterministically", () => {
  const offsets = computeDroneVisualOffsets([
    { drone_id: "drone_0", x: 1, y: 1, status: "active" },
    { drone_id: "drone_1", x: 3, y: 4, status: "active" },
    { drone_id: "drone_2", x: 3, y: 4, status: "collided" },
  ]);

  assert.deepEqual(offsets.get("drone_0"), [0, 0]);
  const o1 = offsets.get("drone_1")!;
  const o2 = offsets.get("drone_2")!;
  assert.ok(Math.hypot(o1[0] - o2[0], o1[1] - o2[1]) > 0.2);
});

test("interpolation and heading helpers compute smooth clamped motion and cardinal angles", () => {
  assert.equal(interpolateNumber(0, 10, 0), 0);
  assert.equal(interpolateNumber(0, 10, 1), 10);
  assert.equal(interpolateNumber(0, 10, 1.5), 10);
  const mid = interpolateNumber(0, 10, 0.5);
  assert.ok(mid > 5 && mid < 10); // ease-out

  assert.equal(computeHeadingAngle(0, 0), null);
  assert.equal(formatHeadingDegrees(null), "Stationary");
  assert.equal(formatHeadingDegrees(computeHeadingAngle(1, 0)), "East (90°)");
  assert.equal(formatHeadingDegrees(computeHeadingAngle(-1, 0)), "West (270°)");
  assert.equal(formatHeadingDegrees(computeHeadingAngle(0, 1)), "South (0°)");
  assert.equal(formatHeadingDegrees(computeHeadingAngle(0, -1)), "North (180°)");
});

test("updateTrailHistory tracks distinct moves, caps length, and clears stale trails on reset", () => {
  let history = updateTrailHistory(
    {},
    [{ drone_id: "drone_0", x: 0, y: 0, status: "active" }],
    0,
    3,
  );
  assert.deepEqual(history.drone_0, [{ x: 0, y: 0 }]);

  // Duplicate position does not append
  history = updateTrailHistory(
    history,
    [{ drone_id: "drone_0", x: 0, y: 0, status: "active" }],
    1,
    3,
  );
  assert.equal(history.drone_0.length, 1);

  history = updateTrailHistory(
    history,
    [{ drone_id: "drone_0", x: 1, y: 0, status: "active" }],
    2,
    3,
  );
  history = updateTrailHistory(
    history,
    [{ drone_id: "drone_0", x: 2, y: 0, status: "active" }],
    3,
    3,
  );
  history = updateTrailHistory(
    history,
    [{ drone_id: "drone_0", x: 3, y: 0, status: "active" }],
    4,
    3,
  );
  assert.deepEqual(history.drone_0, [
    { x: 1, y: 0 },
    { x: 2, y: 0 },
    { x: 3, y: 0 },
  ]);

  // Reset clears stale trail
  history = updateTrailHistory(
    history,
    [{ drone_id: "drone_0", x: 0, y: 0, status: "active" }],
    0,
    3,
  );
  assert.deepEqual(history.drone_0, [{ x: 0, y: 0 }]);
});

test("createQuadcopterModel builds four rotors, selection ring, collision ring, and disposes cleanly", () => {
  const active = createQuadcopterModel("drone_0", "active", true);
  assert.equal(active.rotors.length, 4);
  assert.equal(active.selectionRing.visible, true);
  assert.equal(active.collisionRing.visible, false);
  assert.equal(active.bodyMaterial.color.getHex(), DRONE_THEME_COLORS.activeBody);
  disposeThreeObject(active.group);

  const collided = createQuadcopterModel("drone_1", "collided", false);
  assert.equal(collided.selectionRing.visible, false);
  assert.equal(collided.collisionRing.visible, true);
  assert.equal(collided.bodyMaterial.color.getHex(), DRONE_THEME_COLORS.collidedBody);
  disposeThreeObject(collided.group);
});
