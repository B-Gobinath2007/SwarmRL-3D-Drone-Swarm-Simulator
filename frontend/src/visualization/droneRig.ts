import * as THREE from "three";
import type { DroneStateSnapshot } from "../types/simulation.ts";

export const DRONE_THEME_COLORS = {
  activeBody: 0x2563eb,
  activeAccent: 0x7c3aed,
  collidedBody: 0xdc2626,
  fallbackBody: 0x64748b,
  selectedRing: 0xeab308,
  collisionRing: 0xdc2626,
  arm: 0x334155,
  rotor: 0x1e293b,
  nose: 0x7c3aed,
  trailActive: 0x2563eb,
  trailSelected: 0x7c3aed,
  trailCollided: 0xdc2626,
} as const;

export const MAX_TRAIL_POINTS = 12;

export interface TrailPoint {
  readonly x: number;
  readonly y: number;
}

export type DroneTrailHistory = Readonly<Record<string, readonly TrailPoint[]>>;

export function formatDroneLabel(droneId: string): string {
  const match = /^drone_(\d+)$/.exec(droneId);
  if (match !== null) {
    const index = Number(match[1]) + 1;
    return `Drone ${String(index).padStart(2, "0")}`;
  }
  return droneId;
}

export function getQuadcopterBodyColor(status: string): number {
  if (status === "active") {
    return DRONE_THEME_COLORS.activeBody;
  }
  if (status === "collided") {
    return DRONE_THEME_COLORS.collidedBody;
  }
  return DRONE_THEME_COLORS.fallbackBody;
}

/**
 * Compute deterministic small visual XZ offsets for drones that occupy the same
 * logical grid cell, without altering their authoritative coordinates.
 */
export function computeDroneVisualOffsets(
  drones: readonly DroneStateSnapshot[],
): Map<string, readonly [number, number]> {
  const buckets = new Map<string, DroneStateSnapshot[]>();
  for (const drone of drones) {
    const key = `${drone.x},${drone.y}`;
    const list = buckets.get(key) ?? [];
    list.push(drone);
    buckets.set(key, list);
  }

  const offsets = new Map<string, readonly [number, number]>();
  for (const group of buckets.values()) {
    if (group.length === 1) {
      offsets.set(group[0].drone_id, [0, 0]);
      continue;
    }
    const radius = Math.min(0.28, 0.14 + group.length * 0.03);
    for (let i = 0; i < group.length; i += 1) {
      const angle = (i / group.length) * Math.PI * 2;
      offsets.set(group[i].drone_id, [
        Math.cos(angle) * radius,
        Math.sin(angle) * radius,
      ]);
    }
  }
  return offsets;
}

export function interpolateNumber(from: number, to: number, alpha: number): number {
  const clamped = Math.max(0, Math.min(1, alpha));
  const eased = 1 - (1 - clamped) * (1 - clamped);
  return from + (to - from) * eased;
}

export function computeHeadingAngle(dx: number, dz: number): number | null {
  if (Math.hypot(dx, dz) < 1e-4) {
    return null;
  }
  // Three.js rotation.y: 0 faces +Z, PI/2 faces +X
  return Math.atan2(dx, dz);
}

export function formatHeadingDegrees(headingRad: number | null): string {
  if (headingRad === null || !Number.isFinite(headingRad)) {
    return "Stationary";
  }
  const deg = Math.round(((headingRad * 180) / Math.PI + 360) % 360);
  if (deg === 0 || deg === 360) return "South (0°)";
  if (deg === 90) return "East (90°)";
  if (deg === 180) return "North (180°)";
  if (deg === 270) return "West (270°)";
  return `${deg}°`;
}

export function updateTrailHistory(
  prev: DroneTrailHistory,
  drones: readonly DroneStateSnapshot[],
  stepCount: number,
  maxPoints: number = MAX_TRAIL_POINTS,
): DroneTrailHistory {
  if (drones.length === 0 || stepCount === 0) {
    const fresh: Record<string, readonly TrailPoint[]> = {};
    for (const drone of drones) {
      fresh[drone.drone_id] = [{ x: drone.x, y: drone.y }];
    }
    return fresh;
  }

  const next: Record<string, readonly TrailPoint[]> = {};
  for (const drone of drones) {
    const existing = prev[drone.drone_id] ?? [];
    const last = existing[existing.length - 1];
    if (last !== undefined && last.x === drone.x && last.y === drone.y) {
      next[drone.drone_id] = existing;
    } else {
      const updated = [...existing, { x: drone.x, y: drone.y }];
      next[drone.drone_id] =
        updated.length > maxPoints ? updated.slice(updated.length - maxPoints) : updated;
    }
  }
  return next;
}

export interface QuadcopterRig {
  readonly group: THREE.Group;
  readonly bodyMaterial: THREE.MeshStandardMaterial;
  readonly selectionRing: THREE.Mesh;
  readonly collisionRing: THREE.Mesh;
  readonly rotors: readonly THREE.Group[];
}

/**
 * Create a lightweight, recognizable 3D quadcopter model with body, forward nose,
 * four arms, rotor hubs, spinning blades, and selection/collision rings.
 */
export function createQuadcopterModel(
  droneId: string,
  status: string,
  selected: boolean,
): QuadcopterRig {
  const group = new THREE.Group();
  group.name = `quadcopter-${droneId}`;

  const bodyMaterial = new THREE.MeshStandardMaterial({
    color: getQuadcopterBodyColor(status),
    roughness: 0.35,
    metalness: 0.15,
  });
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.28, 0.08, 0.34),
    bodyMaterial,
  );
  body.name = "drone-body";
  body.position.y = 0.04;
  group.add(body);

  // Purple top canopy
  const canopy = new THREE.Mesh(
    new THREE.CylinderGeometry(0.09, 0.12, 0.05, 12),
    new THREE.MeshStandardMaterial({
      color: DRONE_THEME_COLORS.activeAccent,
      roughness: 0.4,
      metalness: 0.1,
    }),
  );
  canopy.position.y = 0.1;
  group.add(canopy);

  // Forward nose indicator (+Z direction)
  const nose = new THREE.Mesh(
    new THREE.ConeGeometry(0.06, 0.12, 8),
    new THREE.MeshStandardMaterial({
      color: DRONE_THEME_COLORS.selectedRing,
      roughness: 0.35,
    }),
  );
  nose.rotation.x = Math.PI / 2;
  nose.position.set(0, 0.04, 0.22);
  group.add(nose);

  const armMaterial = new THREE.MeshStandardMaterial({
    color: DRONE_THEME_COLORS.arm,
    roughness: 0.5,
  });
  const hubMaterial = new THREE.MeshStandardMaterial({
    color: DRONE_THEME_COLORS.activeAccent,
    roughness: 0.4,
  });
  const bladeMaterial = new THREE.MeshBasicMaterial({
    color: DRONE_THEME_COLORS.rotor,
    transparent: true,
    opacity: 0.85,
  });

  const armCorners: readonly [number, number][] = [
    [0.24, 0.24],
    [-0.24, 0.24],
    [0.24, -0.24],
    [-0.24, -0.24],
  ];
  const rotors: THREE.Group[] = [];

  for (let i = 0; i < armCorners.length; i += 1) {
    const [cx, cz] = armCorners[i];
    const arm = new THREE.Mesh(
      new THREE.BoxGeometry(0.045, 0.03, 0.34),
      armMaterial,
    );
    arm.position.set(cx * 0.5, 0.03, cz * 0.5);
    arm.rotation.y = Math.atan2(cx, cz);
    group.add(arm);

    const hub = new THREE.Mesh(
      new THREE.CylinderGeometry(0.035, 0.04, 0.05, 10),
      hubMaterial,
    );
    hub.position.set(cx, 0.06, cz);
    group.add(hub);

    const rotor = new THREE.Group();
    rotor.name = `rotor-${i}`;
    rotor.position.set(cx, 0.095, cz);

    const bladeA = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, 0.012, 0.028),
      bladeMaterial,
    );
    const bladeB = new THREE.Mesh(
      new THREE.BoxGeometry(0.028, 0.012, 0.24),
      bladeMaterial,
    );
    rotor.add(bladeA, bladeB);
    group.add(rotor);
    rotors.push(rotor);
  }

  // Yellow selection ring
  const selectionRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.42, 0.03, 8, 28),
    new THREE.MeshBasicMaterial({ color: DRONE_THEME_COLORS.selectedRing }),
  );
  selectionRing.name = "selection-ring";
  selectionRing.rotation.x = Math.PI / 2;
  selectionRing.position.y = -0.02;
  selectionRing.visible = selected;
  group.add(selectionRing);

  // Red collision danger ring
  const collisionRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.38, 0.035, 8, 28),
    new THREE.MeshBasicMaterial({ color: DRONE_THEME_COLORS.collisionRing }),
  );
  collisionRing.name = "collision-ring";
  collisionRing.rotation.x = Math.PI / 2;
  collisionRing.position.y = 0.0;
  collisionRing.visible = status === "collided";
  group.add(collisionRing);

  return { group, bodyMaterial, selectionRing, collisionRing, rotors };
}
