import * as THREE from "three";

export interface GridCameraFraming {
  readonly position: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly up: readonly [number, number, number];
  readonly frustumHalfSpan: number;
}

export function validateGridDimensions(
  gridWidth: number,
  gridHeight: number,
): void {
  if (
    !Number.isInteger(gridWidth) ||
    !Number.isInteger(gridHeight) ||
    gridWidth < 1 ||
    gridHeight < 1
  ) {
    throw new RangeError(
      `Grid dimensions must be positive integers, got ${gridWidth}x${gridHeight}`,
    );
  }
}

/**
 * Map a backend top-left (x, y) cell coordinate into Three.js XZ world coordinates
 * centered at (0, 0, 0), where +X is right and +Z is down.
 */
export function cellToWorldPosition(
  x: number,
  y: number,
  gridWidth: number,
  gridHeight: number,
): readonly [number, number, number] {
  validateGridDimensions(gridWidth, gridHeight);
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    throw new RangeError(`Cell coordinates must be finite, got (${x}, ${y})`);
  }
  return [x + 0.5 - gridWidth / 2, 0, y + 0.5 - gridHeight / 2];
}

export function computeGridCameraFraming(
  gridWidth: number,
  gridHeight: number,
): GridCameraFraming {
  validateGridDimensions(gridWidth, gridHeight);
  const maxSpan = Math.max(gridWidth, gridHeight);
  const frustumHalfSpan = maxSpan * 0.58;
  return {
    position: [0, Math.max(10, maxSpan), 0],
    target: [0, 0, 0],
    up: [0, 0, -1],
    frustumHalfSpan,
  };
}

/**
 * Build a rectangular grid group (ground plane + cell boundary lines) centered at origin.
 */
export function createDisasterGridObject(
  gridWidth: number,
  gridHeight: number,
): THREE.Group {
  validateGridDimensions(gridWidth, gridHeight);

  const group = new THREE.Group();
  group.name = "disaster-zone-grid";

  const floorGeometry = new THREE.PlaneGeometry(gridWidth, gridHeight);
  floorGeometry.rotateX(-Math.PI / 2);
  const floorMaterial = new THREE.MeshBasicMaterial({
    color: 0x111927,
    side: THREE.DoubleSide,
  });
  const floorMesh = new THREE.Mesh(floorGeometry, floorMaterial);
  floorMesh.name = "grid-floor";
  group.add(floorMesh);

  const halfW = gridWidth / 2;
  const halfH = gridHeight / 2;
  const lineVertices: number[] = [];
  const yOffset = 0.01;

  for (let ix = 0; ix <= gridWidth; ix += 1) {
    const x = ix - halfW;
    lineVertices.push(x, yOffset, -halfH, x, yOffset, halfH);
  }
  for (let iy = 0; iy <= gridHeight; iy += 1) {
    const z = iy - halfH;
    lineVertices.push(-halfW, yOffset, z, halfW, yOffset, z);
  }

  const linesGeometry = new THREE.BufferGeometry();
  linesGeometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(lineVertices, 3),
  );
  const linesMaterial = new THREE.LineBasicMaterial({ color: 0x2c405e });
  const lines = new THREE.LineSegments(linesGeometry, linesMaterial);
  lines.name = "grid-lines";
  group.add(lines);

  return group;
}

export function disposeThreeObject(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const meshOrLine = obj as {
      geometry?: THREE.BufferGeometry;
      material?: THREE.Material | THREE.Material[];
    };
    meshOrLine.geometry?.dispose();
    if (Array.isArray(meshOrLine.material)) {
      for (const mat of meshOrLine.material) {
        mat.dispose();
      }
    } else {
      meshOrLine.material?.dispose();
    }
  });
}
