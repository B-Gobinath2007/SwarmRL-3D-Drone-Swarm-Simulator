import { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type {
  CellPosition,
  DroneStateSnapshot,
  ObstaclePosition,
  SimulationLifecycleState,
} from "../types/simulation";
import {
  cellToWorldPosition,
  computeDroneVisualOffsets,
  computeHeadingAngle,
  createQuadcopterModel,
  disposeThreeObject,
  DRONE_THEME_COLORS,
  type DroneTrailHistory,
  interpolateNumber,
  type QuadcopterRig,
  validateDrones,
  validateExploredCells,
  validateObstacles,
} from "../visualization";

interface GridViewportProps {
  readonly gridWidth: number | null;
  readonly gridHeight: number | null;
  readonly obstacles: readonly ObstaclePosition[] | null;
  readonly exploredCells: readonly CellPosition[] | null;
  readonly drones: readonly DroneStateSnapshot[] | null;
  readonly lifecycleState: SimulationLifecycleState | null;
  readonly stepCount: number;
  readonly selectedDroneId: string | null;
  readonly trailHistory: DroneTrailHistory;
}

interface DroneRuntimeEntry {
  readonly rig: QuadcopterRig;
  readonly trailLine: THREE.Line;
  fromX: number;
  fromZ: number;
  targetX: number;
  targetZ: number;
  currentX: number;
  currentZ: number;
  moveStartMs: number;
  headingRad: number;
  status: string;
}

const DRONE_HOVER_Y = 0.62;
const MOVE_INTERPOLATION_MS = 320;
const TRAIL_Y = 0.14;

function createLightGridGroup(gridWidth: number, gridHeight: number): THREE.Group {
  const group = new THREE.Group();
  group.name = "light-disaster-grid";

  const floorGeo = new THREE.PlaneGeometry(gridWidth, gridHeight);
  floorGeo.rotateX(-Math.PI / 2);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.92,
    metalness: 0.0,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.name = "grid-floor";
  group.add(floor);

  const baseGeo = new THREE.BoxGeometry(gridWidth + 0.4, 0.12, gridHeight + 0.4);
  const baseMat = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    roughness: 0.85,
  });
  const base = new THREE.Mesh(baseGeo, baseMat);
  base.position.y = -0.07;
  group.add(base);

  const halfW = gridWidth / 2;
  const halfH = gridHeight / 2;
  const vertices: number[] = [];
  const y = 0.012;
  for (let ix = 0; ix <= gridWidth; ix += 1) {
    const x = ix - halfW;
    vertices.push(x, y, -halfH, x, y, halfH);
  }
  for (let iy = 0; iy <= gridHeight; iy += 1) {
    const z = iy - halfH;
    vertices.push(-halfW, y, z, halfW, y, z);
  }
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  const lineMat = new THREE.LineBasicMaterial({ color: 0xcbd5e1 });
  const lines = new THREE.LineSegments(lineGeo, lineMat);
  lines.name = "grid-lines";
  group.add(lines);

  return group;
}

function createLightObstacleGroup(
  obstacles: readonly ObstaclePosition[],
  gridWidth: number,
  gridHeight: number,
): THREE.Group {
  const validated = validateObstacles(obstacles, gridWidth, gridHeight);
  const group = new THREE.Group();
  group.name = "disaster-zone-obstacles";
  if (validated.length === 0) return group;

  const geo = new THREE.BoxGeometry(0.82, 0.48, 0.82);
  const mat = new THREE.MeshStandardMaterial({
    color: 0x475569,
    roughness: 0.72,
    metalness: 0.08,
  });
  const instanced = new THREE.InstancedMesh(geo, mat, validated.length);
  const matrix = new THREE.Matrix4();
  for (let i = 0; i < validated.length; i += 1) {
    const [wx, , wz] = cellToWorldPosition(
      validated[i].x,
      validated[i].y,
      gridWidth,
      gridHeight,
    );
    matrix.makeTranslation(wx, 0.24, wz);
    instanced.setMatrixAt(i, matrix);
  }
  instanced.instanceMatrix.needsUpdate = true;
  instanced.computeBoundingSphere();
  group.add(instanced);
  return group;
}

function createLightExploredGroup(
  cells: readonly CellPosition[],
  gridWidth: number,
  gridHeight: number,
): THREE.Group {
  const validated = validateExploredCells(cells, gridWidth, gridHeight);
  const group = new THREE.Group();
  group.name = "disaster-zone-explored-cells";
  if (validated.length === 0) return group;

  const geo = new THREE.PlaneGeometry(0.92, 0.92);
  geo.rotateX(-Math.PI / 2);
  const mat = new THREE.MeshBasicMaterial({
    color: 0xd8b4fe,
    transparent: true,
    opacity: 0.65,
  });
  const instanced = new THREE.InstancedMesh(geo, mat, validated.length);
  const matrix = new THREE.Matrix4();
  for (let i = 0; i < validated.length; i += 1) {
    const [wx, , wz] = cellToWorldPosition(
      validated[i].x,
      validated[i].y,
      gridWidth,
      gridHeight,
    );
    matrix.makeTranslation(wx, 0.008, wz);
    instanced.setMatrixAt(i, matrix);
  }
  instanced.instanceMatrix.needsUpdate = true;
  instanced.computeBoundingSphere();
  group.add(instanced);
  return group;
}

function buildTrailLine(color: number): THREE.Line {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute([], 3));
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity: 0.85,
  });
  const line = new THREE.Line(geo, mat);
  line.name = "drone-trail";
  return line;
}

export function GridViewport({
  gridWidth,
  gridHeight,
  obstacles,
  exploredCells,
  drones,
  lifecycleState,
  stepCount,
  selectedDroneId,
  trailHistory,
}: GridViewportProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const obstacleGroupRef = useRef<THREE.Group | null>(null);
  const exploredGroupRef = useRef<THREE.Group | null>(null);
  const droneRootRef = useRef<THREE.Group | null>(null);
  const droneEntriesRef = useRef<Map<string, DroneRuntimeEntry>>(new Map());
  const lifecycleRef = useRef<SimulationLifecycleState | null>(lifecycleState);
  const selectedIdRef = useRef<string | null>(selectedDroneId);
  const prevStepRef = useRef<number>(stepCount);

  const [webglError, setWebglError] = useState<string | null>(null);
  const [obstacleError, setObstacleError] = useState<string | null>(null);
  const [exploredError, setExploredError] = useState<string | null>(null);
  const [droneError, setDroneError] = useState<string | null>(null);

  lifecycleRef.current = lifecycleState;
  selectedIdRef.current = selectedDroneId;

  const hasValidGrid =
    gridWidth !== null &&
    gridHeight !== null &&
    Number.isInteger(gridWidth) &&
    Number.isInteger(gridHeight) &&
    gridWidth >= 1 &&
    gridHeight >= 1;

  const setCameraPreset = useCallback(
    (preset: "isometric" | "top") => {
      const camera = cameraRef.current;
      const controls = controlsRef.current;
      if (!hasValidGrid || gridWidth === null || gridHeight === null || !camera || !controls) {
        return;
      }
      const maxSpan = Math.max(gridWidth, gridHeight);
      if (preset === "top") {
        camera.position.set(0, maxSpan * 1.45, 0.01);
      } else {
        camera.position.set(maxSpan * 0.85, maxSpan * 0.95, maxSpan * 0.98);
      }
      controls.target.set(0, 0, 0);
      controls.update();
    },
    [hasValidGrid, gridWidth, gridHeight],
  );

  // Initialize Three.js scene, camera, lights, OrbitControls, and animation loop
  useEffect(() => {
    const container = containerRef.current;
    if (!hasValidGrid || container === null || gridWidth === null || gridHeight === null) {
      return;
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      setWebglError("WebGL rendering is unavailable in this browser.");
      return;
    }

    setWebglError(null);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf4f5f8);

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 360);
    const maxSpan = Math.max(gridWidth, gridHeight);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 1000);
    camera.position.set(maxSpan * 0.85, maxSpan * 0.95, maxSpan * 0.98);

    const ambient = new THREE.AmbientLight(0xffffff, 0.82);
    const keyLight = new THREE.DirectionalLight(0xffffff, 0.85);
    keyLight.position.set(maxSpan * 0.8, maxSpan * 1.6, maxSpan * 0.9);
    const fillLight = new THREE.DirectionalLight(0xede9fe, 0.35);
    fillLight.position.set(-maxSpan, maxSpan * 0.8, -maxSpan);
    scene.add(ambient, keyLight, fillLight);

    const gridObject = createLightGridGroup(gridWidth, gridHeight);
    scene.add(gridObject);

    const droneRoot = new THREE.Group();
    droneRoot.name = "drone-rigs-root";
    scene.add(droneRoot);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = Math.max(3, maxSpan * 0.3);
    controls.maxDistance = maxSpan * 3.5;
    controls.maxPolarAngle = Math.PI / 2 - 0.06;
    controls.target.set(0, 0, 0);
    controls.update();

    const handleContextLost = (event: Event) => {
      event.preventDefault();
      setWebglError("WebGL context was lost. Refresh or restart the simulation.");
    };
    renderer.domElement.addEventListener("webglcontextlost", handleContextLost);

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    rendererRef.current = renderer;
    droneRootRef.current = droneRoot;

    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;

    let rafId = 0;
    let lastTimeMs = performance.now();
    const animate = (nowMs: number) => {
      rafId = window.requestAnimationFrame(animate);
      const dtSec = Math.min(0.1, (nowMs - lastTimeMs) / 1000);
      lastTimeMs = nowMs;

      const isRunning = lifecycleRef.current === "running";
      const entries = droneEntriesRef.current;

      for (const [id, entry] of entries) {
        if (reducedMotion) {
          entry.currentX = entry.targetX;
          entry.currentZ = entry.targetZ;
        } else {
          const alpha = (nowMs - entry.moveStartMs) / MOVE_INTERPOLATION_MS;
          entry.currentX = interpolateNumber(entry.fromX, entry.targetX, alpha);
          entry.currentZ = interpolateNumber(entry.fromZ, entry.targetZ, alpha);
        }

        const hoverOffset =
          !reducedMotion && isRunning && entry.status === "active"
            ? Math.sin(nowMs * 0.004 + id.length) * 0.025
            : 0;
        entry.rig.group.position.set(
          entry.currentX,
          DRONE_HOVER_Y + hoverOffset,
          entry.currentZ,
        );
        entry.rig.group.rotation.y = entry.headingRad;

        if (!reducedMotion && isRunning && entry.status === "active") {
          for (let r = 0; r < entry.rig.rotors.length; r += 1) {
            const dir = r % 2 === 0 ? 1 : -1;
            entry.rig.rotors[r].rotation.y += dtSec * 22 * dir;
          }
        }

        const isSelected = id === selectedIdRef.current;
        entry.rig.selectionRing.visible = isSelected;
      }

      controls.update();
      renderer.render(scene, camera);
    };
    rafId = window.requestAnimationFrame(animate);

    const handleResize = () => {
      const nextW = Math.max(container.clientWidth, 320);
      const nextH = Math.max(container.clientHeight, 360);
      camera.aspect = nextW / nextH;
      camera.updateProjectionMatrix();
      renderer.setSize(nextW, nextH);
    };

    let resizeObserver: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver(handleResize);
      resizeObserver.observe(container);
    } else {
      window.addEventListener("resize", handleResize);
    }

    const entriesAtMount = droneEntriesRef.current;
    return () => {
      window.cancelAnimationFrame(rafId);
      renderer.domElement.removeEventListener("webglcontextlost", handleContextLost);
      if (resizeObserver !== null) {
        resizeObserver.disconnect();
      } else {
        window.removeEventListener("resize", handleResize);
      }
      controls.dispose();

      for (const entry of entriesAtMount.values()) {
        droneRoot.remove(entry.rig.group);
        disposeThreeObject(entry.rig.group);
        droneRoot.remove(entry.trailLine);
        disposeThreeObject(entry.trailLine);
      }
      entriesAtMount.clear();

      if (exploredGroupRef.current !== null) {
        scene.remove(exploredGroupRef.current);
        disposeThreeObject(exploredGroupRef.current);
        exploredGroupRef.current = null;
      }
      if (obstacleGroupRef.current !== null) {
        scene.remove(obstacleGroupRef.current);
        disposeThreeObject(obstacleGroupRef.current);
        obstacleGroupRef.current = null;
      }
      scene.remove(droneRoot);
      scene.remove(gridObject);
      disposeThreeObject(gridObject);
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      rendererRef.current = null;
      droneRootRef.current = null;
    };
  }, [hasValidGrid, gridWidth, gridHeight]);

  // Incremental obstacles layer update
  useEffect(() => {
    const scene = sceneRef.current;
    if (!hasValidGrid || scene === null || gridWidth === null || gridHeight === null) {
      return;
    }
    if (obstacleGroupRef.current !== null) {
      scene.remove(obstacleGroupRef.current);
      disposeThreeObject(obstacleGroupRef.current);
      obstacleGroupRef.current = null;
    }
    if (obstacles === null) {
      setObstacleError(null);
      return;
    }
    try {
      const next = createLightObstacleGroup(obstacles, gridWidth, gridHeight);
      scene.add(next);
      obstacleGroupRef.current = next;
      setObstacleError(null);
    } catch (err: unknown) {
      setObstacleError(err instanceof Error ? err.message : "Invalid obstacle data.");
    }
  }, [hasValidGrid, gridWidth, gridHeight, obstacles]);

  // Incremental explored-cells layer update
  useEffect(() => {
    const scene = sceneRef.current;
    if (!hasValidGrid || scene === null || gridWidth === null || gridHeight === null) {
      return;
    }
    if (exploredGroupRef.current !== null) {
      scene.remove(exploredGroupRef.current);
      disposeThreeObject(exploredGroupRef.current);
      exploredGroupRef.current = null;
    }
    if (exploredCells === null) {
      setExploredError(null);
      return;
    }
    try {
      const next = createLightExploredGroup(exploredCells, gridWidth, gridHeight);
      scene.add(next);
      exploredGroupRef.current = next;
      setExploredError(null);
    } catch (err: unknown) {
      setExploredError(
        err instanceof Error ? err.message : "Invalid explored-cell data.",
      );
    }
  }, [hasValidGrid, gridWidth, gridHeight, exploredCells]);

  // Incremental quadcopter rigs, smooth interpolation targets, and trails
  useEffect(() => {
    const droneRoot = droneRootRef.current;
    if (!hasValidGrid || droneRoot === null || gridWidth === null || gridHeight === null) {
      return;
    }

    const entries = droneEntriesRef.current;
    if (drones === null) {
      setDroneError(null);
      return;
    }

    let validated: readonly DroneStateSnapshot[];
    try {
      validated = validateDrones(drones, gridWidth, gridHeight);
      setDroneError(null);
    } catch (err: unknown) {
      setDroneError(err instanceof Error ? err.message : "Invalid drone data.");
      return;
    }

    const isReset = stepCount === 0 && prevStepRef.current > 0;
    prevStepRef.current = stepCount;

    const offsets = computeDroneVisualOffsets(validated);
    const activeIds = new Set(validated.map((d) => d.drone_id));

    for (const [id, entry] of entries) {
      if (!activeIds.has(id)) {
        droneRoot.remove(entry.rig.group);
        disposeThreeObject(entry.rig.group);
        droneRoot.remove(entry.trailLine);
        disposeThreeObject(entry.trailLine);
        entries.delete(id);
      }
    }

    const nowMs = performance.now();
    for (const drone of validated) {
      const [wx, , wz] = cellToWorldPosition(drone.x, drone.y, gridWidth, gridHeight);
      const [ox, oz] = offsets.get(drone.drone_id) ?? [0, 0];
      const targetX = wx + ox;
      const targetZ = wz + oz;

      let entry = entries.get(drone.drone_id);
      if (entry === undefined) {
        const rig = createQuadcopterModel(
          drone.drone_id,
          drone.status,
          drone.drone_id === selectedDroneId,
        );
        rig.group.position.set(targetX, DRONE_HOVER_Y, targetZ);
        const trailLine = buildTrailLine(
          drone.status === "collided"
            ? DRONE_THEME_COLORS.trailCollided
            : DRONE_THEME_COLORS.trailActive,
        );
        droneRoot.add(rig.group);
        droneRoot.add(trailLine);
        entry = {
          rig,
          trailLine,
          fromX: targetX,
          fromZ: targetZ,
          targetX,
          targetZ,
          currentX: targetX,
          currentZ: targetZ,
          moveStartMs: nowMs,
          headingRad: 0,
          status: drone.status,
        };
        entries.set(drone.drone_id, entry);
      } else {
        const dx = targetX - entry.targetX;
        const dz = targetZ - entry.targetZ;
        const moved = Math.hypot(dx, dz) > 1e-4;
        if (isReset) {
          entry.fromX = targetX;
          entry.fromZ = targetZ;
          entry.currentX = targetX;
          entry.currentZ = targetZ;
          entry.targetX = targetX;
          entry.targetZ = targetZ;
          entry.headingRad = 0;
        } else if (moved) {
          entry.fromX = entry.currentX;
          entry.fromZ = entry.currentZ;
          entry.targetX = targetX;
          entry.targetZ = targetZ;
          entry.moveStartMs = nowMs;
          const nextHeading = computeHeadingAngle(dx, dz);
          if (nextHeading !== null) {
            entry.headingRad = nextHeading;
          }
        }
        entry.status = drone.status;
        entry.rig.bodyMaterial.color.setHex(
          drone.status === "collided"
            ? DRONE_THEME_COLORS.collidedBody
            : drone.status === "active"
              ? DRONE_THEME_COLORS.activeBody
              : DRONE_THEME_COLORS.fallbackBody,
        );
        entry.rig.collisionRing.visible = drone.status === "collided";
      }

      // Update trail geometry from authoritative history
      const points = trailHistory[drone.drone_id] ?? [];
      const lineCoords: number[] = [];
      for (const pt of points) {
        const [px, , pz] = cellToWorldPosition(pt.x, pt.y, gridWidth, gridHeight);
        lineCoords.push(px + ox, TRAIL_Y, pz + oz);
      }
      entry.trailLine.geometry.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(lineCoords, 3),
      );
      entry.trailLine.geometry.computeBoundingSphere();
      const lineMat = entry.trailLine.material as THREE.LineBasicMaterial;
      lineMat.color.setHex(
        drone.status === "collided"
          ? DRONE_THEME_COLORS.trailCollided
          : drone.drone_id === selectedDroneId
            ? DRONE_THEME_COLORS.trailSelected
            : DRONE_THEME_COLORS.trailActive,
      );
    }
  }, [hasValidGrid, gridWidth, gridHeight, drones, selectedDroneId, stepCount, trailHistory]);

  return (
    <section
      className="card viewport-card"
      aria-label="3D disaster-zone simulation viewport"
    >
      <div className="card-header viewport-header">
        <div>
          <h2>3D Disaster-Zone Viewport</h2>
          <span className="viewport-subtitle">
            {hasValidGrid
              ? `${gridWidth}×${gridHeight} grid · ${drones?.length ?? 0} drones · ${obstacles?.length ?? 0} obstacles · ${exploredCells?.length ?? 0} explored`
              : "Start a simulation to initialize the 3D environment"}
          </span>
        </div>

        <div className="camera-toolbar" role="group" aria-label="Camera controls">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setCameraPreset("isometric")}
            disabled={!hasValidGrid}
          >
            Isometric
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setCameraPreset("top")}
            disabled={!hasValidGrid}
          >
            Top-Down
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setCameraPreset("isometric")}
            disabled={!hasValidGrid}
          >
            Reset View
          </button>
        </div>
      </div>

      {!hasValidGrid ? (
        <div className="viewport-empty">
          <p>
            No active simulation grid yet. Configure parameters in the control
            panel and click <strong>Start</strong> to launch the 3D environment.
          </p>
        </div>
      ) : webglError !== null ? (
        <div className="alert-banner alert-danger" role="alert">
          {webglError}
        </div>
      ) : (
        <div
          ref={containerRef}
          className="grid-viewport"
          data-testid="grid-viewport"
        />
      )}

      <div className="legend-bar" aria-label="Visualization legend">
        <span className="legend-item">
          <span className="swatch swatch-blue" /> Active drone
        </span>
        <span className="legend-item">
          <span className="swatch swatch-yellow" /> Selected highlight
        </span>
        <span className="legend-item">
          <span className="swatch swatch-purple" /> Explored cell
        </span>
        <span className="legend-item">
          <span className="swatch swatch-white" /> Unexplored cell
        </span>
        <span className="legend-item">
          <span className="swatch swatch-slate" /> Obstacle
        </span>
        <span className="legend-item">
          <span className="swatch swatch-red" /> Collision / danger
        </span>
        <span className="legend-hint">Drag to orbit · Scroll to zoom · Right-drag to pan</span>
      </div>

      {obstacleError !== null && (
        <p className="alert-banner alert-danger" role="alert">
          {obstacleError}
        </p>
      )}
      {exploredError !== null && (
        <p className="alert-banner alert-danger" role="alert">
          {exploredError}
        </p>
      )}
      {droneError !== null && (
        <p className="alert-banner alert-danger" role="alert">
          {droneError}
        </p>
      )}
    </section>
  );
}
