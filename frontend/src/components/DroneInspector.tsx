import type { DroneStateSnapshot } from "../types/simulation";
import {
  computeHeadingAngle,
  type DroneTrailHistory,
  formatDroneLabel,
  formatHeadingDegrees,
} from "../visualization/droneRig";

interface DroneInspectorProps {
  readonly drones: readonly DroneStateSnapshot[];
  readonly selectedDroneId: string | null;
  readonly onSelectDrone: (droneId: string | null) => void;
  readonly trailHistory: DroneTrailHistory;
}

export function DroneInspector({
  drones,
  selectedDroneId,
  onSelectDrone,
  trailHistory,
}: DroneInspectorProps) {
  const selectedDrone =
    drones.find((d) => d.drone_id === selectedDroneId) ?? null;

  let headingText = "Stationary";
  let trailPointsCount = 0;
  if (selectedDrone !== null) {
    const trail = trailHistory[selectedDrone.drone_id] ?? [];
    trailPointsCount = trail.length;
    if (trail.length >= 2) {
      const prev = trail[trail.length - 2];
      const curr = trail[trail.length - 1];
      headingText = formatHeadingDegrees(
        computeHeadingAngle(curr.x - prev.x, curr.y - prev.y),
      );
    }
  }

  return (
    <section className="card inspector-card" aria-label="Drone inspector">
      <div className="card-header">
        <h2>Drone Inspector</h2>
        <span className="pill pill-neutral">{drones.length} tracked</span>
      </div>

      {drones.length === 0 ? (
        <p className="empty-state">
          No active drones. Start a simulation to inspect individual units.
        </p>
      ) : (
        <>
          <div className="drone-list" role="listbox" aria-label="Select drone">
            {drones.map((drone) => {
              const isSelected = drone.drone_id === selectedDroneId;
              const isCollided = drone.status === "collided";
              return (
                <button
                  key={drone.drone_id}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  className={`drone-chip ${isSelected ? "selected" : ""} ${
                    isCollided ? "collided" : ""
                  }`}
                  onClick={() =>
                    onSelectDrone(isSelected ? null : drone.drone_id)
                  }
                >
                  <span className="drone-chip-dot" aria-hidden="true" />
                  <span className="drone-chip-name">
                    {formatDroneLabel(drone.drone_id)}
                  </span>
                  <span className="drone-chip-coords">
                    ({drone.x},{drone.y})
                  </span>
                </button>
              );
            })}
          </div>

          {selectedDrone !== null ? (
            <dl className="inspector-details">
              <div>
                <dt>Identifier</dt>
                <dd>
                  {formatDroneLabel(selectedDrone.drone_id)}{" "}
                  <span className="muted-code">({selectedDrone.drone_id})</span>
                </dd>
              </div>
              <div>
                <dt>Grid Position</dt>
                <dd>
                  ({selectedDrone.x}, {selectedDrone.y})
                </dd>
              </div>
              <div>
                <dt>Status</dt>
                <dd>
                  <span
                    className={`pill ${
                      selectedDrone.status === "collided"
                        ? "pill-danger"
                        : selectedDrone.status === "active"
                          ? "pill-info"
                          : "pill-neutral"
                    }`}
                  >
                    {selectedDrone.status}
                  </span>
                </dd>
              </div>
              <div>
                <dt>Heading</dt>
                <dd>{headingText}</dd>
              </div>
              <div>
                <dt>Recent Path</dt>
                <dd>{trailPointsCount} position(s)</dd>
              </div>
            </dl>
          ) : (
            <p className="inspector-hint">
              Select a drone above to highlight it in the 3D scene and inspect
              its state.
            </p>
          )}
        </>
      )}
    </section>
  );
}
