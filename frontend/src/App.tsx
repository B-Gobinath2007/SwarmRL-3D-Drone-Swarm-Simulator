import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AppShell, type RequestStatus, type StepMode } from "./components/AppShell";
import { getFrontendConfig } from "./config/env";
import { ApiClientError, SwarmApiClient } from "./services/apiClient";
import {
  type StartFormValues,
  validateStartFormInput,
} from "./services/lifecycleControls";
import { reconcileSimulationState } from "./services/stateSync";
import { SwarmWebSocketClient } from "./services/wsClient";
import type {
  HealthResponse,
  SimulationStateSnapshot,
  WebSocketConnectionStatus,
} from "./types/simulation";
import {
  type DroneTrailHistory,
  getVisualizationEngineInfo,
  updateTrailHistory,
} from "./visualization";

const INITIAL_FORM_VALUES: StartFormValues = {
  gridWidth: 10,
  gridHeight: 10,
  numDrones: 6,
  maxSteps: 100,
  seedText: "42",
  obstaclesText: "2,2; 2,3; 6,5; 7,5",
};

function buildManualActions(
  activeAgents: readonly string[],
  mode: StepMode,
): Record<string, number> {
  const fixedAction: Record<Exclude<StepMode, "explore_random">, number> = {
    stay: 0,
    up: 1,
    down: 2,
    left: 3,
    right: 4,
  };
  const actions: Record<string, number> = {};
  for (const agentId of activeAgents) {
    actions[agentId] =
      mode === "explore_random"
        ? Math.floor(Math.random() * 5)
        : fixedAction[mode];
  }
  return actions;
}

export function App() {
  const config = useMemo(() => getFrontendConfig(), []);
  const visualization = useMemo(() => getVisualizationEngineInfo(), []);
  const client = useMemo(
    () => new SwarmApiClient(config.apiBaseUrl),
    [config.apiBaseUrl],
  );
  const wsClient = useMemo(
    () => new SwarmWebSocketClient(config.wsBaseUrl),
    [config.wsBaseUrl],
  );

  const [status, setStatus] = useState<RequestStatus>("idle");
  const [wsStatus, setWsStatus] =
    useState<WebSocketConnectionStatus>("disconnected");
  const [isActionPending, setIsActionPending] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulationStateSnapshot | null>(
    null,
  );
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [formValues, setFormValues] =
    useState<StartFormValues>(INITIAL_FORM_VALUES);
  const [selectedDroneId, setSelectedDroneId] = useState<string | null>(null);
  const [trailHistory, setTrailHistory] = useState<DroneTrailHistory>({});
  const [isAutoStepping, setIsAutoStepping] = useState(false);
  const [stepIntervalMs, setStepIntervalMs] = useState(500);
  const [stepMode, setStepMode] = useState<StepMode>("explore_random");

  const activeAbortRef = useRef<AbortController | null>(null);
  const wsGenerationRef = useRef(0);
  const simRef = useRef<SimulationStateSnapshot | null>(null);
  const pendingRef = useRef(false);
  const stepModeRef = useRef<StepMode>(stepMode);
  simRef.current = simulation;
  pendingRef.current = isActionPending;
  stepModeRef.current = stepMode;

  const applySimulationUpdate = useCallback(
    (incoming: SimulationStateSnapshot, source: "http_refresh" | "http_lifecycle" | "ws_stream") => {
      setSimulation((prev) => {
        const reconciled = reconcileSimulationState(prev, incoming, source);
        if (reconciled !== prev) {
          setTrailHistory((prevTrail) =>
            updateTrailHistory(
              prevTrail,
              reconciled.drones,
              reconciled.step_count,
            ),
          );
          if (
            reconciled.lifecycle_state !== "running" ||
            reconciled.active_agents.length === 0
          ) {
            setIsAutoStepping(false);
          }
        }
        return reconciled;
      });
    },
    [],
  );

  const loadBackendSummary = useCallback(async () => {
    activeAbortRef.current?.abort();
    const controller = new AbortController();
    activeAbortRef.current = controller;
    const startWsGeneration = wsGenerationRef.current;

    setStatus("loading");
    setErrorMessage(null);
    try {
      const [healthData, simData] = await Promise.all([
        client.getHealth(controller.signal),
        client.getSimulationState(controller.signal),
      ]);
      if (controller.signal.aborted) {
        return;
      }
      setHealth(healthData);
      if (wsGenerationRef.current === startWsGeneration) {
        applySimulationUpdate(simData, "http_refresh");
      }
      setStatus("success");
    } catch (err: unknown) {
      if (controller.signal.aborted) {
        return;
      }
      setHealth(null);
      setStatus("error");
      setErrorMessage(
        err instanceof ApiClientError
          ? err.message
          : "Unexpected error contacting backend.",
      );
    }
  }, [applySimulationUpdate, client]);

  const runLifecycleAction = useCallback(
    async (action: () => Promise<SimulationStateSnapshot>) => {
      if (pendingRef.current) {
        return;
      }
      pendingRef.current = true;
      setIsActionPending(true);
      setErrorMessage(null);
      try {
        const nextState = await action();
        applySimulationUpdate(nextState, "http_lifecycle");
        setStatus("success");
      } catch (err: unknown) {
        setIsAutoStepping(false);
        setErrorMessage(
          err instanceof ApiClientError
            ? err.message
            : "Unexpected error executing lifecycle action.",
        );
      } finally {
        pendingRef.current = false;
        setIsActionPending(false);
      }
    },
    [applySimulationUpdate],
  );

  const handleStart = useCallback(() => {
    const validation = validateStartFormInput(formValues);
    if (!validation.ok) {
      setErrorMessage(validation.error);
      return;
    }
    setIsAutoStepping(false);
    void runLifecycleAction(async () => {
      const started = await client.startSimulation(validation.payload);
      setSelectedDroneId(started.drones[0]?.drone_id ?? null);
      return started;
    });
  }, [client, formValues, runLifecycleAction]);

  const handlePause = useCallback(() => {
    setIsAutoStepping(false);
    void runLifecycleAction(() => client.pauseSimulation());
  }, [client, runLifecycleAction]);

  const handleResume = useCallback(() => {
    void runLifecycleAction(() => client.resumeSimulation());
  }, [client, runLifecycleAction]);

  const handleReset = useCallback(() => {
    setIsAutoStepping(false);
    setSelectedDroneId(null);
    const validation = validateStartFormInput(formValues);
    const seed = validation.ok ? (validation.payload.seed ?? null) : null;
    void runLifecycleAction(() => client.resetSimulation({ seed }));
  }, [client, formValues, runLifecycleAction]);

  const handleStepOnce = useCallback(() => {
    const current = simRef.current;
    if (
      current === null ||
      current.lifecycle_state !== "running" ||
      current.active_agents.length === 0
    ) {
      return;
    }
    const actions = buildManualActions(current.active_agents, stepModeRef.current);
    void runLifecycleAction(() => client.stepSimulation({ actions }));
  }, [client, runLifecycleAction]);

  const handleToggleAutoStep = useCallback(() => {
    setIsAutoStepping((prev) => !prev);
  }, []);

  useEffect(() => {
    if (!isAutoStepping) {
      return;
    }
    const timer = window.setInterval(() => {
      const current = simRef.current;
      if (
        current === null ||
        current.lifecycle_state !== "running" ||
        current.active_agents.length === 0
      ) {
        setIsAutoStepping(false);
        return;
      }
      if (!pendingRef.current) {
        const actions = buildManualActions(
          current.active_agents,
          stepModeRef.current,
        );
        void runLifecycleAction(() => client.stepSimulation({ actions }));
      }
    }, stepIntervalMs);
    return () => {
      window.clearInterval(timer);
    };
  }, [client, isAutoStepping, runLifecycleAction, stepIntervalMs]);

  useEffect(() => {
    void loadBackendSummary();
    return () => {
      activeAbortRef.current?.abort();
    };
  }, [loadBackendSummary]);

  useEffect(() => {
    const offStatus = wsClient.onStatus((nextStatus) => {
      setWsStatus(nextStatus);
    });
    const offMessage = wsClient.onMessage((msg) => {
      if (msg.type === "state") {
        wsGenerationRef.current += 1;
        applySimulationUpdate(msg.state, "ws_stream");
      }
    });
    const offError = wsClient.onError((detail) => {
      setErrorMessage(detail);
    });
    wsClient.connect();

    return () => {
      offStatus();
      offMessage();
      offError();
      wsClient.disconnect();
    };
  }, [applySimulationUpdate, wsClient]);

  return (
    <AppShell
      config={config}
      visualization={visualization}
      status={status}
      wsStatus={wsStatus}
      isActionPending={isActionPending}
      health={health}
      simulation={simulation}
      errorMessage={errorMessage}
      formValues={formValues}
      selectedDroneId={selectedDroneId}
      trailHistory={trailHistory}
      isAutoStepping={isAutoStepping}
      stepIntervalMs={stepIntervalMs}
      stepMode={stepMode}
      onFormChange={setFormValues}
      onSelectDrone={setSelectedDroneId}
      onToggleAutoStep={handleToggleAutoStep}
      onStepIntervalChange={setStepIntervalMs}
      onStepModeChange={setStepMode}
      onStepOnce={handleStepOnce}
      onRefresh={() => {
        void loadBackendSummary();
      }}
      onReconnectWs={() => {
        setErrorMessage(null);
        wsClient.connect();
      }}
      onStart={handleStart}
      onPause={handlePause}
      onResume={handleResume}
      onReset={handleReset}
    />
  );
}

export default App;
