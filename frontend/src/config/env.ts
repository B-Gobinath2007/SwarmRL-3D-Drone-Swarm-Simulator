export interface FrontendConfig {
  readonly apiBaseUrl: string;
  readonly wsBaseUrl: string;
}

const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";
const DEFAULT_WS_BASE_URL = "ws://127.0.0.1:8000";

function normalizeBaseUrl(raw: unknown, fallback: string): string {
  if (typeof raw !== "string") {
    return fallback;
  }
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed.replace(/\/+$/, "") : fallback;
}

export function getFrontendConfig(): FrontendConfig {
  return {
    apiBaseUrl: normalizeBaseUrl(
      import.meta.env.VITE_API_BASE_URL,
      DEFAULT_API_BASE_URL,
    ),
    wsBaseUrl: normalizeBaseUrl(
      import.meta.env.VITE_WS_BASE_URL,
      DEFAULT_WS_BASE_URL,
    ),
  };
}
