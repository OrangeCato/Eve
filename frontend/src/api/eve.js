
export const API_BASE = (
  import.meta.env.VITE_API_URL ||
  import.meta.env.VITE_API_BASE ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");


export class EveAPIError extends Error {
  constructor(message, code, status) {
    super(message);

    this.name = "EveAPIError";
    this.code = code;
    this.status = status;
  }
}


export async function eveChat({
  question,
  objects = [],
  history = [],
  signal,
}) {
  let response;

  try {
    response = await fetch(
      `${API_BASE}/api/chat`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        signal,
        body: JSON.stringify({
          question,
          objects: objects.slice(0, 20),
          history: history.slice(-6),
        }),
      }
    );
  } catch (error) {
    if (error.name === "AbortError") {
      throw error;
    }

    throw new EveAPIError(
      "E.V.E. couldn't connect to the conversation service.",
      "CONNECTION_ERROR",
      0
    );
  }

  const data = await response
    .json()
    .catch(() => null);

  if (!response.ok) {
    const detail = data?.detail;

    const message =
      typeof detail === "string"
        ? detail
        : detail?.message ||
          "Conversation is temporarily unavailable.";

    throw new EveAPIError(
      message,
      detail?.code || "REQUEST_FAILED",
      response.status
    );
  }

  if (!data?.answer) {
    throw new EveAPIError(
      "E.V.E. returned an empty response.",
      "EMPTY_RESPONSE",
      502
    );
  }

  return data;
}


export async function checkHealth(signal) {
  try {
    const response = await fetch(
      `${API_BASE}/api/health`,
      { signal }
    );

    return response.ok;
  } catch {
    return false;
  }
}
