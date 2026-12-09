
import { loadVoiceModel } from "./tts";

let worker = null;
let modelPromise = null;
let nextId = 0;

const listeners = new Set();
const pending = new Map();

let visionState = {
  status: "idle",
  error: "",
};

function updateState(update) {
  visionState = {
    ...visionState,
    ...update,
  };

  listeners.forEach((listener) => {
    listener(visionState);
  });
}

export function getVisionState() {
  return visionState;
}

export function subscribeToVision(listener) {
  listeners.add(listener);
  listener(visionState);

  return () => listeners.delete(listener);
}

function resetWorker(error) {
  worker?.terminate();

  worker = null;
  modelPromise = null;

  pending.forEach(({ reject, timer }) => {
    clearTimeout(timer);
    reject(error);
  });

  pending.clear();

  updateState({
    status: "error",
    error: "Object recognition is temporarily unavailable.",
  });
}

function getWorker() {
  if (worker) return worker;

  worker = new Worker(
    new URL(
      "../workers/vision.worker.js",
      import.meta.url
    ),
    { type: "module" }
  );

  worker.onmessage = ({ data }) => {
    const request = pending.get(data.id);

    if (!request) return;

    clearTimeout(request.timer);
    pending.delete(data.id);

    if (data.type === "error") {
      request.reject(new Error(data.message));
    } else {
      request.resolve(data.predictions || []);
    }
  };

  worker.onerror = (error) => {
    resetWorker(
      new Error(error.message || "Vision worker failed")
    );
  };

  worker.onmessageerror = () => {
    resetWorker(
      new Error("Vision worker communication failed")
    );
  };

  return worker;
}

function request(
  type,
  payload = {},
  transfer = [],
  timeout = 120000
) {
  return new Promise((resolve, reject) => {
    const id = ++nextId;

    const timer = setTimeout(() => {
      resetWorker(
        new Error("Vision request timed out")
      );
    }, timeout);

    pending.set(id, {
      resolve,
      reject,
      timer,
    });

    try {
      getWorker().postMessage(
        {
          type,
          id,
          ...payload,
        },
        transfer
      );
    } catch (error) {
      resetWorker(error);
    }
  });
}

export function loadVisionModel() {
  if (!modelPromise) {
    updateState({
      status: "queued",
      error: "",
    });

    modelPromise = (async () => {
      // Wait until voice initialization finishes.
      // Vision can still load if voice fails.
      await loadVoiceModel().catch(() => {});

      updateState({
        status: "loading",
        error: "",
      });

      await request("init");

      updateState({
        status: "ready",
        error: "",
      });
    })().catch((error) => {
      modelPromise = null;

      updateState({
        status: "error",
        error:
          "Object recognition could not initialize.",
      });

      console.warn("Vision initialization failed:", error);

      throw error;
    });
  }

  return modelPromise;
}

export async function detectObjects(imageData, signal) {
  signal?.throwIfAborted();

  await loadVisionModel();

  signal?.throwIfAborted();

  const pixels = imageData.data.buffer;

  const predictions = await request(
    "scan",
    {
      pixels,
      width: imageData.width,
      height: imageData.height,
    },
    [pixels],
    90000
  );

  signal?.throwIfAborted();

  return predictions;
}

