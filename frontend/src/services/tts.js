
const MODEL_ID =
  "onnx-community/Kokoro-82M-v1.0-ONNX";

const VOICE = "af_heart";

let modelPromise = null;
let generationQueue = Promise.resolve();

const listeners = new Set();
const downloads = new Map();

let voiceState = {
  status: "idle",
  progress: 0,
  loaded: 0,
  total: 0,
  error: "",
};


function updateVoiceState(update) {
  voiceState = {
    ...voiceState,
    ...update,
  };

  listeners.forEach((listener) => {
    listener(voiceState);
  });
}


export function subscribeToVoice(listener) {
  listeners.add(listener);

  listener(voiceState);

  return () => {
    listeners.delete(listener);
  };
}


export function getVoiceState() {
  return voiceState;
}


function handleProgress(event) {
  if (
    event.file &&
    Number.isFinite(event.total) &&
    event.total > 0 &&
    Number.isFinite(event.loaded)
  ) {
    downloads.set(event.file, {
      loaded: event.loaded,
      total: event.total,
    });
  }

  if (
    event.status === "done" &&
    downloads.has(event.file)
  ) {
    const file = downloads.get(event.file);

    downloads.set(event.file, {
      loaded: file.total,
      total: file.total,
    });
  }

  let loaded = 0;
  let total = 0;

  downloads.forEach((file) => {
    loaded += file.loaded;
    total += file.total;
  });

  updateVoiceState({
    status: "loading",
    loaded,
    total,

    progress: total > 0
      ? Math.min(
          99,
          Math.round((loaded / total) * 100)
        )
      : 0,
  });
}


export function loadVoiceModel() {
  if (!modelPromise) {
    downloads.clear();

    updateVoiceState({
      status: "loading",
      progress: 0,
      loaded: 0,
      total: 0,
      error: "",
    });

    modelPromise = (async () => {
      const { KokoroTTS } = await import("kokoro-js");

      const model = await KokoroTTS.from_pretrained(
        MODEL_ID,
        {
          dtype: "q8",
          device: "wasm",
          progress_callback: handleProgress,
        }
      );

      updateVoiceState({
        status: "ready",
        progress: 100,
      });

      return model;

    })().catch((error) => {
      modelPromise = null;

      updateVoiceState({
        status: "error",
        error: "E.V.E.'s voice could not initialize.",
      });

      console.warn("Kokoro initialization failed:", error);

      throw error;
    });
  }

  return modelPromise;
}


export function generateSpeech(text, signal) {
  const task = generationQueue.then(async () => {
    signal?.throwIfAborted();

    const model = await loadVoiceModel();

    signal?.throwIfAborted();

    const cleanedText = text
      .replace(/E\.V\.E\./gi, "Eve")
      .replace(/[*#`]/g, "")
      .trim();

    const audio = await model.generate(
      cleanedText,
      {
        voice: VOICE,
        speed: 0.96,
      }
    );

    signal?.throwIfAborted();

    return audio.toBlob();
  });

  generationQueue = task.catch(() => {});

  return task;
}
