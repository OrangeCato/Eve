
import { KokoroTTS } from "kokoro-js";

import {
  env,
} from "@huggingface/transformers";

const MODEL =
  "onnx-community/Kokoro-82M-v1.0-ONNX";

env.allowRemoteModels = true;
env.allowLocalModels = false;
env.useBrowserCache = true;

env.backends.onnx.wasm.wasmPaths =
  chrome.runtime.getURL("tts-runtime/");

env.backends.onnx.wasm.numThreads = 1;
env.backends.onnx.wasm.proxy = false;

let modelPromise = null;

export async function loadLocalVoice(onProgress) {
  if (!modelPromise) {
    modelPromise = KokoroTTS.from_pretrained(
      MODEL,
      {
        dtype: "q8",
        device: "wasm",

        progress_callback: event => {
          onProgress?.(event);
        },
      }
    ).catch(error => {
      modelPromise = null;
      throw error;
    });
  }

  return modelPromise;
}

export async function speakLocal(
  text,
  { signal } = {}
) {
  signal?.throwIfAborted();

  const message = String(text || "")
    .trim()
    .slice(0, 400);

  if (!message) return;

  const tts = await loadLocalVoice();

  signal?.throwIfAborted();

  const generated = await tts.generate(
    message,
    {
      voice: "af_heart",
      speed: 0.96,
    }
  );

  signal?.throwIfAborted();

  const blob = generated.toBlob();

  const decoder = new OfflineAudioContext(
    1, 1, 24000
  );

  const decoded = await decoder.decodeAudioData(
    await blob.arrayBuffer()
  );

  const samples = decoded.getChannelData(0);

  let peak = 0;
  let energy = 0;

  for (const sample of samples) {
    peak = Math.max(peak, Math.abs(sample));
    energy += sample * sample;
  }

  console.debug("[EVE TTS] Generated audio:", {
    bytes: blob.size,
    duration: decoded.duration,
    sampleRate: decoded.sampleRate,
    peak,
    rms: Math.sqrt(energy / samples.length),
  });

  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);

  audio.volume = 1;
  audio.muted = false;

  audio.onplaying = () => {
    console.debug("[EVE TTS] Playback started");
  };

  try {
    await new Promise((resolve, reject) => {
      let finished = false;

      function finish(error) {
        if (finished) return;

        finished = true;

        signal?.removeEventListener(
          "abort",
          abort
        );

        audio.onended = null;
        audio.onerror = null;

        if (error) reject(error);
        else resolve();
      }

      function abort() {
        audio.pause();

        finish(new DOMException(
          "Speech cancelled.",
          "AbortError"
        ));
      }

      audio.onended = () => finish();

      audio.onerror = () => finish(
        new Error("Audio playback failed.")
      );

      signal?.addEventListener(
        "abort",
        abort,
        { once: true }
      );

      if (signal?.aborted) {
        abort();
        return;
      }

      audio.play().catch(finish);
    });

  } finally {
    audio.pause();
    audio.removeAttribute("src");
    audio.load();

    URL.revokeObjectURL(url);
  }
}
