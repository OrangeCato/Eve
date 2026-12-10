
import {
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

let modelPromise = null;

export function loadHandTracker() {
  if (!modelPromise) {
    modelPromise = (async () => {
      const fileset =
        await FilesetResolver.forVisionTasks(
          chrome.runtime.getURL("wasm")
        );

      return HandLandmarker.createFromOptions(
        fileset,
        {
          baseOptions: {
            modelAssetPath: chrome.runtime.getURL(
              "models/hand_landmarker.task"
            ),
            delegate: "CPU",
          },

          runningMode: "VIDEO",
          numHands: 2,

          minHandDetectionConfidence: 0.6,
          minHandPresenceConfidence: 0.6,
          minTrackingConfidence: 0.6,
        }
      );
    })().catch((error) => {
      modelPromise = null;
      throw error;
    });
  }

  return modelPromise;
}

export async function startTracking({
  video,
  onFrame,
  onError,
  signal,
}) {
  const tracker = await loadHandTracker();

  signal?.throwIfAborted();

  let animationFrame = 0;
  let stopped = false;
  let lastFrameTime = 0;
  let lastVideoTime = -1;

  function tick(now) {
    if (stopped || signal?.aborted) return;

    animationFrame =
      requestAnimationFrame(tick);

    if (now - lastFrameTime < 70) return;

    if (
      !video ||
      video.readyState < 2 ||
      video.paused
    ) {
      return;
    }

    if (video.currentTime === lastVideoTime) {
      return;
    }

    lastVideoTime = video.currentTime;
    lastFrameTime = now;

    try {
      const result =
        tracker.detectForVideo(video, now);

      onFrame({
        hands: result.landmarks || [],
        handedness: result.handedness || [],
        aspect:
          video.videoWidth / video.videoHeight || 1,
        timestamp: now,
      });
    } catch (error) {
      stop();
      onError?.(error);
    }
  }

  function stop() {
    stopped = true;
    cancelAnimationFrame(animationFrame);
    signal?.removeEventListener("abort", stop);
  }

  signal?.addEventListener(
    "abort",
    stop,
    { once: true }
  );

  animationFrame = requestAnimationFrame(tick);

  return stop;
}
