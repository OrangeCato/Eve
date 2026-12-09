
import {
  useEffect,
  useRef,
  useState,
} from "react";

import {
  isOpenPalm,
  getPinchStrength,
  getPointer,
  smoothPointer,
} from "../utils/gestures";


const WASM_URL =
  "https://cdn.jsdelivr.net/npm/" +
  "@mediapipe/tasks-vision@0.10.32/wasm";

const MODEL_URL =
  "https://storage.googleapis.com/" +
  "mediapipe-models/hand_landmarker/" +
  "hand_landmarker/float16/1/hand_landmarker.task";

const PINCH_START = 0.75;
const PINCH_RELEASE = 0.40;
const HAND_LOST_MS = 900;
const ACTIVATION_FRAMES = 3;
const FRAME_INTERVAL = 65;


function findTarget(pointer) {
  const x = pointer.x * window.innerWidth;
  const y = pointer.y * window.innerHeight;

  const element = document
    .elementFromPoint(x, y)
    ?.closest("[data-eve-action]");

  if (!element) return null;

  if (
    element.disabled ||
    element.getAttribute("aria-disabled") === "true"
  ) {
    return null;
  }

  return element;
}


const INITIAL_GESTURE = {
  active: false,
  handDetected: false,
  pinching: false,
  pinchStrength: 0,
  pointer: { x: 0.5, y: 0.5 },
  hoveredAction: null,
  landmarks: [],
};


export function useHandTracking({
  videoRef,
  enabled,
}) {
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  const [gesture, setGesture] = useState(
    INITIAL_GESTURE
  );

  const stateRef = useRef({
    active: false,
    pinching: false,
    pointer: { x: 0.5, y: 0.5 },
    lastSeen: 0,
    palmFrames: 0,
    lastSelection: 0,
  });

  useEffect(() => {
    if (!enabled) {
      setStatus("idle");
      setError("");
      setGesture(INITIAL_GESTURE);

      return;
    }

    let disposed = false;
    let animationFrame = 0;
    let detector = null;
    let lastFrameTime = 0;
    let lastVideoTime = -1;

    const state = stateRef.current;

    Object.assign(state, {
      active: false,
      pinching: false,
      pointer: { x: 0.5, y: 0.5 },
      lastSeen: 0,
      palmFrames: 0,
      lastSelection: 0,
    });

    setStatus("loading");
    setError("");

    function tick(now) {
      if (disposed || !detector) return;

      animationFrame = requestAnimationFrame(tick);

      if (now - lastFrameTime < FRAME_INTERVAL) {
        return;
      }

      const video = videoRef.current;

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

      lastFrameTime = now;
      lastVideoTime = video.currentTime;

      let result;

      try {
        result = detector.detectForVideo(
          video,
          now
        );
      } catch {
        cancelAnimationFrame(animationFrame);

        setStatus("error");
        setError("Hand tracking was interrupted.");
        setGesture(INITIAL_GESTURE);

        return;
      }

      const landmarks = result.landmarks?.[0];

      if (!landmarks || landmarks.length < 21) {
        state.pinching = false;
        state.palmFrames = 0;

        if (
          now - state.lastSeen > HAND_LOST_MS
        ) {
          state.active = false;
        }

        setGesture({
          ...INITIAL_GESTURE,
          active: state.active,
          pointer: { ...state.pointer },
        });

        return;
      }

      state.lastSeen = now;

      const aspect =
        video.videoWidth / video.videoHeight || 1;

      const palm = isOpenPalm(
        landmarks,
        aspect
      );

      const strength = getPinchStrength(
        landmarks,
        aspect
      );

      if (!state.active) {
        state.palmFrames = palm
          ? state.palmFrames + 1
          : 0;

        if (
          state.palmFrames >= ACTIVATION_FRAMES
        ) {
          state.active = true;
          state.palmFrames = 0;
        }
      }

      if (state.active) {
        if (
          !state.pinching &&
          strength >= PINCH_START
        ) {
          state.pinching = true;
        }

        if (state.pinching) {
          if (strength <= PINCH_RELEASE) {
            state.pinching = false;

            const target = findTarget(
              state.pointer
            );

            if (
              target &&
              now - state.lastSelection > 500
            ) {
              state.lastSelection = now;
              target.click();
            }
          } else {
            const targetPointer = getPointer(
              landmarks
            );

            state.pointer = smoothPointer(
              state.pointer,
              targetPointer
            );
          }
        }
      }

      const hovered = state.active
        ? findTarget(state.pointer)
        : null;

      setGesture({
        active: state.active,
        handDetected: true,
        pinching: state.pinching,
        pinchStrength: strength,
        pointer: { ...state.pointer },
        hoveredAction:
          hovered?.dataset.eveAction || null,
        landmarks,
      });
    }


    async function initialize() {
      try {
        const {
          FilesetResolver,
          HandLandmarker,
        } = await import(
          "@mediapipe/tasks-vision"
        );

        const fileset =
          await FilesetResolver.forVisionTasks(
            WASM_URL
          );

        if (disposed) return;

        const instance =
          await HandLandmarker.createFromOptions(
            fileset,
            {
              baseOptions: {
                modelAssetPath: MODEL_URL,
                delegate: "CPU",
              },
              runningMode: "VIDEO",
              numHands: 1,

              minHandDetectionConfidence: 0.6,
              minHandPresenceConfidence: 0.6,
              minTrackingConfidence: 0.6,
            }
          );

        if (disposed) {
          instance.close();
          return;
        }

        detector = instance;

        setStatus("ready");

        animationFrame =
          requestAnimationFrame(tick);

      } catch {
        if (!disposed) {
          setStatus("error");

          setError(
            "The hand tracking model could not load."
          );
        }
      }
    }

    initialize();

    return () => {
      disposed = true;

      cancelAnimationFrame(animationFrame);

      if (detector) {
        detector.close();
      }
    };

  }, [enabled, videoRef]);

  return {
    status,
    error,
    ...gesture,
  };
}
