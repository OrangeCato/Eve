
import EveOrb from "./EveOrb";

import {
  HAND_CONNECTIONS,
} from "../utils/gestures";


export default function VisionPanel({
  camera,
  gesture,
  gesturesEnabled,
  setGesturesEnabled,
  assistantState,
}) {
  return (
    <section className="eve-card vision-panel">

      <div className="panel-heading">
        <div>
          <span className="eyebrow">
            Perception
          </span>

          <h2>Vision interface</h2>
        </div>

        <span
          className={
            "eve-status " +
            (camera.ready ? "is-active" : "")
          }
        >
          <span className="status-dot" />

          {camera.ready
            ? "Camera active"
            : "Camera offline"}
        </span>
      </div>

      <div
        className={
          "camera-stage " +
          (camera.ready ? "camera-ready" : "")
        }
      >
        <video
          ref={camera.videoRef}
          playsInline
          muted
          className="eve-camera-video"
          aria-label="Local camera preview"
        />

        {!camera.ready && (
          <div className="camera-idle">
            <EveOrb state={assistantState} />

            <button
              type="button"
              className="eve-button primary"
              onClick={camera.start}
              disabled={camera.requesting}
            >
              {camera.requesting
                ? "Waiting for permission..."
                : "Enable camera"}
            </button>

            <p className="muted small">
              Camera access is optional.
            </p>

            {camera.error && (
              <div className="eve-notice" role="status">
                {camera.error}
              </div>
            )}
          </div>
        )}

        {camera.ready && (
          <>
            <svg
              className="vision-overlay"
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {HAND_CONNECTIONS.map(([a, b], index) => {
                const first = gesture.landmarks[a];
                const second = gesture.landmarks[b];

                if (!first || !second) return null;

                return (
                  <line
                    key={index}
                    x1={(1 - first.x) * 1000}
                    y1={first.y * 1000}
                    x2={(1 - second.x) * 1000}
                    y2={second.y * 1000}
                    stroke="#b39aff"
                    strokeWidth="2"
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}

              {gesture.landmarks.map((point, index) => (
                <circle
                  key={index}
                  cx={(1 - point.x) * 1000}
                  cy={point.y * 1000}
                  r="5"
                  fill="#ddd0ff"
                />
              ))}
            </svg>

            <div className="camera-overlay-top">
              <span className="camera-tag">
                <span className="status-dot" />
                Local camera
              </span>

              <span className="camera-tag">
                {gesture.handDetected
                  ? "Hand detected"
                  : "No hand detected"}
              </span>
            </div>

            <div className="camera-overlay-bottom">
              {gesture.active
                ? gesture.pinching
                  ? "Move your hand to navigate"
                  : "Pinch to move the cursor"
                : "Show an open palm to activate"}
            </div>
          </>
        )}
      </div>

      <div className="vision-controls">
        <button
          type="button"
          className="eve-button"
          disabled={!camera.ready && !camera.requesting}
          onClick={camera.stop}
        >
          Disable camera
        </button>

        <button
          type="button"
          className={
            "eve-button " +
            (gesturesEnabled ? "selected" : "")
          }
          aria-pressed={gesturesEnabled}
          data-eve-action="toggle-gestures"
          onClick={() =>
            setGesturesEnabled((value) => !value)
          }
        >
          Gestures {gesturesEnabled ? "on" : "off"}
        </button>
      </div>

      {gesture.status === "loading" && (
        <p className="muted small">
          Initializing the hand tracking model...
        </p>
      )}

      {gesture.error && (
        <div className="eve-notice">
          {gesture.error} You can continue using
          the mouse and keyboard.
        </div>
      )}

      <div className="vision-privacy">
        <span className="privacy-dot" />

        Camera frames are processed in your browser.
        Object labels are shared only when you choose
        to include them in a question.
      </div>
    </section>
  );
}
