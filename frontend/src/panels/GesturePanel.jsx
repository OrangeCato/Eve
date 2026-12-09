
import { useState } from "react";


export default function GesturePanel({
  gesture,
  cameraReady,
}) {
  const [selections, setSelections] = useState(0);

  const instructions = [
    {
      number: "01",
      title: "Activate",
      text: "Show an open palm to the camera.",
    },
    {
      number: "02",
      title: "Navigate",
      text: "Pinch your thumb and index finger together, then move your hand.",
    },
    {
      number: "03",
      title: "Select",
      text: "Release your pinch over a control to activate it.",
    },
  ];

  return (
    <div className="feature-panel">
      <div className="feature-heading">
        <span className="eyebrow">
          Interaction
        </span>

        <h2>Gesture control</h2>

        <p>
          Navigate the interface using hand movements.
        </p>
      </div>

      <div className="gesture-instructions">
        {instructions.map((item) => (
          <div
            className="gesture-step"
            key={item.number}
          >
            <span className="step-number">
              {item.number}
            </span>

            <div>
              <strong>{item.title}</strong>
              <p>{item.text}</p>
            </div>
          </div>
        ))}
      </div>

      <div className="eve-inner-card">
        <div className="metric-row">
          <span>Hand detection</span>

          <strong>
            {gesture.handDetected
              ? "Detected"
              : "Waiting"}
          </strong>
        </div>

        <div className="metric-row">
          <span>Gesture system</span>

          <strong>
            {gesture.active ? "Active" : "Standby"}
          </strong>
        </div>

        <div className="metric-row">
          <span>Pinch strength</span>

          <strong>
            {Math.round(
              gesture.pinchStrength * 100
            )}%
          </strong>
        </div>

        <div className="eve-progress">
          <div
            style={{
              width: `${gesture.pinchStrength * 100}%`,
            }}
          />
        </div>
      </div>

      <button
        type="button"
        data-eve-action="practice-selection"

        className={
          "gesture-practice " +
          (gesture.hoveredAction === "practice-selection"
            ? "gesture-hover"
            : "")
        }

        onClick={() =>
          setSelections((value) => value + 1)
        }
      >
        <span>Practice selection</span>

        <strong>{selections}</strong>

        <span className="muted small">
          Successful selections
        </span>
      </button>

      {!cameraReady && (
        <p className="muted small">
          Enable the camera to try gesture control.
          All controls also work with the mouse
          and keyboard.
        </p>
      )}
    </div>
  );
}
