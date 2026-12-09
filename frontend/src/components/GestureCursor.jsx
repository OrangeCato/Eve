
export default function GestureCursor({
  gesture,
}) {
  if (!gesture.active || !gesture.handDetected) {
    return null;
  }

  const progress = Math.max(
    0,
    Math.min(1, gesture.pinchStrength)
  );

  return (
    <div
      className={
        "gesture-cursor " +
        (gesture.pinching ? "is-pinching " : "") +
        (gesture.hoveredAction ? "has-target" : "")
      }

      style={{
        left: `${gesture.pointer.x * 100}vw`,
        top: `${gesture.pointer.y * 100}vh`,
      }}

      aria-hidden="true"
    >
      <svg viewBox="0 0 48 48">
        <circle
          cx="24"
          cy="24"
          r="19"
          className="cursor-track"
        />

        <circle
          cx="24"
          cy="24"
          r="19"
          className="cursor-progress"
          strokeDasharray={
            `${progress * 119.38} 119.38`
          }
          transform="rotate(-90 24 24)"
        />

        <circle
          cx="24"
          cy="24"
          r="5"
          className="cursor-center"
        />
      </svg>

      {gesture.hoveredAction && (
        <span className="cursor-label">
          {gesture.pinching
            ? "Release to select"
            : "Target acquired"}
        </span>
      )}
    </div>
  );
}
