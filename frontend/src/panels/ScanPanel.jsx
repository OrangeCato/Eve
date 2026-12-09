
import {
  capitalize,
  formatConfidence,
  formatTime,
} from "../utils/format";


export default function ScanPanel({
  vision,
  cameraReady,
  speech,
  onAsk,
}) {
  function readResults() {
    if (!vision.items.length) {
      speech.speak(
        "No confident objects were detected."
      );

      return;
    }

    speech.speak(
      `The scan detected ${vision.labels.join(", ")}.`
    );
  }

  return (
    <div className="feature-panel">
      <div className="feature-heading">
        <span className="eyebrow">
          Computer vision
        </span>

        <h2>Object recognition</h2>

        <p>
          Identify common objects using a local
          computer vision model.
        </p>
      </div>

      <div className="eve-actions">
        <button
          type="button"
          className="eve-button primary"
          data-eve-action="scan-objects"
          onClick={vision.scan}
          disabled={!cameraReady || vision.busy}
        >
          {vision.busy
            ? "Scanning..."
            : vision.scannedAt
              ? "Scan again"
              : "Scan surroundings"}
        </button>

        <button
          type="button"
          className="eve-button"
          data-eve-action="clear-scan"
          disabled={vision.busy || !vision.scannedAt}
          onClick={vision.clear}
        >
          Clear
        </button>
      </div>

      {!cameraReady && (
        <div className="eve-notice">
          Enable your camera to perform a scan.
        </div>
      )}

      {vision.busy && (
        <div className="eve-loading">
          <span className="eve-spinner" />

          Analyzing the camera frame.
          The first scan may take longer
          while the model loads.
        </div>
      )}

      {vision.error && (
        <div className="eve-notice" role="status">
          {vision.error}
        </div>
      )}

      {vision.snapshot && (
        <div className="scan-preview">
          <img
            src={vision.snapshot}
            alt="Captured object recognition frame"
          />

          <svg
            viewBox="0 0 1000 1000"
            preserveAspectRatio="none"
            className="scan-overlay"
            aria-hidden="true"
          >
            {vision.items.map((item) => (
              <rect
                key={item.id}
                x={item.box.x * 1000}
                y={item.box.y * 1000}
                width={item.box.width * 1000}
                height={item.box.height * 1000}
                fill="rgba(167,139,250,0.08)"
                stroke="#c4b5fd"
                strokeWidth="2"
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </svg>
        </div>
      )}

      {vision.status === "ready" && (
        <div className="eve-inner-card">
          <div className="metric-row">
            <strong>Detection results</strong>

            <span className="muted small">
              {formatTime(new Date(vision.scannedAt))}
            </span>
          </div>

          {vision.items.length ? (
            <div className="detection-list">
              {vision.items.map((item) => (
                <div
                  className="detection-item"
                  key={item.id}
                >
                  <div className="metric-row">
                    <span>
                      {capitalize(item.label)}
                    </span>

                    <span className="muted">
                      {formatConfidence(item.confidence)}
                    </span>
                  </div>

                  <div className="eve-progress">
                    <div
                      style={{
                        width:
                          `${item.confidence * 100}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="muted">
              No confident detections in this frame.
              Try adjusting the lighting or camera angle.
            </p>
          )}
        </div>
      )}

      {vision.items.length > 0 && (
        <div className="eve-actions">
          <button
            type="button"
            className="eve-button"
            data-eve-action="read-scan"
            disabled={
              !speech.voiceEnabled || !speech.canSpeak
            }
            onClick={readResults}
          >
            Read results
          </button>

          <button
            type="button"
            className="eve-button primary"
            data-eve-action="ask-about-scan"
            onClick={onAsk}
          >
            Ask about these objects
          </button>
        </div>
      )}

      <p className="muted small">
        Powered by COCO-SSD. Recognition is limited
        to supported object categories, and confidence
        scores are model estimates, not guarantees.
      </p>
    </div>
  );
}
