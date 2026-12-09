
import { useEffect, useState } from "react";

import {
  loadVoiceModel,
  subscribeToVoice,
  getVoiceState,
} from "../services/tts";

import {
  loadVisionModel,
  subscribeToVision,
  getVisionState,
} from "../services/vision";

function formatMB(bytes) {
  return (bytes / 1000000).toFixed(1);
}

function ModelIcon({ type }) {
  return (
    <div className="model-init-icon">
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        {type === "voice" ? (
          <>
            <path d="M3 10v4" />
            <path d="M7.5 6v12" />
            <path d="M12 3v18" />
            <path d="M16.5 7v10" />
            <path d="M21 10v4" />
          </>
        ) : (
          <>
            <path d="M8 3H5a2 2 0 0 0-2 2v3" />
            <path d="M16 3h3a2 2 0 0 1 2 2v3" />
            <path d="M3 16v3a2 2 0 0 0 2 2h3" />
            <path d="M21 16v3a2 2 0 0 1-2 2h-3" />
            <path d="M7 12h10" />
          </>
        )}
      </svg>
    </div>
  );
}

function ModelRow({
  title,
  type,
  state,
  onRetry,
}) {
  const ready = state.status === "ready";
  const failed = state.status === "error";
  const loading = state.status === "loading";

  const hasProgress =
    type === "voice" && state.total > 0;

  let description = "Queued";

  if (ready) {
    description = "Ready";
  } else if (failed) {
    description = "Temporarily unavailable";
  } else if (loading && hasProgress) {
    description =
      formatMB(state.loaded) +
      " MB / " +
      formatMB(state.total) +
      " MB";
  } else if (loading) {
    description = "Loading model";
  }

  return (
    <div className="model-init-row">
      <ModelIcon type={type} />

      <div className="model-init-content">
        <strong>{title}</strong>

        {loading && (
          <div
            className="voice-init-progress"
            role="progressbar"
            aria-label={title + " loading"}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={
              hasProgress
                ? state.progress
                : undefined
            }
          >
            <div
              className={
                hasProgress ? "" : "indeterminate"
              }
              style={
                hasProgress
                  ? { width: state.progress + "%" }
                  : undefined
              }
            />
          </div>
        )}

        <span
          className={
            ready
              ? "model-ready"
              : failed
                ? "model-failed"
                : "model-description"
          }
        >
          {description}
        </span>
      </div>

      {ready && (
        <span
          className="model-ready-icon"
          aria-label="Ready"
        >
          ✓
        </span>
      )}

      {loading && hasProgress && (
        <span className="model-percent">
          {state.progress}%
        </span>
      )}

      {failed && (
        <button
          type="button"
          className="eve-text-button"
          onClick={onRetry}
        >
          Retry
        </button>
      )}

      {!ready && !failed && !loading && (
        <span className="model-description">
          …
        </span>
      )}
    </div>
  );
}

export default function ModelInitializer() {
  const [voice, setVoice] = useState(getVoiceState);
  const [vision, setVision] = useState(getVisionState);

  useEffect(() => {
    const unsubscribeVoice =
      subscribeToVoice(setVoice);

    const unsubscribeVision =
      subscribeToVision(setVision);

    loadVoiceModel().catch(() => {});
    loadVisionModel().catch(() => {});

    return () => {
      unsubscribeVoice();
      unsubscribeVision();
    };
  }, []);

  if (
    voice.status === "ready" &&
    vision.status === "ready"
  ) {
    return null;
  }

  return (
    <section
      className="model-initializer"
      aria-label="Local AI initialization"
    >
      <div className="model-init-heading">
        <strong>Initializing E.V.E.</strong>
        <span>Preparing local AI capabilities</span>
      </div>

      <ModelRow
        title="Natural voice"
        type="voice"
        state={voice}
        onRetry={() =>
          loadVoiceModel().catch(() => {})
        }
      />

      <ModelRow
        title="Object recognition"
        type="vision"
        state={vision}
        onRetry={() =>
          loadVisionModel().catch(() => {})
        }
      />

      <div className="model-init-footer">
        You can continue exploring E.V.E.
        while the models initialize.
      </div>
    </section>
  );
}
