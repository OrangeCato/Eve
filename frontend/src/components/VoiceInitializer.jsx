
import { useEffect, useState } from "react";

import {
  loadVoiceModel,
  subscribeToVoice,
  getVoiceState,
} from "../services/tts";

function formatMB(bytes) {
  return (bytes / 1000000).toFixed(1);
}

export default function VoiceInitializer() {
  const [voice, setVoice] = useState(getVoiceState);

  useEffect(() => {
    return subscribeToVoice(setVoice);
  }, []);

  useEffect(() => {
    loadVoiceModel().catch(() => {});
  }, []);

  if (voice.status === "ready") {
    return null;
  }

  const failed = voice.status === "error";
  const hasProgress = voice.total > 0;
  const initializing = hasProgress && voice.progress >= 99;

  const cardClass = failed
    ? "voice-initializer voice-init-error"
    : "voice-initializer";

  const heading = failed
    ? "Voice initialization interrupted"
    : "Initializing E.V.E.'s voice";

  const subtitle = failed
    ? "Other features remain available"
    : initializing
      ? "Initializing speech engine"
      : "Initial model download";

  const progressText = hasProgress
    ? formatMB(voice.loaded) +
      " MB / " +
      formatMB(voice.total) +
      " MB"
    : "Preparing model files";

  const progressStyle = hasProgress
    ? { width: voice.progress + "%" }
    : undefined;

  function retry() {
    loadVoiceModel().catch(() => {});
  }

  return (
    <section
      className={cardClass}
      aria-label="Voice initialization"
    >
      <div className="voice-init-header">
        <div className="voice-init-icon">
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.7"
            strokeLinecap="round"
            aria-hidden="true"
          >
            <path d="M3 10v4" />
            <path d="M7.5 6v12" />
            <path d="M12 3v18" />
            <path d="M16.5 7v10" />
            <path d="M21 10v4" />
          </svg>
        </div>

        <div className="voice-init-description">
          <strong>{heading}</strong>
          <span>{subtitle}</span>
        </div>

        {!failed && hasProgress && (
          <span className="voice-init-percent">
            {voice.progress}%
          </span>
        )}
      </div>

      {!failed && (
        <div
          className="voice-init-progress"
          role="progressbar"
          aria-label="Voice model download"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={
            hasProgress ? voice.progress : undefined
          }
        >
          <div
            className={hasProgress ? "" : "indeterminate"}
            style={progressStyle}
          />
        </div>
      )}

      <div className="voice-init-footer">
        {failed ? (
          <>
            <span>
              E.V.E.'s natural voice is temporarily
              unavailable.
            </span>

            <button
              type="button"
              className="eve-button"
              onClick={retry}
            >
              Retry
            </button>
          </>
        ) : (
          <span>
            {progressText}
            {" · "}
            You can continue exploring E.V.E.
          </span>
        )}
      </div>
    </section>
  );
}
