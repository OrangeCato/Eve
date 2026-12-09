
export default function StatusBar({ speech }) {
  return (
    <header className="eve-header">
      <div className="eve-brand">
        <span className="eve-brand-mark" />

        <h1>E.V.E.</h1>
      </div>

      {(speech.speaking ||
        speech.preparingVoice) && (
        <button
          type="button"
          className="eve-button subtle"
          data-eve-action="stop-speaking"
          onClick={speech.stopSpeaking}
        >
          Stop speaking
        </button>
      )}
    </header>
  );
}
