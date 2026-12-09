
import {
  useEffect,
  useRef,
  useState,
} from "react";

import { eveChat } from "../api/eve";


const SUGGESTIONS = [
  "What can you do?",
  "How does object recognition work?",
  "Explain hand tracking in simple terms.",
];


export default function ChatPanel({
  speech,
  vision,
  includeVisualContext,
  setIncludeVisualContext,
  suggestedQuestion,
  onSuggestionConsumed,
  onBusyChange,
  active,
}) {
  const [input, setInput] = useState("");
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const requestRef = useRef(null);
  const inputRef = useRef(null);
  const conversationRef = useRef(null);

  const currentRef = useRef({ speech, active });

  useEffect(() => {
    currentRef.current = { speech, active };
  }, [speech, active]);


  useEffect(() => {
    if (suggestedQuestion) {
      setInput(suggestedQuestion);
      onSuggestionConsumed?.();
    }
  }, [suggestedQuestion, onSuggestionConsumed]);


  useEffect(() => {
    if (active) {
      conversationRef.current?.scrollTo({
        top: conversationRef.current.scrollHeight,
        behavior: "smooth",
      });
    }
  }, [history, busy, active]);


  useEffect(() => {
    return () => {
      const controller = requestRef.current;

      requestRef.current = null;
      controller?.abort();
    };
  }, []);


  async function submit(event) {
    event.preventDefault();

    const question = input.trim();

    if (!question || requestRef.current) {
      return;
    }

    const controller = new AbortController();

    requestRef.current = controller;

    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: question,
    };

    const previousHistory = history.slice(-6).map(
      (message) => ({
        role: message.role,
        content: message.content.slice(0, 2000),
      })
    );

    const objects = includeVisualContext
      ? vision.labels
      : [];

    setHistory((previous) => [
      ...previous,
      userMessage,
    ]);

    setInput("");
    setError("");
    setBusy(true);
    onBusyChange?.(true);

    speech.stopSpeaking();

    let timedOut = false;

    const timeout = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, 75000);

    try {
      const result = await eveChat({
        question,
        history: previousHistory,
        objects,
        signal: controller.signal,
      });

      if (
        controller.signal.aborted ||
        requestRef.current !== controller
      ) {
        return;
      }

      setHistory((previous) => [
        ...previous,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: result.answer,
        },
      ]);

      setIncludeVisualContext(false);

      if (currentRef.current.active) {
        currentRef.current.speech.speak(result.answer);
      }

    } catch (error) {
      if (requestRef.current !== controller) {
        return;
      }

      setHistory((previous) =>
        previous.filter(
          (message) => message.id !== userMessage.id
        )
      );

      setInput((previous) => previous || question);

      if (timedOut) {
        setError(
          "The conversation service is taking longer " +
          "than expected. Please try again."
        );
      } else if (error.name !== "AbortError") {
        setError(
          error.message ||
          "Conversation is temporarily unavailable."
        );
      }

    } finally {
      clearTimeout(timeout);

      if (requestRef.current === controller) {
        requestRef.current = null;
        setBusy(false);
        onBusyChange?.(false);
      }
    }
  }


  function startListening() {
    if (speech.listening) {
      speech.stopListening();

      return;
    }

    speech.listen((text) => {
      setInput(text.slice(0, 1000));
    });
  }


  function clearConversation() {
    if (busy) return;

    speech.stopSpeaking();
    speech.stopListening();
    speech.clearError();

    setHistory([]);
    setInput("");
    setError("");
    setIncludeVisualContext(false);
  }


  return (
    <div className="feature-panel chat-panel">
      <div className="feature-heading">
        <span className="eyebrow">
          Conversation
        </span>

        <h2>Ask E.V.E.</h2>

        <p>
          Speak or type a question. You can also
          discuss objects detected by the vision system.
        </p>
      </div>

      <div
        className="eve-conversation"
        ref={conversationRef}
        aria-live="polite"
      >
        {!history.length && (
          <div className="chat-welcome">
            <span className="chat-welcome-symbol">
              ✦
            </span>

            <h3>How can I help?</h3>

            <p className="muted">
              Ask a question or try one of these.
            </p>

            <div className="chat-suggestions">
              {SUGGESTIONS.map((question, index) => (
                <button
                  key={question}
                  type="button"
                  className="eve-button"
                  data-eve-action={`suggestion-${index}`}
                  onClick={() => setInput(question)}
                >
                  {question}
                </button>
              ))}
            </div>
          </div>
        )}

        {history.map((message) => (
          <div
            key={message.id}
            className={
              `eve-message message-${message.role}`
            }
          >
            <span className="message-label">
              {message.role === "user"
                ? "You"
                : "E.V.E."}
            </span>

            <div>{message.content}</div>
          </div>
        ))}

        {busy && (
          <div className="eve-loading" role="status">
            <span className="eve-spinner" />
            Processing your question...
          </div>
        )}
      </div>

      {error && (
        <div className="eve-notice" role="status">
          <strong>Conversation interrupted</strong>

          <p>{error}</p>

          <p className="small">
            Your question has been kept.
            Local vision and gesture features remain
            available.
          </p>
        </div>
      )}

      {speech.error && (
        <div className="eve-notice">
          {speech.error}
        </div>
      )}

      {vision.labels.length > 0 && (
        <div className="visual-context">
          <label>
            <input
              type="checkbox"
              checked={includeVisualContext}
              disabled={busy}
              onChange={(event) =>
                setIncludeVisualContext(
                  event.target.checked
                )
              }
            />

            Include latest scan in this question
          </label>

          {includeVisualContext && (
            <div className="object-tags">
              {vision.labels.map((label) => (
                <span key={label}>{label}</span>
              ))}
            </div>
          )}
        </div>
      )}

      <form className="eve-composer" onSubmit={submit}>
        <textarea
          ref={inputRef}
          value={input}
          maxLength={1000}
          rows={2}
          aria-label="Question for E.V.E."
          placeholder={
            speech.listening
              ? "Listening..."
              : "Ask E.V.E. something..."
          }
          onChange={(event) =>
            setInput(event.target.value)
          }
          onKeyDown={(event) => {
            if (
              event.key === "Enter" &&
              !event.shiftKey &&
              !event.nativeEvent.isComposing
            ) {
              event.preventDefault();

              event.currentTarget.form?.requestSubmit();
            }
          }}
        />

        <div className="composer-actions">
          <button
            type="button"
            className={
              "eve-button " +
              (speech.listening ? "selected" : "")
            }
            disabled={!speech.canListen || busy}
            onClick={startListening}
            aria-label={
              speech.listening
                ? "Stop microphone"
                : "Start microphone"
            }
          >
            {speech.listening
              ? "Stop mic"
              : "Microphone"}
          </button>

          {busy ? (
            <button
              type="button"
              className="eve-button"
              data-eve-action="stop-chat"
              onClick={() =>
                requestRef.current?.abort()
              }
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              className="eve-button primary"
              data-eve-action="send-question"
              disabled={!input.trim()}
            >
              {error ? "Try again" : "Send ↑"}
            </button>
          )}
        </div>
      </form>

      <div className="chat-footer">
        <span className="muted small">
          {speech.canListen
            ? "Voice input available"
            : "Text input available"}
        </span>

        <button
          type="button"
          className="eve-text-button"
          data-eve-action="clear-chat"
          disabled={busy}
          onClick={clearConversation}
        >
          Clear conversation
        </button>
      </div>
    </div>
  );
}
