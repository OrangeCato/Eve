
import {
  useEffect,
  useRef,
  useState,
} from "react";

import {
  checkLocalSpeech,
  installLocalSpeech,
  ensureMicrophone,
  startLocalRecognition,
} from "../voice/recognition.js";

import {
  WakeWord,
} from "../voice/wake-word.js";

import {
  parseCommand,
  executeCommand,
} from "../engine/commands.js";


function RestoreTabPermission() {
  const [granted, setGranted] =
    useState(false);

  const [error, setError] =
    useState("");

  const permission = {
    permissions: ["sessions"],
  };

  useEffect(() => {
    let cancelled = false;

    async function check() {
      try {
        const value =
          await chrome.permissions.contains(
            permission
          );

        if (!cancelled) {
          setGranted(value);
        }

      } catch {
        if (!cancelled) {
          setGranted(false);
        }
      }
    }

    check();

    chrome.permissions.onAdded.addListener(
      check
    );

    chrome.permissions.onRemoved.addListener(
      check
    );

    return () => {
      cancelled = true;

      chrome.permissions.onAdded.removeListener(
        check
      );

      chrome.permissions.onRemoved.removeListener(
        check
      );
    };
  }, []);

  async function togglePermission() {
    setError("");

    try {
      if (granted) {
        await chrome.permissions.remove(
          permission
        );

      } else {
        const allowed =
          await chrome.permissions.request(
            permission
          );

        if (!allowed) {
          setError(
            "Restore-tab permission was declined."
          );
        }
      }

      setGranted(
        await chrome.permissions.contains(
          permission
        )
      );

    } catch (error) {
      setError(error.message);
    }
  }

  return (
    <div className="voice-settings">

      <p>
        Restore recently closed tabs using
        Chrome's built-in session restoration.
      </p>

      <button onClick={togglePermission}>
        {granted
          ? "Revoke restore-tab permission"
          : "Enable restore-tab permission"}
      </button>

      {error && (
        <p role="alert">{error}</p>
      )}

    </div>
  );
}

export default function VoicePanel() {
  const controllerRef = useRef(null);
  const wakeRef = useRef(new WakeWord());
  const wakeTimer = useRef(null);

  const [availability, setAvailability] =
    useState("checking");

  const [status, setStatus] =
    useState("off");

  const [awake, setAwake] =
    useState(false);

  const [message, setMessage] =
    useState("");

  const [lastCommand, setLastCommand] =
    useState("");

  const [error, setError] =
    useState("");

  async function checkAvailability() {
    try {
      setAvailability(
        await checkLocalSpeech()
      );
    } catch (error) {
      setAvailability("error");
      setError(error.message);
    }
  }

  async function installLanguage() {
    setError("");
    setAvailability("installing");

    try {
      const installed =
        await installLocalSpeech();

      if (!installed) {
        throw new Error(
          "Language pack installation failed."
        );
      }

      await checkAvailability();

    } catch (error) {
      setError(error.message);
      await checkAvailability();
    }
  }

  function stopListening() {
    controllerRef.current?.abort();
    controllerRef.current = null;
  
    clearTimeout(wakeTimer.current);
  
    wakeRef.current.reset();
  
    setAwake(false);
    setStatus("off");
    setMessage("");
    setLastCommand("");
  }

  function scheduleStandby(signal) {
    clearTimeout(wakeTimer.current);
  
    wakeTimer.current = setTimeout(() => {
      if (!signal.aborted) {
        wakeRef.current.reset();
  
        setAwake(false);
        setMessage('Say "Hey Eve".');
      }
    }, 12000);
  }

  async function enableVoice() {
    if (
      controllerRef.current ||
      availability !== "available"
    ) {
      return;
    }

    setError("");
    setLastCommand("");
    setMessage("");
    setStatus("starting");

    const controller =
      new AbortController();

    controllerRef.current = controller;

    const signal = controller.signal;

    let executing = false;
    let conversationVersion = 0;

    function fail(message) {
      if (signal.aborted) return;

      stopListening();
      setError(message);
    }
    
    async function handleTranscript(transcript) {
      if (signal.aborted) return;
    
      const event =
        wakeRef.current.consume(transcript);
    
      if (!event) return;
    
      // Thanks Eve: end conversation.
    
      if (event.type === "sleep") {
        conversationVersion++;
    
        clearTimeout(wakeTimer.current);
    
        wakeRef.current.reset();
    
        setAwake(false);
        setError("");
        setLastCommand("");
    
        setMessage('Say "Hey Eve".');
    
        return;
      }
    
      // Hey Eve: wake up.
    
      if (event.type === "wake") {
        setAwake(true);
        setMessage("I'm listening.");
    
        scheduleStandby(signal);
    
        return;
      }
    
      const command = parseCommand(event.text);
    
      // Completely disable microphone.
    
      if (command.type === "stop-listening") {
        conversationVersion++;
    
        stopListening();
    
        return;
      }
    
      if (executing) return;
    
      setAwake(true);
    
      scheduleStandby(signal);
    
      setLastCommand(event.text);
      setError("");
    
      if (command.type === "unknown") {
        setMessage("Command not recognized.");
        return;
      }
    
      executing = true;
    
      const commandVersion =
        conversationVersion;
    
      setMessage("Executing command...");
    
      try {
        const result =
          await executeCommand(command);
    
        if (
          !signal.aborted &&
          commandVersion === conversationVersion &&
          wakeRef.current.isAwake()
        ) {
          wakeRef.current.renew();
    
          scheduleStandby(signal);
    
          setMessage(result);
        }
    
      } catch (error) {
        if (
          !signal.aborted &&
          commandVersion === conversationVersion &&
          wakeRef.current.isAwake()
        ) {
          setError(error.message);
          setMessage("Action unavailable.");
        }
    
      } finally {
        executing = false;
      }
    }
    
    try {
      await ensureMicrophone(signal);

      signal.throwIfAborted();

      setMessage('Say "Hey Eve".');

      startLocalRecognition({
        signal,

        onStatus: next => {
          if (!signal.aborted) {
            setStatus(next);
          }
        },

        onTranscript: handleTranscript,
        onError: fail,
      });

    } catch (error) {
      if (!signal.aborted) {
        fail(
          error.message ||
          "Voice initialization failed."
        );
      }
    }
  }

  useEffect(() => {
    checkAvailability();

    return () => {
      controllerRef.current?.abort();

      controllerRef.current = null;

      clearTimeout(wakeTimer.current);
    };
  }, []);

  
  useEffect(() => {
    if (availability !== "downloading") {
      return;
    }
  
    let cancelled = false;
    let timer;
  
    async function pollDownload() {
      try {
        const next = await checkLocalSpeech();
  
        if (cancelled) return;
  
        if (next === "downloading") {
          timer = setTimeout(
            pollDownload,
            2000
          );
  
          return;
        }
  
        setAvailability(next);
  
      } catch (error) {
        if (cancelled) return;
  
        setAvailability("error");
        setError(error.message);
      }
    }
  
    timer = setTimeout(
      pollDownload,
      2000
    );
  
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [availability]);
  
  const enabled =
    status !== "off";

  const labels = {
    off: "Off",
    starting: "Starting",
    listening: "Listening",
    reconnecting: "Reconnecting",
  };

  const needsDownload =
    availability === "downloadable";

  const downloading =
    availability === "downloading" ||
    availability === "installing";

  return (
    <section className="eve-card voice-card">

      <div className="permission-heading">
        <h2>Voice control</h2>

        <span>
            {downloading
                ? "Downloading"
                : status === "listening"
                ? awake
                    ? "Listening"
                    : "Standby"
                : labels[status]}
        </span>
      </div>

      {availability === "checking" && (
        <p>Checking local speech support...</p>
      )}

      {availability === "unsupported" && (
        <p>
          This version of Chrome does not expose
          on-device speech recognition.
          Gesture navigation is still available.
        </p>
      )}

      {availability === "unavailable" && (
        <p>
          The local English speech model
          is unavailable on this device.
        </p>
      )}

      {availability === "error" && (
        <button onClick={checkAvailability}>
          Check compatibility again
        </button>
      )}

      {needsDownload && (
        <>
          <p>
            A one-time English language model
            download is required for local
            voice recognition.
          </p>

          <button
            className="primary"
            onClick={installLanguage}
          >
            Download speech model
          </button>
        </>
      )}

    {downloading && (
    <div className="model-download">

        <div className="model-download-heading">
        <strong>Local speech model</strong>
        <span>Downloading</span>
        </div>

        <div
        className="model-progress"
        role="progressbar"
        aria-label="Downloading local speech model"
        >
        <div className="model-progress-fill" />
        </div>

        <p role="status">
        Preparing on-device speech recognition.
        </p>

        <span className="model-download-caption">
        One time download. No cloud inference.
        </span>

    </div>
    )}


      {availability === "available" && (
        <>
          {enabled ? (
            <div className="voice-activity">

              <div
                className={
                  "voice-wave " +
                  (
                    status === "listening" && awake
                        ? "active"
                        : ""
                  )
                }
                aria-hidden="true"
              >
                {Array.from(
                  { length: 11 },
                  (_, i) => (
                    <span
                      key={i}
                      style={{
                        animationDelay:
                          i * 0.09 + "s",
                      }}
                    />
                  )
                )}
              </div>

              <p role="status">
                {status === "starting"
                  ? "Requesting microphone access..."
                  : status === "reconnecting"
                    ? "Resuming recognition..."
                    : message || 'Say "Hey Eve".'}
              </p>

              <span className="voice-local">
                On-device recognition
              </span>

            </div>
          ) : (
            <p>
              Navigate the browser using your
              voice. Speech recognition runs
              locally on your device.
            </p>
          )}

          {lastCommand && (
            <div className="voice-transcript">
              <span>Last command</span>
              <p>{lastCommand}</p>
            </div>
          )}

          <button
            className={
              enabled ? "" : "primary"
            }
            onClick={
              enabled
                ? stopListening
                : enableVoice
            }
          >
            {status === "starting"
              ? "Cancel"
              : enabled
                ? "Disable voice"
                : "Enable voice"}
          </button>

          <details className="voice-guide">
            <summary>
              Voice commands
            </summary>
            <RestoreTabPermission />

            <div className="gesture-guide">
              {
                [
                ["Hey Eve", "Activate conversation"],

                ["Search for X", "Search Google"],
                ["Search YouTube for X", "Search YouTube"],
                ["Search Wikipedia for X", "Search Wikipedia"],
                ["Search GitHub for X", "Search GitHub"],
                ["Search Reddit for X", "Search Reddit"],

                ["Go to X", "Switch to a website or open it"],
                ["Open X", "Reuse an existing tab when possible"],
                ["Switch to X", "Find an existing tab"],
                ["Open a new X tab", "Always create another tab"],

                ["New tab", "Create a tab"],
                ["Next tab", "Switch right"],
                ["Previous tab", "Switch left"],
                ["First tab", "Activate first tab"],
                ["Last tab", "Activate last tab"],
                ["Go to tab five", "Activate a numbered tab"],

                ["Close tab", "Close the current tab"],
                ["Reopen tab", "Restore a recently closed tab"],
                ["Duplicate tab", "Duplicate the current tab"],
                ["Pin tab", "Pin current tab"],
                ["Unpin tab", "Unpin current tab"],

                ["Go back", "Previous page"],
                ["Go forward", "Next page"],
                ["Refresh", "Reload the page"],

                ["Mute tab", "Mute tab audio"],
                ["Unmute tab", "Restore tab audio"],

                ["Scroll up", "Scroll upwards"],
                ["Scroll down", "Scroll downwards"],
                ["Zoom in", "Increase zoom"],
                ["Zoom out", "Decrease zoom"],
                ["Reset zoom", "Restore 100%"],

                ["Thanks Eve", "Return to standby"],
                ["Stop listening", "Disable microphone"],
                ].map(([name, description]) => (
                <div
                  className="gesture-guide-row"
                  key={name}
                >
                  <strong>{name}</strong>
                  <span>{description}</span>
                </div>
              ))}
            </div>

          </details>
        </>
      )}

      {error && (
        <div className="eve-error" role="alert">
          {error}
        </div>
      )}

    </section>
  );
}
