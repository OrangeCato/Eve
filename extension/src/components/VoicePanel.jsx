
import {
  useEffect,
  useRef,
  useState,
} from "react";

import {
    loadLocalVoice,
    speakLocal,
  } from "../voice/synthesis.js";

import {
  checkLocalSpeech,
  installLocalSpeech,
  ensureMicrophone,
  createMicrophone,
  startLocalRecognition,
} from "../voice/recognition.js";

import {
    WakeWord,
    COMMAND_WINDOW,
  } from "../voice/wake-word.js";

import {
    executeVoiceCommand,
  } from "../intelligence/intent-router.js";

import {
  parseCommand,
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

    const [speechEnabled, setSpeechEnabled] =
    useState(() => {
      return localStorage.getItem(
        "eve.spokenResponses"
      ) !== "false";
    });
  
  const speechReadyRef = useRef(false);
  
  const [speechStatus, setSpeechStatus] =
    useState("off");
  
  const [speechProgress, setSpeechProgress] =
    useState(null);

    useEffect(() => {
        localStorage.setItem(
          "eve.spokenResponses",
          String(speechEnabled)
        );
      }, [speechEnabled]);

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

  
async function prepareSpeech({
  signal,
  playTest = false,
} = {}) {
  if (signal?.aborted) return false;

  if (!speechReadyRef.current) {
    setSpeechStatus("loading");
    setSpeechProgress(null);
  }

  try {
    await loadLocalVoice(event => {
      if (signal?.aborted) return;

      if (
        event.status === "progress" &&
        typeof event.progress === "number" &&
        event.file?.endsWith(".onnx")
      ) {
        setSpeechProgress(
          Math.min(
            100,
            Math.max(
              0,
              Math.round(event.progress)
            )
          )
        );
      }
    });

    signal?.throwIfAborted();

    setSpeechProgress(null);

    if (playTest) {
      setSpeechStatus("testing");

      await speakLocal(
        "Hello. I'm Eve. My voice is ready.",
        { signal }
      );
    }

    signal?.throwIfAborted();

    speechReadyRef.current = true;

    setSpeechStatus("ready");

    console.info("[EVE TTS] Voice model ready");

    return true;

  } catch (error) {
    if (signal?.aborted) {
      setSpeechStatus(
        speechReadyRef.current ? "ready" : "off"
      );

      return false;
    }

    speechReadyRef.current = false;

    setSpeechStatus("error");

    setError(
      "Voice output: " + error.message
    );

    console.error(
      "[EVE TTS] Initialization failed:",
      error
    );

    return false;
  }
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

  const controller = new AbortController();

  controllerRef.current = controller;

  const signal = controller.signal;

  let executing = false;
  let speaking = false;
  let conversationVersion = 0;

  let audioTrack = null;
  let stopRecognition = null;
  let turnController = null;


  // SESSION FAILURE

  function fail(message) {
    if (signal.aborted) return;

    stopListening();

    setError(message);
  }


  // RECOGNITION LIFECYCLE

  async function startListening() {
    if (signal.aborted) return;

    try {
      const stop = await startLocalRecognition({
        signal,
        audioTrack,

        onStatus: next => {
          if (!signal.aborted && !speaking) {
            setStatus(next);
          }
        },

        onTranscript: handleTranscript,
        onError: fail,
      });

      if (signal.aborted) {
        stop?.();
        return;
      }

      stopRecognition = stop;

    } catch (error) {
      if (!signal.aborted) {
        fail(error.message);
      }
    }
  }


  // SPOKEN FEEDBACK

  async function speakReply(text) {
    if (
      !speechEnabled ||
      signal.aborted ||
      speaking
    ) {
      return;
    }

    speaking = true;

    clearTimeout(wakeTimer.current);

    console.info(
      "[EVE TTS] Reply requested:",
      JSON.stringify({
        enabled: speechEnabled,
        ready: speechReadyRef.current,
        aborted: signal.aborted,
      })
    );

    try {
      // Prevent recognition of E.V.E.'s own voice.

      stopRecognition?.();
      stopRecognition = null;

      if (audioTrack) {
        audioTrack.enabled = false;
      }

      setStatus("speaking");

      // Recover if the voice model is not ready.

      if (!speechReadyRef.current) {
        console.info(
          "[EVE TTS] Preparing voice model"
        );

        const ready = await prepareSpeech({
          signal,
          playTest: false,
        });

        if (!ready || signal.aborted) {
          return;
        }
      }

      signal.throwIfAborted();

      console.info(
        "[EVE TTS] Generating speech"
      );

      await speakLocal(text, { signal });

      console.info(
        "[EVE TTS] Speech completed"
      );

    } catch (error) {
      if (!signal.aborted) {
        setError(
          "Voice output: " + error.message
        );

        console.error(
          "[EVE TTS] Speech failed:",
          error
        );
      }

    } finally {
      if (!signal.aborted) {
        // Allow speaker audio to settle.

        await new Promise(
          resolve => setTimeout(resolve, 300)
        );
      }

      speaking = false;

      if (!signal.aborted) {
        if (audioTrack) {
          audioTrack.enabled = true;
        }

        setStatus("reconnecting");

        await startListening();
      }
    }
  }


  // AUTOMATIC STANDBY

  function scheduleStandby() {
    clearTimeout(wakeTimer.current);

    wakeTimer.current = setTimeout(() => {
      if (
        signal.aborted ||
        executing ||
        speaking
      ) {
        return;
      }

      void endConversation(
        "Going back to standby."
      );

    }, COMMAND_WINDOW);
  }

  function renewConversation() {
    wakeRef.current.renew();

    setAwake(true);

    scheduleStandby();
  }


  // END CONVERSATION

  async function endConversation(reply) {
    if (signal.aborted) return;

    conversationVersion++;

    const version = conversationVersion;

    turnController?.abort();
    turnController = null;

    executing = true;

    clearTimeout(wakeTimer.current);

    wakeRef.current.reset();

    setAwake(false);
    setLastCommand("");
    setMessage(reply);

    try {
      await speakReply(reply);

    } finally {
      if (
        !signal.aborted &&
        version === conversationVersion
      ) {
        executing = false;

        setMessage('Say "Hey Eve".');
      }
    }
  }


  // PROCESS SPOKEN INSTRUCTIONS

  async function handleTranscript(transcript) {
    if (signal.aborted || speaking) return;

    const event =
      wakeRef.current.consume(transcript);

    if (!event) return;


    // THANKS EVE

    if (event.type === "sleep") {
      setError("");

      await endConversation(
        "You're welcome."
      );

      return;
    }


    // HEY EVE

    if (event.type === "wake") {
      if (executing) return;

      executing = true;

      const version = ++conversationVersion;

      clearTimeout(wakeTimer.current);

      wakeRef.current.renew();

      setAwake(true);
      setError("");
      setMessage("Yes? I'm listening.");

      try {
        await speakReply(
          "Yes? I'm listening."
        );

      } finally {
        if (
          !signal.aborted &&
          version === conversationVersion
        ) {
          executing = false;

          renewConversation();
        }
      }

      return;
    }


    // STOP LISTENING

    const command =
      parseCommand(event.text);

    if (command.type === "stop-listening") {
      conversationVersion++;

      turnController?.abort();

      stopListening();

      return;
    }


    // IGNORE OVERLAPPING COMMANDS

    if (executing) return;

    executing = true;

    clearTimeout(wakeTimer.current);

    wakeRef.current.renew();

    setAwake(true);
    setLastCommand(event.text);
    setError("");

    const version = ++conversationVersion;

    const turn = new AbortController();

    turnController = turn;

    const commandSignal = AbortSignal.any([
      signal,
      turn.signal,
    ]);

    const canExecute = () =>
      !commandSignal.aborted &&
      version === conversationVersion;

    setMessage(
      "Understanding your request..."
    );

    try {
      const result =
        await executeVoiceCommand(
          event.text,
          {
            signal: commandSignal,
            canExecute,
          }
        );

      if (!canExecute()) return;

      const reply =
        typeof result === "string" &&
        result.trim()
          ? result
          : "I received your request.";

      setMessage(reply);

      console.info(
        "[EVE TTS] Command response requested"
      );

      await speakReply(reply);

    } catch (error) {
      if (canExecute()) {
        const reply =
          "Sorry, I couldn't complete that request.";

        setError(error.message);
        setMessage(reply);

        await speakReply(reply);
      }

    } finally {
      if (turnController === turn) {
        turnController = null;
      }

      if (canExecute()) {
        executing = false;

        renewConversation();
      }
    }
  }


  // INITIALIZE LOCAL VOICE

  try {
    await ensureMicrophone(signal);

    signal.throwIfAborted();

    if (speechEnabled) {
      setMessage(
        "Preparing E.V.E.'s voice..."
      );

      const ready = await prepareSpeech({
        signal,
        playTest: true,
      });

      signal.throwIfAborted();

      console.info(
        "[EVE TTS] Initialization result:",
        ready
      );
    }

    signal.throwIfAborted();

    setMessage("Starting microphone...");

    audioTrack =
      await createMicrophone(signal);

    signal.throwIfAborted();

    setMessage('Say "Hey Eve".');

    await startListening();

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
        speaking: "Speaking",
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
                    (status === "listening" && awake) ||
                        status === "speaking"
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
                  ? message || "Preparing voice control..."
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
            disabled={
                !enabled &&
                (
                  speechStatus === "loading" ||
                  speechStatus === "testing"
                )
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



<div className="speech-output">

  <div className="speech-setting-row">

    <strong>Spoken responses</strong>

    <button
      type="button"
      role="switch"
      aria-label="Spoken responses"
      aria-checked={speechEnabled}
      className={
        "eve-switch " +
        (speechEnabled ? "is-on" : "")
      }
      disabled={
        enabled ||
        speechStatus === "loading" ||
        speechStatus === "testing"
      }
      onClick={() =>
        setSpeechEnabled(previous => !previous)
      }
    >
      <span />
    </button>

  </div>

  {!speechEnabled && (
    <p className="speech-caption">
      Text feedback only.
    </p>
  )}

  {speechEnabled &&
    speechStatus === "off" && (
      <p className="speech-caption">
        Automatically prepares when voice is enabled.
      </p>
  )}

  {speechEnabled &&
    speechStatus === "loading" && (
      <>

        <div
          className="model-progress"
          role="progressbar"
          aria-label="Preparing local voice model"
          aria-valuenow={
            speechProgress ?? undefined
          }
        >
          <div
            className="model-progress-fill"
            style={
              speechProgress == null
                ? {}
                : {
                    width: speechProgress + "%",
                    left: 0,
                    animation: "none",
                  }
            }
          />
        </div>

        <p className="speech-caption">
          {speechProgress == null
            ? "Preparing Kokoro..."
            : `Downloading model: ${speechProgress}%`}
        </p>

      </>
  )}

  {speechEnabled &&
    speechStatus === "testing" && (
      <p className="speech-caption">
        Testing local voice...
      </p>
  )}

  {speechEnabled &&
    speechStatus === "ready" && (
      <p className="speech-caption">
        Local voice model ready.
      </p>
  )}

  {speechEnabled &&
    speechStatus === "error" && (
      <p className="speech-caption">
        Voice output unavailable.
        Text feedback is still supported.
      </p>
  )}

  {speechEnabled && !enabled && (
    <button
      disabled={
        speechStatus === "loading" ||
        speechStatus === "testing"
      }
      onClick={() =>
        prepareSpeech({ playTest: true })
      }
    >
      Test voice
    </button>
  )}

</div>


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

                ["Search for X", "Search within the current website"],
                ["Google X", "Search Google explicitly"],
                ["Play X", "Find music or videos"],
                ["Play the second one", "Open a numbered YouTube result"],
                ["Pause", "Pause current media"],
                ["Resume", "Resume current media"],
                ["Volume up", "Increase media volume"],
                ["Volume down", "Decrease media volume"],
                ["Mute video", "Mute current media"],
                ["Unmute video", "Unmute current media"],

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
