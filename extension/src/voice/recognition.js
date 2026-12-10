
export const LANGUAGE = "en-US";

const OPTIONS = {
  langs: [LANGUAGE],
  processLocally: true,
};

function getRecognitionClass() {
  const candidates = [
    window.SpeechRecognition,
    window.webkitSpeechRecognition,
  ];

  return candidates.find(
    Recognition =>
      Recognition &&
      "processLocally" in Recognition.prototype &&
      typeof Recognition.available === "function" &&
      typeof Recognition.install === "function"
  ) || null;
}

export async function checkLocalSpeech() {
  const Recognition = getRecognitionClass();

  if (!Recognition) {
    return "unsupported";
  }

  return Recognition.available(OPTIONS);
}

export async function installLocalSpeech() {
  const Recognition = getRecognitionClass();

  if (!Recognition) {
    throw new Error(
      "On-device speech recognition is unsupported."
    );
  }

  return Recognition.install(OPTIONS);
}

async function requestMicrophone() {
  const stream =
    await navigator.mediaDevices.getUserMedia({
      audio: true,
      video: false,
    });

  stream.getTracks().forEach(
    track => track.stop()
  );
}

export async function createMicrophone(signal) {
    signal.throwIfAborted();
  
    const stream =
      await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
        video: false,
      });
  
    const release = () => {
      stream.getTracks().forEach(
        track => track.stop()
      );
    };
  
    if (signal.aborted) {
      release();
      signal.throwIfAborted();
    }
  
    signal.addEventListener(
      "abort",
      release,
      { once: true }
    );
  
    const track = stream.getAudioTracks()[0];
  
    console.debug("[EVE] Microphone settings", {
      echoCancellation:
        track.getSettings().echoCancellation,
      noiseSuppression:
        track.getSettings().noiseSuppression,
      autoGainControl:
        track.getSettings().autoGainControl,
    });
  
    return track;
  }

export async function ensureMicrophone(signal) {
  signal.throwIfAborted();

  try {
    await requestMicrophone();
    signal.throwIfAborted();
    return;
  } catch (error) {
    signal.throwIfAborted();

    if (error.name !== "NotAllowedError") {
      throw error;
    }
  }

  // Chrome may suppress media permission
  // prompts inside extension side panels.

  const [originalTab] = await chrome.tabs.query({
    active: true,
    currentWindow: true,
  });

  signal.throwIfAborted();

  const url = new URL(
    chrome.runtime.getURL("setup/index.html")
  );

  url.searchParams.set("type", "microphone");

  if (originalTab?.id) {
    url.searchParams.set(
      "returnTab",
      String(originalTab.id)
    );
  }

  const tab = await chrome.tabs.create({
    url: url.href,
    windowId: originalTab?.windowId,
  });

  await new Promise((resolve, reject) => {
    let finished = false;

    function finish(error) {
      if (finished) return;
      finished = true;

      chrome.tabs.onRemoved.removeListener(
        onRemoved
      );

      signal.removeEventListener(
        "abort",
        onAbort
      );

      if (error) reject(error);
      else resolve();
    }

    function onRemoved(tabId) {
      if (tabId === tab.id) {
        finish();
      }
    }

    function onAbort() {
      chrome.tabs.remove(tab.id)
        .catch(() => {});

      finish(new DOMException(
        "Cancelled",
        "AbortError"
      ));
    }

    chrome.tabs.onRemoved.addListener(
      onRemoved
    );

    signal.addEventListener(
      "abort",
      onAbort,
      { once: true }
    );

    if (signal.aborted) {
      onAbort();
      return;
    }

    chrome.tabs.get(tab.id)
      .catch(() => finish());
  });

  signal.throwIfAborted();

  await requestMicrophone();

  signal.throwIfAborted();
}

export function startLocalRecognition({
  signal,
  audioTrack,
  onTranscript,
  onStatus,
  onError,
}) {
  const Recognition = getRecognitionClass();

  if (!Recognition) {
    throw new Error(
      "Local speech recognition is unavailable."
    );
  }

  signal.throwIfAborted();

  const recognition = new Recognition();

  recognition.lang = LANGUAGE;
  recognition.processLocally = true;
  recognition.continuous = true;
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;

  // Never start if local processing
  // cannot be explicitly enabled.

  if (recognition.processLocally !== true) {
    throw new Error(
      "Could not enforce local speech processing."
    );
  }

  let stopped = false;
  let restartTimer = null;

  function stop() {
    if (stopped) return;

    stopped = true;

    clearTimeout(restartTimer);

    recognition.onstart = null;
    recognition.onend = null;
    recognition.onerror = null;
    recognition.onresult = null;

    signal.removeEventListener(
      "abort",
      stop
    );

    try {
      recognition.abort();
    } catch {
      // Already stopped.
    }
  }

  function fail(message) {
    stop();
    onError?.(message);
  }

  function start() {
    if (stopped || signal.aborted) return;

    try {
      recognition.start(audioTrack);
    } catch (error) {
      fail(error.message);
    }
  }

  recognition.onstart = () => {
    if (!stopped) {
      onStatus?.("listening");
    }
  };

  recognition.onresult = event => {
    if (stopped || signal.aborted) return;

    for (
      let i = event.resultIndex;
      i < event.results.length;
      i++
    ) {
      const result = event.results[i];

      if (result.isFinal) {
        const transcript =
          result[0].transcript.trim();

        if (transcript) {
          onTranscript?.(transcript);
        }
      }
    }
  };

  recognition.onerror = event => {
    if (stopped || signal.aborted) return;

    if (event.error === "no-speech") {
      return;
    }

    fail(
      "Local speech recognition: " +
      event.error
    );
  };

  recognition.onend = () => {
    if (stopped || signal.aborted) return;

    onStatus?.("reconnecting");

    restartTimer = setTimeout(
      start,
      600
    );
  };

  signal.addEventListener(
    "abort",
    stop,
    { once: true }
  );

  start();

  return stop;
}
