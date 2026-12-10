
function abortError() {
  return new DOMException(
    "Camera request cancelled",
    "AbortError"
  );
}

async function getCameraPermission() {
  try {
    const permission =
      await navigator.permissions.query({
        name: "camera",
      });

    return permission.state;
  } catch {
    return "unknown";
  }
}

async function openPermissionDialog(signal) {
  signal?.throwIfAborted();

  const [originalTab] = await chrome.tabs.query({
    active: true,
    currentWindow: true,
  });

  signal?.throwIfAborted();

  const url = new URL(
    chrome.runtime.getURL("setup/index.html")
  );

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

    function cleanup() {
      chrome.tabs.onRemoved.removeListener(onRemoved);

      signal?.removeEventListener("abort", onAbort);
    }

    function finish(error) {
      if (finished) return;

      finished = true;
      cleanup();

      if (error) {
        reject(error);
      } else {
        resolve();
      }
    }

    function onRemoved(tabId) {
      if (tabId === tab.id) {
        finish();
      }
    }

    function onAbort() {
      chrome.tabs.remove(tab.id).catch(() => {});
      finish(abortError());
    }

    chrome.tabs.onRemoved.addListener(onRemoved);

    signal?.addEventListener(
      "abort",
      onAbort,
      { once: true }
    );

    if (signal?.aborted) {
      onAbort();
      return;
    }

    chrome.tabs.get(tab.id).catch(() => {
      finish();
    });
  });

  signal?.throwIfAborted();

  const permission = await getCameraPermission();

  if (permission === "denied") {
    throw new Error(
      "Camera access is blocked in Chrome."
    );
  }
}

async function requestStream(signal) {
  signal?.throwIfAborted();

  const stream =
    await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 20, max: 30 },
      },
      audio: false,
    });

  if (signal?.aborted) {
    stream.getTracks().forEach(track => track.stop());
    throw abortError();
  }

  return stream;
}

export async function startCamera(
  video,
  signal,
  onStatus
) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Camera access is unavailable.");
  }

  if (!video) {
    throw new Error("Camera preview is unavailable.");
  }

  let stream;

  try {
    onStatus?.("requesting");

    try {
      stream = await requestStream(signal);

    } catch (error) {
      if (error.name !== "NotAllowedError") {
        throw error;
      }

      signal?.throwIfAborted();

      onStatus?.("permission");

      await openPermissionDialog(signal);

      onStatus?.("requesting");

      stream = await requestStream(signal);
    }

    signal?.throwIfAborted();

    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;

    await video.play();

    signal?.throwIfAborted();

    return stream;

  } catch (error) {
    stream?.getTracks().forEach(track => track.stop());

    if (stream && video.srcObject === stream) {
      video.srcObject = null;
    }

    if (error.name === "NotAllowedError") {
      throw new Error(
        "Camera access was not granted. " +
        "Check Chrome and macOS camera permissions."
      );
    }

    if (error.name === "NotFoundError") {
      throw new Error("No camera was found.");
    }

    if (error.name === "NotReadableError") {
      throw new Error(
        "The camera may be in use by another application."
      );
    }

    throw error;
  }
}

export function stopCamera(video) {
  const stream = video?.srcObject;

  if (stream?.getTracks) {
    stream.getTracks().forEach(track => track.stop());
  }

  if (video) {
    video.pause();
    video.srcObject = null;
  }
}
