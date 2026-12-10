
const params = new URLSearchParams(location.search);
const returnTab = Number(params.get("returnTab"));

const status = document.getElementById("status");
const retry = document.getElementById("retry");
const cancel = document.getElementById("cancel");

let requesting = false;
let cancelled = false;

async function closePage() {
  const current = await chrome.tabs.getCurrent();

  if (returnTab > 0) {
    await chrome.tabs.update(returnTab, {
      active: true,
    }).catch(() => {});
  }

  if (current?.id) {
    await chrome.tabs.remove(current.id);
  }
}

async function requestPermission() {
  if (requesting || cancelled) return;

  requesting = true;
  retry.hidden = true;

  let stream;

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: true,
      audio: false,
    });

    stream.getTracks().forEach(track => track.stop());

    if (cancelled) return;

    status.textContent = "Camera allowed.";

    await closePage();

  } catch (error) {
    status.textContent =
      "Camera access was not granted. " +
      "Please allow it in Chrome and try again.";

    retry.hidden = false;

    console.warn(error.name, error.message);

  } finally {
    requesting = false;

    stream?.getTracks().forEach(track => track.stop());
  }
}

retry.addEventListener("click", requestPermission);

cancel.addEventListener("click", () => {
  cancelled = true;
  closePage().catch(console.warn);
});

requestPermission();
