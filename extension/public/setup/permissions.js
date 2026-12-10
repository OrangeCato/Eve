
const params =
  new URLSearchParams(location.search);

const type =
  params.get("type") === "microphone"
    ? "microphone"
    : "camera";

const returnTab = Number(
  params.get("returnTab")
);

const status = document.getElementById("status");
const retry = document.getElementById("retry");
const cancel = document.getElementById("cancel");

document.title =
  "E.V.E. — " + type + " access";

const heading = document.querySelector("h2");

if (heading) {
  heading.textContent =
    "Allow " + type + " access";
}

status.textContent =
  "Waiting for your browser permission.";

retry.textContent = "Allow " + type;

let requesting = false;
let cancelled = false;

async function closePage() {
  const current =
    await chrome.tabs.getCurrent();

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
    stream =
      await navigator.mediaDevices.getUserMedia({
        video: type === "camera",
        audio: type === "microphone",
      });

    stream.getTracks().forEach(
      track => track.stop()
    );

    if (cancelled) return;

    status.textContent =
      "Permission granted.";

    await closePage();

  } catch (error) {
    status.textContent =
      "Could not access your " + type +
      ". Check Chrome and system permissions.";

    retry.hidden = false;

    console.warn(
      error.name,
      error.message
    );

  } finally {
    requesting = false;

    stream?.getTracks().forEach(
      track => track.stop()
    );
  }
}

retry.addEventListener(
  "click",
  requestPermission
);

cancel.addEventListener("click", () => {
  cancelled = true;
  closePage().catch(console.warn);
});

requestPermission();
