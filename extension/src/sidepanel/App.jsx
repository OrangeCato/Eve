
import {
  useEffect,
  useRef,
  useState,
} from "react";

import Mascot from "../components/Mascot";
import MotionTrace from "../components/MotionTrace.jsx";

import {
  startCamera,
  stopCamera,
} from "../perception/camera";

import {
  startTracking,
} from "../perception/hand-tracking";

import {
  HAND_CONNECTIONS,
} from "../perception/gestures";

import {
  GestureEngine,
} from "../engine/state-machine";

const WEBSITE_ACCESS = {
  origins: [
    "https://*/*",
    "http://*/*",
  ],
};

const GUIDE = [
  ["Activate", "Show an open palm."],

  ["Move cursor", "Point with your index finger."],

  ["Select", "Pinch and release."],

  ["Scroll down", "Raise two fingers, sweep down and hold."],

  ["Scroll up", "Sweep two fingers upwards and hold."],

  ["Stop scrolling", "Relax your hand."],

  ["Previous tab", "Sweep your entire open hand left."],

  ["Next tab", "Sweep your entire open hand right."],

  ["Repeat swipe", "Relax your hand briefly and swipe again."],

  ["Zoom in", "Show both open palms and move them apart."],

  ["Zoom out", "Show both open palms and bring them together."],

  ["Exit zoom", "Lower either hand."],

  ["Pause", "Relax your hand or move it outside the camera view."],
];

const STANDBY = {
  active: false,
  gesture: "standby",
  message: "Show an open palm to activate.",
};

export default function App() {
  const videoRef = useRef(null);
  const controllerRef = useRef(null);
  const engineRef = useRef(null);

  const [websiteAccess, setWebsiteAccess] =
    useState(null);

  const [cameraStatus, setCameraStatus] =
    useState("idle");

  const [gesture, setGesture] = useState(STANDBY);
  const [hands, setHands] = useState([]);
  const [error, setError] = useState("");

  const [menuOpen, setMenuOpen] =
    useState(false);

  const [menuSection, setMenuSection] =
    useState(null);

  const version =
    chrome.runtime.getManifest().version;

  // WEBSITE PERMISSIONS

  async function checkWebsiteAccess() {
    try {
      const granted =
        await chrome.permissions.contains(
          WEBSITE_ACCESS
        );

      setWebsiteAccess(granted);

    } catch {
      setWebsiteAccess(false);
    }
  }

  async function allowWebsiteAccess() {
    setError("");

    try {
      const granted =
        await chrome.permissions.request(
          WEBSITE_ACCESS
        );

      setWebsiteAccess(granted);

      if (!granted) {
        setError(
          "You can still use E.V.E. on individual " +
          "websites by clicking its toolbar icon."
        );
      }

    } catch (error) {
      setError(error.message);
    }
  }

  async function revokeWebsiteAccess() {
    disableCamera();
    setError("");

    try {
      const removed =
        await chrome.permissions.remove(
          WEBSITE_ACCESS
        );

      await checkWebsiteAccess();

      if (!removed) {
        setError(
          "Website access could not be revoked."
        );
      }

    } catch (error) {
      setError(error.message);
    }
  }

  // CAMERA AND GESTURE ENGINE

  function disableCamera() {
    controllerRef.current?.abort();
    controllerRef.current = null;

    engineRef.current?.disengage();
    engineRef.current = null;

    stopCamera(videoRef.current);

    setCameraStatus("idle");
    setHands([]);
    setGesture(STANDBY);
  }

  async function enableCamera() {
    if (controllerRef.current) return;

    setError("");
    setCameraStatus("requesting");

    const controller = new AbortController();
    controllerRef.current = controller;

    try {
      await startCamera(
        videoRef.current,
        controller.signal,
        status => {
          if (!controller.signal.aborted) {
            setCameraStatus(status);
          }
        }
      );

      controller.signal.throwIfAborted();

      setCameraStatus("loading");

      const engine = new GestureEngine(
        update => setGesture(update),
        message => setError(message)
      );

      engineRef.current = engine;

      await startTracking({
        video: videoRef.current,
        signal: controller.signal,

        onFrame: frame => {
          if (controller.signal.aborted) return;

          setHands(frame.hands);
          engine.handleFrame(frame);
        },

        onError: error => {
          disableCamera();

          setError(
            error.message ||
            "Hand tracking was interrupted."
          );
        },
      });

      if (!controller.signal.aborted) {
        setCameraStatus("ready");
      }

    } catch (error) {
      if (controller.signal.aborted) return;

      disableCamera();

      setError(
        error.message ||
        "Could not initialize gesture control."
      );
    }
  }

  // BROWSER LIFECYCLE

  useEffect(() => {
    const video = videoRef.current;

    checkWebsiteAccess();

    chrome.permissions.onAdded.addListener(
      checkWebsiteAccess
    );

    chrome.permissions.onRemoved.addListener(
      checkWebsiteAccess
    );

    function onTabChanged() {
      engineRef.current?.onPageChanged();
      setError("");
    }

    function onTabUpdated(tabId, change, tab) {
      if (
        tab.active &&
        change.status === "loading"
      ) {
        engineRef.current?.onPageChanged();
        setError("");
      }
    }

    chrome.tabs.onActivated.addListener(
      onTabChanged
    );

    chrome.tabs.onUpdated.addListener(
      onTabUpdated
    );

    return () => {
      chrome.permissions.onAdded.removeListener(
        checkWebsiteAccess
      );

      chrome.permissions.onRemoved.removeListener(
        checkWebsiteAccess
      );

      chrome.tabs.onActivated.removeListener(
        onTabChanged
      );

      chrome.tabs.onUpdated.removeListener(
        onTabUpdated
      );

      controllerRef.current?.abort();
      engineRef.current?.disengage();

      stopCamera(video);
    };
  }, []);

  // INTERFACE STATE

  const cameraEnabled =
    cameraStatus === "loading" ||
    cameraStatus === "ready";

  const busy =
    cameraStatus === "requesting" ||
    cameraStatus === "permission" ||
    cameraStatus === "loading";

  const statusMessages = {
    idle: "Enable your camera to begin.",
    requesting: "Requesting camera access...",
    permission: "Allow camera access in Chrome.",
    loading: "Initializing gesture recognition...",
    ready: gesture.message,
  };

  function toggleMenu() {
    setMenuOpen(open => !open);
    setMenuSection(null);
  }

  function toggleSection(section) {
    setMenuSection(current =>
      current === section
        ? null
        : section
    );
  }

  // INTERFACE

  return (
    <main className="eve-panel">

      {/* HEADER */}

      <header className="eve-header">
        <h1>E.V.E.</h1>

        <button
          className={
            "info-button" +
            (menuOpen ? " is-open" : "")
          }
          aria-label={
            menuOpen
              ? "Close information menu"
              : "Open information menu"
          }
          aria-expanded={menuOpen}
          aria-controls="eve-info-menu"
          onClick={toggleMenu}
        >
          {menuOpen ? "×" : "i"}
        </button>
      </header>

      {/* INFORMATION MENU */}

      {menuOpen && (
        <section
          className="eve-info-menu"
          id="eve-info-menu"
          aria-label="Information and settings"
        >

          {/* GESTURE GUIDE */}

          <button
            className="menu-button"
            aria-expanded={
              menuSection === "guide"
            }
            onClick={() =>
              toggleSection("guide")
            }
          >
            <span>Gesture guide</span>

            <span className="menu-indicator">
              {menuSection === "guide"
                ? "−"
                : "+"}
            </span>
          </button>

          {menuSection === "guide" && (
            <div className="menu-content">
              <div className="gesture-guide">
                {GUIDE.map(
                  ([name, description]) => (
                    <div
                      key={name}
                      className="gesture-guide-row"
                    >
                      <strong>{name}</strong>
                      <span>{description}</span>
                    </div>
                  )
                )}
              </div>
            </div>
          )}

          {/* ABOUT */}

          <button
            className="menu-button"
            aria-expanded={
              menuSection === "about"
            }
            onClick={() =>
              toggleSection("about")
            }
          >
            <span>About E.V.E.</span>

            <span className="menu-indicator">
              {menuSection === "about"
                ? "−"
                : "+"}
            </span>
          </button>

          {menuSection === "about" && (
            <div className="menu-content">

              <p>
                A touchless browser interface designed
                to explore natural human-computer
                interaction through hand gestures.
              </p>

              <p>
                Camera frames and gesture recognition
                are processed locally on your device.
              </p>

              <p>
                No accounts, recordings, browsing
                history collection or external
                inference services are required
                for gesture navigation.
              </p>

              <p>
                Local voice interaction and intelligent
                assistance are under development.
              </p>

              <span className="version-label">
                Version {version}
              </span>

            </div>
          )}

          {/* WEBSITE PERMISSIONS */}

          <button
            className="menu-button"
            aria-expanded={
              menuSection === "permissions"
            }
            onClick={() =>
              toggleSection("permissions")
            }
          >
            <span>Website access</span>

            <span className="menu-indicator">
              {menuSection === "permissions"
                ? "−"
                : "+"}
            </span>
          </button>

          {menuSection === "permissions" && (
            <div className="menu-content">

              <p>
                {websiteAccess === true
                  ? "Cross-website access is enabled."
                  : websiteAccess === false
                    ? "Cross-website access is disabled."
                    : "Checking website permissions..."}
              </p>

              <p>
                Website access allows E.V.E. to
                move the cursor, select elements
                and scroll on authorized webpages.
              </p>

              {websiteAccess === true && (
                <button
                  onClick={revokeWebsiteAccess}
                >
                  Revoke website access
                </button>
              )}

              {websiteAccess === false && (
                <button
                  className="primary"
                  onClick={allowWebsiteAccess}
                >
                  Allow website access
                </button>
              )}

            </div>
          )}

        </section>
      )}

      {/* MASCOT */}

      <section className="eve-welcome">
        <Mascot active={gesture.active} />

        <h2>
          {gesture.active
            ? "I'm following you."
            : "Ready when you are."}
        </h2>

        <p role="status">
          {statusMessages[cameraStatus]}
        </p>
      </section>

      {/* FIRST-USE WEBSITE ACCESS */}

      {websiteAccess === false && (
        <section className="eve-card">

          <div className="permission-heading">
            <h2>Website access</h2>
            <span>Optional</span>
          </div>

          <p>
            Allow E.V.E. to navigate across websites
            without granting access to each site
            individually.
          </p>

          <button
            className="primary"
            onClick={allowWebsiteAccess}
          >
            Allow website access
          </button>

          <p>
            Alternatively, click the E.V.E. toolbar
            icon on each website you want to control.
          </p>

        </section>
      )}

      {/* GESTURE CONTROL */}

      <section className="eve-card">

        <div className="permission-heading">
          <h2>Gesture control</h2>

          <span>
            {gesture.active
              ? "Active"
              : cameraStatus === "ready"
                ? "Standby"
                : busy
                  ? "Starting"
                  : "Off"}
          </span>
        </div>

        <div
          className={
            "camera-preview " +
            (cameraEnabled ? "enabled" : "")
          }
        >
          <video
            ref={videoRef}
            muted
            playsInline
            aria-label="Local camera preview"
          />

          {!cameraEnabled && (
            <div className="camera-placeholder">

              <svg
                width="36"
                height="36"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                aria-hidden="true"
              >
                <rect
                  x="3"
                  y="5"
                  width="13"
                  height="14"
                  rx="3"
                />

                <path d="M16 10l5-3v10l-5-3" />
              </svg>

              <span>
                Your camera stays on your device.
              </span>

            </div>
          )}

          {cameraEnabled && (
            <svg
              className="hand-overlay"
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              <MotionTrace trace={gesture.trace} />

              {hands.map((hand, h) => (
                <g key={h}>

                  {HAND_CONNECTIONS.map(
                    ([a, b], i) => (
                      <line
                        key={i}
                        x1={(1 - hand[a].x) * 1000}
                        y1={hand[a].y * 1000}
                        x2={(1 - hand[b].x) * 1000}
                        y2={hand[b].y * 1000}
                        stroke="#e1ffdc"
                        strokeWidth="2"
                        vectorEffect="non-scaling-stroke"
                      />
                    )
                  )}

                  {hand.map((point, i) => (
                    <circle
                      key={i}
                      cx={(1 - point.x) * 1000}
                      cy={point.y * 1000}
                      r="6"
                      fill="#9ad6a4"
                    />
                  ))}

                </g>
              ))}

            </svg>
          )}
        </div>

        {cameraStatus === "idle" ? (
          <button
            className="primary"
            onClick={enableCamera}
          >
            Enable gestures
          </button>
        ) : (
          <button onClick={disableCamera}>
            {busy
              ? "Cancel initialization"
              : "Disable camera"}
          </button>
        )}

        {gesture.active && (
          <button
            onClick={() =>
              engineRef.current?.disengage()
            }
          >
            Disengage
          </button>
        )}

      </section>

      {/* ERRORS */}

      {error && (
        <div className="eve-error" role="alert">
          {error}
        </div>
      )}

      {/* LIVE TRACKING SUMMARY */}

      {cameraStatus === "ready" && (
        <section className="eve-card">

          <div className="permission-heading">
            <h2>Hand tracking</h2>

            <span>
              {hands.length
                ? `${hands.length} detected`
                : "No hand detected"}
            </span>
          </div>

          <div className="motion-diagnostics">

            <div className="diagnostic-row">
              <span>Hand pose</span>
              <strong>
                {gesture.pose || "None"}
              </strong>
            </div>

            <div className="diagnostic-row">
              <span>Action</span>
              <strong>
                {gesture.gesture || "Standby"}
              </strong>
            </div>

            <div className="diagnostic-row">
              <span>Page controls</span>

              <strong>
                {gesture.pageAvailable === false
                  ? "Unavailable"
                  : gesture.pageAvailable === true
                    ? "Available"
                    : "Standby"}
              </strong>
            </div>

          </div>

          {/* DETAILED DIAGNOSTICS */}

          <details className="tracking-details">
            <summary>
              Tracking diagnostics
            </summary>

            <div className="motion-diagnostics">

              <div className="diagnostic-row">
                <span>Last palm swipe</span>

                <strong>
                  {gesture.lastSwipe || "None"}
                </strong>
              </div>

              {gesture.lastTabAction && (
                <p>{gesture.lastTabAction}</p>
              )}

              <div className="diagnostic-row">
                <span>Zoom mode</span>

                <strong>
                  {gesture.zoomActive
                    ? "Active"
                    : "Inactive"}
                </strong>
              </div>

              <div className="diagnostic-row">
                <span>Hand openness</span>

                <strong>
                  {gesture.openness == null
                    ? "—"
                    : Math.round(
                        gesture.openness * 100
                      ) + "%"}
                </strong>
              </div>

              <div className="openness-track">
                <div
                  style={{
                    width:
                      (gesture.openness || 0) *
                      100 + "%"
                  }}
                />
              </div>

              {[
                ["Index", "#d9a628"],
                ["Middle", "#ef945b"],
                ["Ring", "#bd93f9"],
                ["Pinky", "#658f70"],
              ].map(([name, color], i) => {
                const value =
                  gesture.fingerOpenness?.[i];

                return (
                  <div
                    className="finger-metric"
                    key={name}
                  >
                    <div className="diagnostic-row">
                      <span>{name}</span>

                      <strong>
                        {value == null
                          ? "—"
                          : Math.round(
                              value * 100
                            ) + "%"}
                      </strong>
                    </div>

                    <div className="openness-track">
                      <div
                        style={{
                          width:
                            (value || 0) *
                            100 + "%",

                          background: color,
                        }}
                      />
                    </div>
                  </div>
                );
              })}

            </div>
          </details>

        </section>
      )}

    </main>
  );
}
