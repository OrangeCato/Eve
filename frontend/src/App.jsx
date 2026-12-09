
import {
  useCallback,
  useEffect,
  useState,
} from "react";

import { useCamera } from "./hooks/useCamera";
import { useHandTracking } from "./hooks/useHandTracking";
import { useObjectDetection } from "./hooks/useObjectDetection";
import { useSpeech } from "./hooks/useSpeech";

import TopNotice from "./components/TopNotice";
import StatusBar from "./components/StatusBar";
import VisionPanel from "./components/VisionPanel";
import GestureCursor from "./components/GestureCursor";
import SystemMenu from "./components/SystemMenu";
import ModelInitializer from "./components/ModelInitializer";

import GesturePanel from "./panels/GesturePanel";
import ScanPanel from "./panels/ScanPanel";
import ChatPanel from "./panels/ChatPanel";
import DailyPanel from "./panels/DailyPanel";

import "./App.css";

export default function App() {
  const [activePanel, setActivePanel] =
    useState("gestures");

  const [gesturesEnabled, setGesturesEnabled] =
    useState(true);

  const [includeVisualContext, setIncludeVisualContext] =
    useState(false);

  const [suggestedQuestion, setSuggestedQuestion] =
    useState("");

  const [chatBusy, setChatBusy] = useState(false);

  const camera = useCamera();
  const speech = useSpeech();

  const gesture = useHandTracking({
    videoRef: camera.videoRef,
    enabled: camera.ready && gesturesEnabled,
  });

  const vision = useObjectDetection({
    videoRef: camera.videoRef,
    enabled: camera.ready,
  });

  useEffect(() => {
    if (!camera.ready || !vision.labels.length) {
      setIncludeVisualContext(false);
    }
  }, [camera.ready, vision.labels.length]);

  const clearSuggestion = useCallback(() => {
    setSuggestedQuestion("");
  }, []);

  function selectPanel(panel) {
    if (panel === activePanel) return;

    speech.stopListening();
    speech.stopSpeaking();
    speech.clearError();

    setActivePanel(panel);
  }

  function askAboutScan() {
    if (!vision.labels.length) return;

    setIncludeVisualContext(true);

    setSuggestedQuestion(
      "What can you tell me about the objects detected in my scan?"
    );

    selectPanel("chat");
  }

  const assistantState = speech.listening
    ? "listening"
    : chatBusy
      ? "thinking"
      : speech.preparingVoice
        ? "preparingVoice"
        : speech.speaking
          ? "speaking"
          : gesture.active
            ? "active"
            : "idle";

  return (
    <div className="eve-app">
      <div className="eve-background" />

      <div className="eve-shell">
        <TopNotice />

        <StatusBar speech={speech} />

        <ModelInitializer />

        {speech.voiceError && (
          <div className="eve-notice" role="status">
            {speech.voiceError}
          </div>
        )}

        <main className="eve-workspace">
          <div className="eve-vision-column">
            <VisionPanel
              camera={camera}
              gesture={gesture}
              gesturesEnabled={gesturesEnabled}
              setGesturesEnabled={setGesturesEnabled}
              assistantState={assistantState}
            />
          </div>

          <div className="eve-interaction-column">
            <SystemMenu
              activePanel={activePanel}
              onSelect={selectPanel}
              hoveredAction={gesture.hoveredAction}
            />

            <section className="eve-card interaction-card">
              <div hidden={activePanel !== "gestures"}>
                <GesturePanel
                  gesture={gesture}
                  cameraReady={camera.ready}
                />
              </div>

              <div hidden={activePanel !== "scan"}>
                <ScanPanel
                  vision={vision}
                  cameraReady={camera.ready}
                  speech={speech}
                  onAsk={askAboutScan}
                />
              </div>

              <div hidden={activePanel !== "chat"}>
                <ChatPanel
                  speech={speech}
                  vision={vision}
                  includeVisualContext={includeVisualContext}
                  setIncludeVisualContext={setIncludeVisualContext}
                  suggestedQuestion={suggestedQuestion}
                  onSuggestionConsumed={clearSuggestion}
                  onBusyChange={setChatBusy}
                  active={activePanel === "chat"}
                />
              </div>

              <div hidden={activePanel !== "daily"}>
              <DailyPanel
              speech={speech}
              active={activePanel === "daily"}
            />
              </div>
            </section>
          </div>
        </main>
      </div>

      <GestureCursor gesture={gesture} />
    </div>
  );
}
