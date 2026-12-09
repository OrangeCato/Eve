import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";


import { generateSpeech } from "../services/tts";

export function useSpeech() {
const recognitionRef = useRef(null);
const audioRef = useRef(null);
const audioUrlRef = useRef(null);
const requestRef = useRef(null);

const [listening, setListening] = useState(false);
const [speaking, setSpeaking] = useState(false);
const [preparingVoice, setPreparingVoice] =
useState(false);

const [error, setError] = useState("");
const [voiceError, setVoiceError] = useState("");

const Recognition =
window.SpeechRecognition ||
window.webkitSpeechRecognition;

const canListen = Boolean(Recognition);

const stopSpeaking = useCallback(() => {
requestRef.current?.abort();
requestRef.current = null;

const audio = audioRef.current;

if (audio) {
audio.onended = null;
audio.onerror = null;
audio.pause();
audio.removeAttribute("src");
audioRef.current = null;
}

if (audioUrlRef.current) {
URL.revokeObjectURL(audioUrlRef.current);
audioUrlRef.current = null;
}

setSpeaking(false);
setPreparingVoice(false);
}, []);

const speak = useCallback(async (text) => {
if (!text?.trim()) return;

stopSpeaking();

setVoiceError("");
setPreparingVoice(true);

const controller = new AbortController();
requestRef.current = controller;

try {
const blob = await generateSpeech(
text,
controller.signal
);

if (
controller.signal.aborted ||
requestRef.current !== controller
) {
return;
}

const url = URL.createObjectURL(blob);
audioUrlRef.current = url;

const audio = new Audio(url);
audioRef.current = audio;

const finish = () => {
if (audioRef.current !== audio) return;

audioRef.current = null;
requestRef.current = null;

URL.revokeObjectURL(url);
audioUrlRef.current = null;

setSpeaking(false);
setPreparingVoice(false);
};

audio.onended = finish;

audio.onerror = () => {
setVoiceError(
"E.V.E.'s audio could not be played."
);

finish();
};

await audio.play();

if (
requestRef.current === controller &&
!controller.signal.aborted
) {
setPreparingVoice(false);
setSpeaking(true);
}

} catch (error) {
if (
controller.signal.aborted ||
requestRef.current !== controller
) {
return;
}

stopSpeaking();

if (error.name === "NotAllowedError") {
setVoiceError(
  "Your browser blocked audio playback. " +
  "Interact with E.V.E. and try again."
);
} else {
setVoiceError(
"E.V.E.'s voice could not be generated. " +
"Please try again."
);

console.warn("Kokoro speech error:", error);
}
}
}, [stopSpeaking]);

const stopListening = useCallback(() => {
recognitionRef.current?.abort();
}, []);

const listen = useCallback((onResult) => {
if (!Recognition) {
setError(
"Voice input is not supported by this browser."
);

return;
}

if (recognitionRef.current) return;

stopSpeaking();
setError("");

const recognition = new Recognition();

recognition.lang = "en-US";
recognition.continuous = false;
recognition.interimResults = false;
recognition.maxAlternatives = 1;

recognitionRef.current = recognition;

recognition.onstart = () => {
setListening(true);
};

recognition.onresult = (event) => {
const text =
event.results?.[0]?.[0]?.transcript || "";

if (text.trim()) {
onResult?.(text.trim());
}
};

recognition.onerror = (event) => {
if (event.error === "aborted") return;

if (event.error === "not-allowed") {
setError("Microphone permission was denied.");
} else if (event.error === "no-speech") {
setError("No speech detected. Please try again.");
} else {
setError(
"Voice recognition is temporarily unavailable."
);
}
};

recognition.onend = () => {
if (recognitionRef.current === recognition) {
recognitionRef.current = null;
setListening(false);
}
};

try {
recognition.start();
} catch {
recognitionRef.current = null;
setListening(false);
setError("Voice recognition could not start.");
}
}, [Recognition, stopSpeaking]);

useEffect(() => {
return () => {
const recognition = recognitionRef.current;

recognitionRef.current = null;

if (recognition) {
recognition.onstart = null;
recognition.onend = null;
recognition.onerror = null;
recognition.onresult = null;

recognition.abort();
}

stopSpeaking();
};
}, [stopSpeaking]);

return {
canListen,

// Compatibility with existing panels.
canSpeak: true,
voiceEnabled: true,

listening,
speaking,
preparingVoice,

listen,
speak,
stopListening,
stopSpeaking,

error,
voiceError,

clearError: () => {
setError("");
setVoiceError("");
},
};
}