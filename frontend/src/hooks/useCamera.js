
import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";


function cameraErrorMessage(error) {
  switch (error?.name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return (
        "Camera permission was denied. " +
        "You can enable it in your browser settings."
      );

    case "NotFoundError":
      return "No camera was found on this device.";

    case "NotReadableError":
      return (
        "The camera may be in use by another application."
      );

    default:
      return "E.V.E. could not access your camera.";
  }
}


export function useCamera() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const generationRef = useRef(0);

  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");

  const releaseStream = useCallback(() => {
    const stream = streamRef.current;

    if (stream) {
      stream.getTracks().forEach((track) => {
        track.onended = null;
        track.stop();
      });
    }

    streamRef.current = null;

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const stop = useCallback(() => {
    generationRef.current += 1;

    releaseStream();

    setStatus("idle");
    setError("");
  }, [releaseStream]);

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatus("error");
      setError(
        "Camera access requires HTTPS or localhost " +
        "and a supported browser."
      );
      return false;
    }

    const generation = ++generationRef.current;

    releaseStream();

    setStatus("requesting");
    setError("");

    let stream = null;

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 960 },
          height: { ideal: 540 },
        },
        audio: false,
      });

      if (generation !== generationRef.current) {
        stream.getTracks().forEach(
          (track) => track.stop()
        );

        return false;
      }

      const video = videoRef.current;

      if (!video) {
        throw new Error("Camera preview not mounted");
      }

      streamRef.current = stream;

      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;

      await video.play();

      if (generation !== generationRef.current) {
        stream.getTracks().forEach(
          (track) => track.stop()
        );

        return false;
      }

      stream.getVideoTracks().forEach((track) => {
        track.onended = () => {
          if (
            generation === generationRef.current
          ) {
            stop();
            setStatus("error");
            setError(
              "The camera connection was interrupted."
            );
          }
        };
      });

      setStatus("ready");

      return true;

    } catch (error) {
      if (generation !== generationRef.current) {
        stream?.getTracks().forEach(
          (track) => track.stop()
        );

        return false;
      }

      stream?.getTracks().forEach(
        (track) => track.stop()
      );

      releaseStream();

      setStatus("error");
      setError(cameraErrorMessage(error));

      return false;
    }
  }, [releaseStream, stop]);

  useEffect(() => {
    return () => {
      generationRef.current += 1;
      releaseStream();
    };
  }, [releaseStream]);

  return {
    videoRef,
    status,
    error,
    start,
    stop,

    ready: status === "ready",
    requesting: status === "requesting",
    supported: Boolean(
      navigator.mediaDevices?.getUserMedia
    ),
  };
}
