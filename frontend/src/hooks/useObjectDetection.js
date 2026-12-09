
import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import { detectObjects } from "../services/vision";

const EMPTY_SCAN = {
  status: "idle",
  items: [],
  error: "",
  scannedAt: null,
  snapshot: null,
};

export function useObjectDetection({
  videoRef,
  enabled,
}) {
  const [result, setResult] = useState(EMPTY_SCAN);

  const requestRef = useRef(null);

  const clear = useCallback(() => {
    requestRef.current?.abort();
    requestRef.current = null;

    setResult(EMPTY_SCAN);
  }, []);

  useEffect(() => {
    if (!enabled) {
      clear();
    }

    return () => {
      requestRef.current?.abort();
      requestRef.current = null;
    };
  }, [enabled, clear]);

  const scan = useCallback(async () => {
    if (requestRef.current) return null;

    const video = videoRef.current;

    if (
      !enabled ||
      !video ||
      video.readyState < 2 ||
      !video.videoWidth ||
      !video.videoHeight
    ) {
      setResult({
        ...EMPTY_SCAN,
        status: "error",
        error: "Enable your camera to scan objects.",
      });

      return null;
    }

    const controller = new AbortController();
    requestRef.current = controller;

    try {
      const frame = document.createElement("canvas");

      frame.width = video.videoWidth;
      frame.height = video.videoHeight;

      const context = frame.getContext("2d", {
        willReadFrequently: true,
      });

      if (!context) {
        throw new Error("Camera frame unavailable");
      }

      context.drawImage(
        video,
        0,
        0,
        frame.width,
        frame.height
      );

      const scannedAt = Date.now();

      const snapshot = frame.toDataURL(
        "image/jpeg",
        0.85
      );

      const imageData = context.getImageData(
        0,
        0,
        frame.width,
        frame.height
      );

      setResult({
        ...EMPTY_SCAN,
        status: "loading",
        snapshot,
        scannedAt,
      });

      const predictions = await detectObjects(
        imageData,
        controller.signal
      );

      if (
        controller.signal.aborted ||
        requestRef.current !== controller
      ) {
        return null;
      }

      const items = predictions
        .filter((item) => item.score >= 0.45)
        .sort((a, b) => b.score - a.score)
        .slice(0, 12)
        .map((item, index) => {
          const [x, y, w, h] = item.bbox;

          return {
            id: index,
            label: item.class,
            confidence: item.score,

            box: {
              x: x / frame.width,
              y: y / frame.height,
              width: w / frame.width,
              height: h / frame.height,
            },
          };
        });

      setResult({
        status: "ready",
        items,
        error: "",
        scannedAt,
        snapshot,
      });

      return items;
    } catch (error) {
      if (
        !controller.signal.aborted &&
        requestRef.current === controller
      ) {
        setResult((previous) => ({
          ...previous,
          status: "error",
          error:
            "Object recognition could not complete. " +
            "Please try again.",
        }));

        console.warn("Object scan failed:", error);
      }

      return null;
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
      }
    }
  }, [enabled, videoRef]);

  const labels = [
    ...new Set(
      result.items.map((item) => item.label)
    ),
  ];

  return {
    ...result,
    labels,
    scan,
    clear,
    busy: result.status === "loading",
  };
}
