
import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import {
  getPosition,
  fetchWeather,
} from "../utils/weather";

export function useWeather() {
  const [status, setStatus] = useState("idle");
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [updatedAt, setUpdatedAt] = useState(null);

  const controllerRef = useRef(null);

  const refresh = useCallback(async () => {
    controllerRef.current?.abort();

    const controller = new AbortController();
    controllerRef.current = controller;

    setStatus("loading");
    setError("");

    try {
      const position = await getPosition();

      if (controller.signal.aborted) {
        return;
      }

      const result = await fetchWeather({
        ...position,
        signal: controller.signal,
      });

      if (controller.signal.aborted) {
        return;
      }

      setData(result);
      setUpdatedAt(Date.now());
      setStatus("ready");
    } catch (error) {
      if (controller.signal.aborted) {
        return;
      }

      setStatus("error");
      setError(
        error.message || "Weather could not be loaded."
      );
    }
  }, []);

  useEffect(() => {
    return () => controllerRef.current?.abort();
  }, []);

  return {
    status,
    data,
    error,
    updatedAt,
    refresh,
    loading: status === "loading",
  };
}

