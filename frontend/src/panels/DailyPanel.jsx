
import {
  useEffect,
  useState,
} from "react";

import { useWeather } from "../hooks/useWeather";
import { describeWeather } from "../utils/weather";

import {
  formatTime,
  formatDate,
  formatNumber,
} from "../utils/format";


export default function DailyPanel({
  speech,
  active,
}) {
  const [now, setNow] = useState(new Date());

  const weather = useWeather();
  const { refresh, status } = weather;

useEffect(() => {
  if (active && status === "idle") {
    refresh();
  }
}, [active, status, refresh]);

  useEffect(() => {
    const interval = setInterval(
      () => setNow(new Date()),
      1000
    );

    return () => clearInterval(interval);
  }, []);

  const current = weather.data?.current;
  const daily = weather.data?.daily;

  const hasWeather = weather.status === "ready";

  const condition = describeWeather(
    current?.weather_code
  );


  function readBriefing() {
    let briefing =
      `Today is ${formatDate(now)}. ` +
      `The time is ${formatTime(now)}.`;

    if (hasWeather) {
      briefing +=
        ` The weather is ${condition.toLowerCase()}.` +
        ` The temperature is ${formatNumber(
          current.temperature_2m
        )} degrees Celsius.` +
        ` The expected high is ${formatNumber(
          daily?.temperature_2m_max?.[0]
        )} degrees, and the low is ${formatNumber(
          daily?.temperature_2m_min?.[0]
        )} degrees.`;
    }

    speech.speak(briefing);
  }


  return (
    <div className="feature-panel">
      <div className="feature-heading">
        <span className="eyebrow">
          Daily information
        </span>

        <h2>Daily briefing</h2>

        <p>
          Your local time, date and current weather.
        </p>
      </div>

      <div className="clock-card">
        <span className="clock-time">
          {formatTime(now)}
        </span>

        <span>{formatDate(now)}</span>

        <span className="muted small">
          {Intl.DateTimeFormat().resolvedOptions().timeZone}
        </span>
      </div>

      <div className="eve-inner-card">
      <div className="metric-row">
        <strong>Local weather</strong>

        {(weather.status === "ready" ||
          weather.status === "error") && (
          <button
            type="button"
            className="eve-text-button"
            data-eve-action="refresh-weather"
            onClick={weather.refresh}
          >
            {weather.status === "error"
              ? "Retry"
              : "Refresh"}
          </button>
        )}
      </div>

        {weather.status === "idle" && (
          <p className="muted small">
            Allow location access to retrieve weather
            for your area.
          </p>
        )}

        {weather.loading && (
          <div className="eve-loading">
            <span className="eve-spinner" />
            Retrieving local conditions...
          </div>
        )}

        {weather.error && (
          <div className="eve-notice">
            {weather.error}
          </div>
        )}

        {hasWeather && (
          <>
            <div className="weather-main">
              <strong>
                {formatNumber(current?.temperature_2m)}°C
              </strong>

              <span>{condition}</span>
            </div>

            <div className="weather-grid">
              {[
                [
                  "Feels like",
                  `${formatNumber(
                    current?.apparent_temperature
                  )}°C`,
                ],
                [
                  "Wind",
                  `${formatNumber(
                    current?.wind_speed_10m
                  )} km/h`,
                ],
                [
                  "Humidity",
                  `${formatNumber(
                    current?.relative_humidity_2m
                  )}%`,
                ],
                [
                  "Chance of rain or snow",
                  `${formatNumber(
                    daily?.precipitation_probability_max?.[0]
                  )}%`,
                ],
                [
                  "Today's high",
                  `${formatNumber(
                    daily?.temperature_2m_max?.[0]
                  )}°C`,
                ],
                [
                  "Today's low",
                  `${formatNumber(
                    daily?.temperature_2m_min?.[0]
                  )}°C`,
                ],
              ].map(([label, value]) => (
                <div
                  className="weather-metric"
                  key={label}
                >
                  <span>{label}</span>
                  <strong>{value}</strong>
                </div>
              ))}
            </div>

            <p className="muted small">
              Source:{" "}
              <a
                href="https://open-meteo.com/"
                target="_blank"
                rel="noreferrer"
              >
                Open-Meteo
              </a>
              {" · "}
              Updated{" "}
              {formatTime(
                new Date(weather.updatedAt)
              )}
            </p>
          </>
        )}
      </div>

      <button
        type="button"
        className="eve-button primary"
        data-eve-action="read-briefing"
        disabled={
          !speech.voiceEnabled || !speech.canSpeak
        }
        onClick={readBriefing}
      >
        Read daily briefing
      </button>

      <p className="muted small">
        Location is requested only when you load
        weather and is shared with the weather provider.
      </p>
    </div>
  );
}
