
export function formatTime(date = new Date()) {
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}


export function formatDate(date = new Date()) {
  return date.toLocaleDateString([], {
    weekday: "long",
    month: "long",
    day: "numeric",
    year: "numeric",
  });
}


export function formatNumber(value, digits = 0) {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
  ) {
    return "—";
  }

  return Number(value).toFixed(digits);
}


export function formatConfidence(value) {
  return `${Math.round(value * 100)}%`;
}


export function capitalize(value = "") {
  return value.charAt(0).toUpperCase() + value.slice(1);
}
