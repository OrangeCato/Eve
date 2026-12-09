
const ITEMS = [
  {
    id: "gestures",
    title: "Gestures",
    symbol: "⌖",
  },
  {
    id: "scan",
    title: "Scan",
    symbol: "◎",
  },
  {
    id: "chat",
    title: "Ask E.V.E.",
    symbol: "✦",
  },
  {
    id: "daily",
    title: "Today",
    symbol: "◷",
  },
];

export default function SystemMenu({
  activePanel,
  onSelect,
  hoveredAction,
}) {
  return (
    <nav
      className="system-menu"
      aria-label="E.V.E. navigation"
    >
      {ITEMS.map((item) => (
        <button
          key={item.id}
          type="button"
          data-eve-action={"open-" + item.id}
          aria-pressed={activePanel === item.id}
          className={[
            "system-menu-item",
            activePanel === item.id
              ? "is-selected"
              : "",
            hoveredAction === "open-" + item.id
              ? "gesture-hover"
              : "",
          ].join(" ")}
          onClick={() => onSelect(item.id)}
        >
          <span className="menu-symbol">
            {item.symbol}
          </span>

          <span className="menu-title">
            {item.title}
          </span>
        </button>
      ))}
    </nav>
  );
}
