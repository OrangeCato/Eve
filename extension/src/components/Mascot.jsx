
export default function Mascot({ active = false }) {
  return (
    <svg
      className="eve-mascot"
      viewBox="0 0 120 100"
      role="img"
      aria-label="E.V.E."
    >
      <ellipse
        cx="60"
        cy="93"
        rx="26"
        ry="3"
        fill="#000000"
        opacity=".07"
      />

      <g className="mascot-body">
        <rect
          x="14"
          y="12"
          width="92"
          height="70"
          rx="30"
          fill="#4874f5"
        />

        <g className="mascot-eyes">
          <rect
            x="37"
            y="35"
            width="9"
            height="22"
            rx="4.5"
            fill="white"
          />

          <rect
            x="74"
            y="35"
            width="9"
            height="22"
            rx="4.5"
            fill="white"
          />
        </g>

        <path
          d={
            active
              ? "M53 62 Q60 68 67 62"
              : "M55 63 H65"
          }
          fill="none"
          stroke="white"
          strokeWidth="2.7"
          strokeLinecap="round"
        />
      </g>
    </svg>
  );
}

