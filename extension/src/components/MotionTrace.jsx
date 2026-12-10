
function toPoints(points = []) {
  return points.map(
    point =>
      `${point.x * 1000},${point.y * 1000}`
  ).join(" ");
}

function Trail({ points, color }) {
  if (!points?.length) {
    return null;
  }

  const last = points.at(-1);

  return (
    <g>
      <polyline
        points={toPoints(points)}
        fill="none"
        stroke={color}
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
        opacity=".9"
      />

      {points.map((point, index) => (
        <circle
          key={index}
          cx={point.x * 1000}
          cy={point.y * 1000}
          r="5"
          fill={color}
          opacity={
            0.15 + 0.85 *
            (index + 1) / points.length
          }
        />
      ))}

      <circle
        cx={last.x * 1000}
        cy={last.y * 1000}
        r="11"
        fill={color}
        stroke="#ffffff"
        strokeWidth="1.5"
        vectorEffect="non-scaling-stroke"
      />
    </g>
  );
}

export default function MotionTrace({ trace }) {
  if (!trace) return null;

  return (
    <g>
      <Trail
        points={trace.thumb}
        color="#ff6b81"
      />

      <Trail
        points={trace.index}
        color="#ffd36a"
      />

      <Trail
        points={trace.middle}
        color="#ff9d67"
      />

      <Trail
        points={trace.ring}
        color="#bd93f9"
      />

      <Trail
        points={trace.pinky}
        color="#80ed99"
      />

      <Trail
        points={trace.palm}
        color="#76d5ff"
      />
    </g>
  );
}
