
const FINGERS = [
  [5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [17, 18, 19, 20],
];

function distance(a, b, aspect = 1) {
  return Math.hypot(
    (a.x - b.x) * aspect,
    a.y - b.y,
    ((a.z || 0) - (b.z || 0)) * aspect
  );
}

function fingerOpenness(hand, joints, aspect) {
  const [a, b, c, d] = joints.map(i => hand[i]);

  const direct = distance(a, d, aspect);

  const total =
    distance(a, b, aspect) +
    distance(b, c, aspect) +
    distance(c, d, aspect);

  return Math.max(
    0,
    Math.min(
      1,
      direct / Math.max(total, 0.001)
    )
  );
}

export function getGrabPose(hand, aspect = 1) {
  const fingers = FINGERS.map(
    joints =>
      fingerOpenness(hand, joints, aspect)
  );

  const openness =
    fingers.reduce((a, b) => a + b, 0) /
    fingers.length;

  const straight = fingers.filter(
    value => value >= 0.87
  ).length;

  const tightlyCurled = fingers.filter(
    value => value < 0.58
  ).length;

  return {
    fingers,
    openness,

    open:
      straight >= 3 &&
      openness >= 0.87,

    closed:
      openness < 0.56 ||
      tightlyCurled >= 3,
  };
}
