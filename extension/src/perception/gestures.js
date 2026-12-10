export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export function clamp(value, min = 0, max = 1) {
  return Math.max(min, Math.min(max, value));
}

export function distance(a, b, aspect = 1) {
  return Math.hypot(
    (a.x - b.x) * aspect,
    a.y - b.y
  );
}

export function handScale(hand, aspect = 1) {
  return Math.max(
    distance(hand[0], hand[9], aspect),
    0.001
  );
}

function fingerExtended(hand, tip, pip, aspect) {
  const wrist = hand[0];

  return (
    distance(wrist, hand[tip], aspect) >
    distance(wrist, hand[pip], aspect) * 1.15
  );
}

export function getFingers(hand, aspect = 1) {
  return {
    index: fingerExtended(hand, 8, 6, aspect),
    middle: fingerExtended(hand, 12, 10, aspect),
    ring: fingerExtended(hand, 16, 14, aspect),
    pinky: fingerExtended(hand, 20, 18, aspect),
  };
}

export function getPinchStrength(
  hand,
  aspect = 1
) {
  const gap = distance(
    hand[4],
    hand[8],
    aspect
  );

  const normalized =
    gap / handScale(hand, aspect);

  return clamp(
    1 - (normalized - 0.12) / 0.58
  );
}

export function classifyHand(hand, aspect = 1) {
  const fingers = getFingers(hand, aspect);

  const pinch = getPinchStrength(
    hand,
    aspect
  );

  if (pinch >= 0.75) {
    return "pinch";
  }

  if (
    fingers.index &&
    fingers.middle &&
    fingers.ring &&
    fingers.pinky
  ) {
    return "palm";
  }

  if (
    !fingers.index &&
    !fingers.middle &&
    !fingers.ring &&
    !fingers.pinky
  ) {
    return "fist";
  }

  if (
    fingers.index &&
    fingers.middle &&
    !fingers.ring &&
    !fingers.pinky
  ) {
    return "two-fingers";
  }

  if (
    fingers.index &&
    !fingers.middle &&
    !fingers.ring &&
    !fingers.pinky
  ) {
    return "point";
  }

  return "unknown";
}

export function getPointer(hand) {
  const tip = hand[8];

  const margin = 0.12;

  return {
    x: clamp(
      (1 - tip.x - margin) /
      (1 - margin * 2)
    ),

    y: clamp(
      (tip.y - margin) /
      (1 - margin * 2)
    ),
  };
}

export function getTwoFingerPosition(hand) {
  return {
    x: 1 - (
      hand[8].x + hand[12].x
    ) / 2,

    y: (
      hand[8].y + hand[12].y
    ) / 2,
  };
}

export function getHandsDistance(
  first,
  second,
  aspect = 1
) {
  return distance(
    first[9],
    second[9],
    aspect
  );
}

export function smoothPointer(
  current,
  target,
  factor = 0.35
) {
  return {
    x: current.x +
      (target.x - current.x) * factor,

    y: current.y +
      (target.y - current.y) * factor,
  };
}
