
export const HAND = {
  WRIST: 0,
  THUMB_TIP: 4,
  INDEX_MCP: 5,
  INDEX_PIP: 6,
  INDEX_TIP: 8,
  MIDDLE_MCP: 9,
  MIDDLE_PIP: 10,
  MIDDLE_TIP: 12,
  RING_MCP: 13,
  RING_PIP: 14,
  RING_TIP: 16,
  PINKY_MCP: 17,
  PINKY_PIP: 18,
  PINKY_TIP: 20,
};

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

export function handScale(landmarks, aspect = 1) {
  return Math.max(
    distance(
      landmarks[HAND.WRIST],
      landmarks[HAND.MIDDLE_MCP],
      aspect
    ),
    0.001
  );
}

export function isOpenPalm(landmarks, aspect = 1) {
  if (!landmarks || landmarks.length < 21) {
    return false;
  }

  const wrist = landmarks[HAND.WRIST];

  const fingers = [
    [HAND.INDEX_TIP, HAND.INDEX_PIP],
    [HAND.MIDDLE_TIP, HAND.MIDDLE_PIP],
    [HAND.RING_TIP, HAND.RING_PIP],
    [HAND.PINKY_TIP, HAND.PINKY_PIP],
  ];

  const extended = fingers.filter(([tip, pip]) => {
    return (
      distance(wrist, landmarks[tip], aspect) >
      distance(wrist, landmarks[pip], aspect) * 1.15
    );
  });

  return extended.length === 4;
}

export function getPinchStrength(
  landmarks,
  aspect = 1
) {
  if (!landmarks || landmarks.length < 21) {
    return 0;
  }

  const gap = distance(
    landmarks[HAND.THUMB_TIP],
    landmarks[HAND.INDEX_TIP],
    aspect
  );

  const normalizedGap =
    gap / handScale(landmarks, aspect);

  return clamp(
    1 - (normalizedGap - 0.12) / 0.58
  );
}

export function getPointer(landmarks) {
  const index = landmarks[HAND.INDEX_TIP];
  const thumb = landmarks[HAND.THUMB_TIP];

  const x = (index.x + thumb.x) / 2;
  const y = (index.y + thumb.y) / 2;

  const margin = 0.12;

  return {
    x: clamp(
      (1 - x - margin) / (1 - margin * 2)
    ),
    y: clamp(
      (y - margin) / (1 - margin * 2)
    ),
  };
}

export function smoothPointer(
  current,
  target,
  factor = 0.28
) {
  return {
    x: current.x + (target.x - current.x) * factor,
    y: current.y + (target.y - current.y) * factor,
  };
}
