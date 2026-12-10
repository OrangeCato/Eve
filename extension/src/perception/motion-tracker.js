
const CONFIG = {
  historyMs: 1000,
  motionWindow: 420,
  trackingGap: 230,
  verticalThreshold: 0.065,
};

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function average(points) {
  return {
    x: points.reduce((s, p) => s + p.x, 0)
      / points.length,

    y: points.reduce((s, p) => s + p.y, 0)
      / points.length,
  };
}

function mirror(point) {
  return {
    x: 1 - point.x,
    y: point.y,
  };
}

export class MotionTracker {
  constructor() {
    this.trail = [];
    this.resetMotion();
  }

  resetMotion() {
    this.samples = [];
    this.axis = null;
    this.scrollDirection = null;
    this.lastSampleTime = null;
  }

  clear() {
    this.trail = [];
    this.resetMotion();
  }

  record(hand, now) {
    const thumb = mirror(hand[4]);
    const index = mirror(hand[8]);
    const middle = mirror(hand[12]);
    const ring = mirror(hand[16]);
    const pinky = mirror(hand[20]);

    const palm = average(
      [0, 5, 9, 13, 17].map(
        i => mirror(hand[i])
      )
    );

    const sample = {
      thumb,
      index,
      middle,
      ring,
      pinky,
      palm,

      tip: average([index, middle]),
      timestamp: now,
    };

    const previous = this.trail.at(-1);

    if (
      previous &&
      (
        now - previous.timestamp >
          CONFIG.trackingGap ||

        distance(previous.palm, palm) > 0.30
      )
    ) {
      this.clear();
    }

    this.trail.push(sample);

    this.trail = this.trail.filter(
      p => now - p.timestamp <= CONFIG.historyMs
    );

    return sample;
  }

  getTrace() {
    return {
      thumb: this.trail.map(p => p.thumb),
      index: this.trail.map(p => p.index),
      middle: this.trail.map(p => p.middle),
      ring: this.trail.map(p => p.ring),
      pinky: this.trail.map(p => p.pinky),
      palm: this.trail.map(p => p.palm),
    };
  }

  update(sample) {
    const now = sample.timestamp;

    if (
      this.lastSampleTime !== null &&
      now - this.lastSampleTime >
        CONFIG.trackingGap
    ) {
      this.resetMotion();
    }

    this.lastSampleTime = now;

    this.samples.push(sample);

    this.samples = this.samples.filter(
      p => now - p.timestamp <= CONFIG.motionWindow
    );

    if (this.samples.length < 3) {
      return null;
    }

    const first = this.samples[0];

    const tipDX =
      sample.tip.x - first.tip.x;

    const tipDY =
      sample.tip.y - first.tip.y;

    // Preserve the existing vertical sweep
    // recognition that already works.

    const vertical =
      Math.abs(tipDY) >=
        CONFIG.verticalThreshold &&

      Math.abs(tipDY) >=
        Math.abs(tipDX) * 0.75;

    if (vertical) {
      const direction =
        tipDY > 0 ? "down" : "up";

      if (direction !== this.scrollDirection) {
        this.axis = "vertical";
        this.scrollDirection = direction;
        this.samples = [sample];

        return {
          type: "scroll",
          direction,
        };
      }
    }

    return null;
  }
}
