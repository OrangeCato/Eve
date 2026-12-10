
const CONFIG = {
  windowMs: 480,
  trackingGap: 230,

  minDistance: 0.075,
  minDuration: 100,

  directionRatio: 0.90,
  releaseMs: 150,
};

export class PalmSwipeTracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.samples = [];
    this.locked = false;
    this.releasedAt = null;
    this.lastDirection = null;
  }

  clearSamples() {
    this.samples = [];
  }

  update(palm, eligible, open, now) {
    // Relaxing the hand rearms the swipe detector.
    // Brief tracking errors do not rearm it.

    if (!eligible || !palm) {
      this.samples = [];

      this.releasedAt ??= now;

      if (
        now - this.releasedAt >=
        CONFIG.releaseMs
      ) {
        this.locked = false;
      }

      return null;
    }

    if (this.releasedAt !== null) {
      if (
        now - this.releasedAt >=
        CONFIG.releaseMs
      ) {
        this.locked = false;
      }

      this.releasedAt = null;
    }

    // Only one browser tab per hand sweep.

    if (this.locked) {
      return null;
    }

    const previous = this.samples.at(-1);

    if (
      previous &&
      now - previous.timestamp >
        CONFIG.trackingGap
    ) {
      this.samples = [];
    }

    this.samples.push({
      x: palm.x,
      y: palm.y,
      timestamp: now,
    });

    this.samples = this.samples.filter(
      p => now - p.timestamp <= CONFIG.windowMs
    );

    if (
      !open ||
      this.samples.length < 3
    ) {
      return null;
    }

    const first = this.samples[0];
    const last = this.samples.at(-1);

    const duration =
      last.timestamp - first.timestamp;

    if (duration < CONFIG.minDuration) {
      return null;
    }

    const dx = last.x - first.x;
    const dy = last.y - first.y;

    const horizontal =
      Math.abs(dx) >= CONFIG.minDistance &&

      Math.abs(dx) >
        Math.abs(dy) * CONFIG.directionRatio;

    if (!horizontal) {
      return null;
    }

    const direction =
      dx > 0 ? "right" : "left";

    this.locked = true;
    this.lastDirection = direction;
    this.samples = [];

    return direction;
  }
}
