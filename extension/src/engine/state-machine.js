import {
  classifyHand,
  getPinchStrength,
  getPointer,
  smoothPointer,
  getHandsDistance,
} from "../perception/gestures.js";

import {
  MotionTracker,
} from "../perception/motion-tracker.js";

import {
  PalmSwipeTracker,
} from "../perception/palm-swipe.js";

import {
  getGrabPose,
} from "../perception/grab.js";

import { actions } from "./action-router.js";

const CONFIG = {
  palmFrames: 4,

  pointerSmoothing: 0.35,

  clickCooldown: 500,
  tabCooldown: 700,

  scrollSpeed: 360,
  gestureTolerance: 180,

  grabHold: 140,
  grabThreshold: 0.045,
  grabWindow: 2200,

  zoomCooldown: 300,

  pageRetry: 2000,
};

export class GestureEngine {
  constructor(onUpdate, onError) {
    this.onUpdate = onUpdate;
    this.onError = onError;

    this.active = false;
    this.connecting = false;

    this.pointer = { x: 0.5, y: 0.5 };

    this.palmFrames = 0;
    this.palmLatched = false;

    this.pinching = false;
    this.lastPoint = -Infinity;
    this.lastClick = -Infinity;
    this.lastTabSwitch = -Infinity;

    this.lastTwoFingerSeen = -Infinity;
    this.lastScroll = null;

    this.lastPalm = -Infinity;
    this.grabSince = null;
    this.grabBaseline = null;

    this.zoomActive = false;
    this.zoomAnchor = null;
    this.lastZoom = -Infinity;

    this.motionTracker = new MotionTracker();
    this.palmSwipe = new PalmSwipeTracker();

    this.motion = null;
    this.navigationBusy = false;

    this.generation = 0;

    this.pageAvailable = null;
    this.lastPageProbe = -Infinity;

    this.pose = "none";
    this.openness = null;
    this.fingerOpenness = null;

    this.lastTabAction = null;
    this.tabAttempt = 0;
  }

  publish(gesture, message) {
    const unavailable =
      this.active &&
      this.pageAvailable === false;

    this.onUpdate?.({
      active: this.active,

      gesture,
      pose: this.pose,

      pointer: { ...this.pointer },

      pageAvailable: this.pageAvailable,

      trace: this.motionTracker.getTrace(),

      openness: this.openness,
      fingerOpenness: this.fingerOpenness,

      zoomActive: this.zoomActive,

      lastSwipe: this.palmSwipe.lastDirection,
      lastTabAction: this.lastTabAction,

      message: unavailable
        ? "Browser navigation available. Swipe to switch tabs."
        : message,
    });
  }

  resetZoom() {
    this.zoomActive = false;
    this.zoomAnchor = null;

    this.grabSince = null;
    this.grabBaseline = null;
    this.lastPalm = -Infinity;
  }

  resetScroll() {
    this.motionTracker.resetMotion();
    this.lastScroll = null;
    this.lastTwoFingerSeen = -Infinity;
  }

  onPageChanged() {
    this.generation++;

    this.connecting = false;
    this.pinching = false;

    this.lastPoint = -Infinity;

    this.pageAvailable = null;
    this.lastPageProbe = -Infinity;

    this.pointer = { x: 0.5, y: 0.5 };

    this.resetZoom();
    this.resetScroll();

    // Preserve the swipe lock across tab changes.
    // This prevents one swipe from switching
    // multiple tabs.

    this.palmSwipe.clearSamples();

    if (this.active) {
      this.publish(
        "ready",
        "Point to interact with this page."
      );

    } else {
      this.palmLatched = false;
      this.palmFrames = 0;
    }
  }

  async activate() {
    if (this.active || this.connecting) return;

    this.connecting = true;

    const generation = this.generation;

    const result = await actions.connect();

    if (generation !== this.generation) {
      return;
    }

    this.connecting = false;

    if (!result.ok) {
      this.onError?.(
        result.error || "Could not connect."
      );

      return;
    }

    this.active = true;

    this.pageAvailable =
      result.pageAvailable !== false;

    this.lastPageProbe = performance.now();

    this.publish(
      "ready",
      "Gesture navigation active."
    );
  }

  disengage() {
    this.generation++;
    this.tabAttempt++;

    this.active = false;
    this.connecting = false;

    this.pinching = false;
    this.lastPoint = -Infinity;

    this.palmFrames = 0;
    this.palmLatched = true;

    this.pageAvailable = null;
    this.lastPageProbe = -Infinity;

    this.resetZoom();
    this.resetScroll();

    this.motionTracker.clear();
    this.palmSwipe.reset();

    this.lastTabAction = null;

    actions.cancel();

    this.publish(
      "standby",
      "Show an open palm to activate."
    );
  }

  sendMotion(action) {
    if (
      !this.active ||
      this.motion ||
      this.navigationBusy
    ) {
      return;
    }

    const now = performance.now();

    if (this.pageAvailable === false) {
      if (
        now - this.lastPageProbe <
        CONFIG.pageRetry
      ) {
        return;
      }

      this.lastPageProbe = now;
    }

    const generation = this.generation;

    const pending = Promise.resolve()
      .then(() => {
        if (
          !this.active ||
          generation !== this.generation
        ) {
          return null;
        }

        return action();
      });

    this.motion = pending;

    pending.then(result => {
      if (
        !result ||
        generation !== this.generation ||
        !this.active
      ) {
        return;
      }

      if (result.pageAvailable === false) {
        if (this.pageAvailable !== false) {
          this.lastPageProbe = performance.now();
        }

        this.pageAvailable = false;

        this.publish(
          "browser-only",
          "Page controls unavailable."
        );

        return;
      }

      if (result.pageAvailable === true) {
        this.pageAvailable = true;
      }

      if (result.ok === false) {
        this.onError?.(
          result.error || "Page action unavailable."
        );
      }

    }).catch(error => {
      if (generation === this.generation) {
        this.onError?.(error.message);
      }

    }).finally(() => {
      if (this.motion === pending) {
        this.motion = null;
      }
    });
  }

  async performNavigation(action) {
    if (this.navigationBusy || !this.active) {
      return;
    }

    this.navigationBusy = true;

    const generation = this.generation;

    try {
      if (this.motion) {
        await this.motion.catch(() => {});
      }

      if (
        !this.active ||
        generation !== this.generation
      ) {
        return;
      }

      const result = await action();

      if (generation !== this.generation) {
        return result;
      }

      if (result?.pageAvailable === false) {
        this.pageAvailable = false;
      }

      if (result?.ok === false) {
        this.onError?.(
          result.error || "Action unavailable."
        );
      }

      return result;

    } catch (error) {
      if (generation === this.generation) {
        this.onError?.(error.message);
      }

    } finally {
      this.navigationBusy = false;
    }
  }

  // CONTINUOUS TWO-FINGER SCROLLING

  handleTwoFingers(sample, now) {
    this.lastTwoFingerSeen = now;

    this.pinching = false;
    this.lastPoint = -Infinity;

    this.motionTracker.update(sample);

    const direction =
      this.motionTracker.scrollDirection;

    if (direction) {
      const elapsed =
        this.lastScroll === null
          ? 0.07
          : Math.min(
              (now - this.lastScroll) / 1000,
              0.1
            );

      this.lastScroll = now;

      const amount =
        CONFIG.scrollSpeed *
        elapsed *
        (direction === "down" ? 1 : -1);

      this.sendMotion(() =>
        actions.scroll(amount)
      );

      this.publish(
        "scroll-" + direction,
        direction === "down"
          ? "Scrolling down — relax hand to stop."
          : "Scrolling up — relax hand to stop."
      );

      return;
    }

    this.lastScroll = null;

    this.publish(
      "two-fingers",
      "Sweep up or down and hold."
    );
  }

  // OPEN-HAND TAB SWIPES

  async handlePalmSwipe(direction, now) {
    if (
      this.navigationBusy ||
      now - this.lastTabSwitch <
        CONFIG.tabCooldown
    ) {
      this.lastTabAction =
        "Swipe detected — wait briefly.";

      return;
    }

    this.lastTabSwitch = now;

    const attempt = ++this.tabAttempt;
    const left = direction === "left";

    this.lastTabAction = left
      ? "Left swipe detected."
      : "Right swipe detected.";

    this.resetZoom();

    this.publish(
      "tab-swipe",
      left ? "Previous tab" : "Next tab"
    );

    const result = await this.performNavigation(
      left
        ? actions.previousTab
        : actions.nextTab
    );

    if (
      !this.active ||
      attempt !== this.tabAttempt
    ) {
      return;
    }

    if (result?.ok && result.changed) {
      this.lastTabAction = left
        ? "Previous tab — successful"
        : "Next tab — successful";

    } else if (result?.ok) {
      this.lastTabAction = left
        ? "Already at the first tab."
        : "Already at the last tab.";

    } else {
      this.lastTabAction =
        result?.error ||
        "Swipe detected, but tab did not switch.";
    }
  }

  // ONE-HANDED ZOOM

  handleGrab(grab, pose, now) {
    const reserved =
      pose === "point" ||
      pose === "two-fingers" ||
      pose === "pinch";

    const closed =
      grab.closed ||
      (
        pose === "fist" &&
        grab.openness < 0.70
      );

    // Preserve pointing, pinching, scrolling
    // and relaxed-hand behaviour.

    if (reserved || closed) {
      this.resetZoom();
      return false;
    }

    const open =
      grab.open ||
      (
        pose === "palm" &&
        grab.openness >= 0.80
      );

    if (!this.zoomActive) {
      const baseline = this.grabBaseline;

      // Compare current finger curvature
      // against the user's own open hand.

      const bentCount = baseline
        ? grab.fingers.filter(
            (value, i) =>
              baseline.fingers[i] - value >=
              CONFIG.grabThreshold
          ).length
        : 0;

      const drop = baseline
        ? baseline.openness - grab.openness
        : 0;

      const curling =
        baseline &&
        now - this.lastPalm <
          CONFIG.grabWindow &&

        drop >= CONFIG.grabThreshold &&
        bentCount >= 3;

      if (curling) {
        this.grabSince ??= now;

        if (
          now - this.grabSince <
          CONFIG.grabHold
        ) {
          this.publish(
            "grab",
            "Grabbing motion detected."
          );

          return true;
        }

        this.zoomActive = true;

        // Start from the original open hand,
        // not the already-curled position.

        this.zoomAnchor =
          baseline.openness;

        this.lastPoint = -Infinity;
        this.pinching = false;

      } else {
        this.grabSince = null;

        if (open) {
          if (
            !baseline ||
            now - this.lastPalm >
              CONFIG.grabWindow ||

            grab.openness >
              baseline.openness
          ) {
            this.grabBaseline = {
              openness: grab.openness,
              fingers: [...grab.fingers],
            };
          }

          this.lastPalm = now;

        } else if (
          now - this.lastPalm >
          CONFIG.grabWindow
        ) {
          this.resetZoom();
        }

        return false;
      }
    }

    // Opening or curling your hand now
    // changes the browser zoom level.

    const delta =
      grab.openness - this.zoomAnchor;

    if (
      Math.abs(delta) >=
        CONFIG.grabThreshold &&

      now - this.lastZoom >=
        CONFIG.zoomCooldown &&

      !this.navigationBusy
    ) {
      this.lastZoom = now;
      this.zoomAnchor = grab.openness;

      this.performNavigation(
        delta > 0
          ? actions.zoomIn
          : actions.zoomOut
      );

      this.publish(
        delta > 0
          ? "zoom-in"
          : "zoom-out",

        delta > 0
          ? "Zooming in."
          : "Zooming out."
      );

      return true;
    }

    this.publish(
      "zoom",
      "Open fingers to zoom in. Curl to zoom out."
    );

    return true;
  }

  
  handleTwoHandZoom(hands, aspect, now) {
    this.resetScroll();
  
    this.pinching = false;
    this.lastPoint = -Infinity;
  
    this.motionTracker.clear();
  
    this.palmSwipe.update(
      null, false, false, now
    );
  
    this.openness = null;
    this.fingerOpenness = null;
  
    const bothOpen = hands.every(
      hand => classifyHand(hand, aspect) === "palm"
    );
  
    if (!bothOpen) {
      this.resetZoom();
  
      this.pose = "multiple-hands";
  
      this.publish(
        "paused",
        "Open both palms to zoom."
      );
  
      return;
    }
  
    this.pose = "two-palms";
  
    const separation = getHandsDistance(
      hands[0],
      hands[1],
      aspect
    );
  
    if (!this.zoomActive) {
      this.zoomActive = true;
      this.zoomAnchor = separation;
  
      this.publish(
        "zoom",
        "Move your hands apart or together."
      );
  
      return;
    }
  
    const delta =
      separation - this.zoomAnchor;
  
    if (
      Math.abs(delta) >= 0.065 &&
      now - this.lastZoom >= 300 &&
      !this.navigationBusy
    ) {
      this.lastZoom = now;
      this.zoomAnchor = separation;
  
      this.performNavigation(
        delta > 0
          ? actions.zoomIn
          : actions.zoomOut
      );
  
      this.publish(
        delta > 0 ? "zoom-in" : "zoom-out",
  
        delta > 0
          ? "Zooming in."
          : "Zooming out."
      );
  
      return;
    }
  
    this.publish(
      "zoom",
      "Move apart to zoom in, together to zoom out."
    );
  }
  
  // MAIN FRAME PROCESSING

  handleFrame({
    hands,
    aspect,
    timestamp: now,
  }) {
    if (this.active && hands.length === 2) {
      this.handleTwoHandZoom(
        hands, aspect, now
      );
    
      return;
    }
    
    if (this.zoomActive) {
      this.resetZoom();
    }
    if (hands.length !== 1) {
      this.pose =
        hands.length > 1
          ? "multiple-hands"
          : "none";

      this.openness = null;
      this.fingerOpenness = null;

      this.pinching = false;
      this.lastPoint = -Infinity;

      this.palmFrames = 0;
      this.palmLatched = false;

      this.resetZoom();
      this.resetScroll();

      this.motionTracker.clear();

      this.palmSwipe.update(
        null, false, false, now
      );

      this.publish(
        this.active ? "paused" : "standby",

        this.active
          ? "Show one hand to resume."
          : "Show an open palm to activate."
      );

      return;
    }

    const hand = hands[0];

    const pose =
      classifyHand(hand, aspect);

    const grab =
      getGrabPose(hand, aspect);

    const sample =
      this.motionTracker.record(hand, now);

    this.pose = pose;
    this.openness = grab.openness;
    this.fingerOpenness = grab.fingers;

    // Open palm activation.

    if (!this.active) {
      if (pose === "palm") {
        this.palmFrames++;

        if (
          this.palmFrames >= CONFIG.palmFrames &&
          !this.palmLatched
        ) {
          this.palmLatched = true;
          this.activate();
        }

      } else {
        this.palmFrames = 0;
        this.palmLatched = false;
      }

      this.publish(
        "standby",
        "Show an open palm to activate."
      );

      return;
    }

    // Evaluate whole-hand movement independently
    // of fingertip-based scrolling.

    const reserved =
      pose === "point" ||
      pose === "two-fingers" ||
      pose === "pinch" ||
      pose === "fist";

    const open =
      grab.open ||
      (
        pose === "palm" &&
        grab.openness >= 0.84
      );

    const swipeEligible =
      !reserved &&
      !this.pinching &&
      !this.zoomActive &&
      this.grabSince === null &&
      !grab.closed &&
      grab.openness >= 0.72;

    const swipe = this.palmSwipe.update(
      sample.palm,
      swipeEligible,
      open,
      now
    );

    // Preserve two-finger scrolling.

    if (pose === "two-fingers") {
      this.resetZoom();
      this.handleTwoFingers(sample, now);
      return;
    }

    // Stop scrolling on pose release.

    if (this.motionTracker.axis) {
      this.lastScroll = null;

      if (
        pose === "unknown" &&
        now - this.lastTwoFingerSeen <
          CONFIG.gestureTolerance
      ) {
        this.publish(
          "paused",
          "Movement paused."
        );

        return;
      }

      this.resetScroll();
    }

    // Preserve pinch-and-release selection.

    if (this.pinching) {
      const strength =
        getPinchStrength(hand, aspect);

      if (strength < 0.4) {
        this.pinching = false;

        if (
          pose === "point" &&
          now - this.lastClick >=
            CONFIG.clickCooldown &&

          this.pageAvailable !== false
        ) {
          this.lastClick = now;

          this.performNavigation(actions.click);
        }
      }

      this.publish(
        "pinch",
        "Release to select."
      );

      return;
    }

    if (swipe) {
      this.handlePalmSwipe(swipe, now);
      return;
    }

    // Begin a pinch from a pointing pose.

    if (
      pose === "pinch" &&
      now - this.lastPoint < 700
    ) {
      this.pinching = true;

      this.publish(
        "pinch",
        "Release to select."
      );

      return;
    }

    // Index fingertip controls the cursor.

    if (pose === "point") {
      this.lastPoint = now;

      this.pointer = smoothPointer(
        this.pointer,
        getPointer(hand),
        CONFIG.pointerSmoothing
      );

      const pointer = { ...this.pointer };

      this.sendMotion(() =>
        actions.move(pointer)
      );

      this.publish(
        "point",
        "Point to move."
      );

      return;
    }

    this.lastPoint = -Infinity;

    if (pose === "palm") {
      this.publish(
        "palm",
        "Swipe sideways for tabs, or curl fingers for zoom."
      );

      return;
    }

    // Relaxing pauses movement without
    // disengaging the entire extension.

    this.publish(
      "paused",
      "Ready. Point or raise two fingers."
    );
  }
}
