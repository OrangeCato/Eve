
export const COMMAND_WINDOW = 30000;

const FAREWELLS = new Set([
  "thanks eve",
  "thank you eve",
  "thank you very much eve",
  "thanks a lot eve",
  "eve thanks",
  "eve thank you",
  "hey eve thanks",
  "hey eve thank you",
  "goodbye eve",
  "bye eve",
  "eve go to sleep",
  "go to sleep eve",
]);

export class WakeWord {
  constructor() {
    this.reset();
  }

  reset() {
    this.awakeUntil = 0;
  }

  renew() {
    this.awakeUntil =
      Date.now() + COMMAND_WINDOW;
  }

  isAwake() {
    return Date.now() < this.awakeUntil;
  }

  consume(transcript) {
    const text = transcript
      .trim()
      .replace(/[.!?]+$/, "");

    if (!text) return null;

    const normalized = text
      .toLowerCase()
      .replace(/[,.!?;:]/g, " ")
      .replace(/\s+/g, " ")
      .trim();

    // Explicitly stop the conversation.

    if (
      FAREWELLS.has(normalized) ||
      (
        this.isAwake() &&
        ["thanks", "thank you", "go to sleep"]
          .includes(normalized)
      )
    ) {
      this.reset();

      return {
        type: "sleep",
      };
    }

    // Completely disable voice recognition,
    // even when in standby.

    if (
      normalized === "stop listening" ||
      normalized === "eve stop listening" ||
      normalized === "hey eve stop listening"
    ) {
      this.reset();

      return {
        type: "command",
        text: "stop listening",
      };
    }

    // Activate a new conversation.

    const activation = text.match(
        /^hey[\s,]+eve\b[\s,.:!-]*/i
      );

    if (activation) {
      this.renew();

      const command = text
        .slice(activation[0].length)
        .trim();

      return command
        ? {
            type: "command",
            text: command,
          }
        : {
            type: "wake",
          };
    }

    // Accept follow-up commands while awake.

    if (this.isAwake()) {
      return {
        type: "command",
        text,
      };
    }

    return null;
  }
}
