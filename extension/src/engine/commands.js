
import {
  actions,
  executeAction,
} from "./action-router.js";

const ALIASES = {
  "new tab": "new-tab",
  "open new tab": "new-tab",
  "open a new tab": "new-tab",
  "create a tab": "new-tab",

  "next tab": "next-tab",
  "switch right": "next-tab",
  "tab right": "next-tab",
  "go to the next tab": "next-tab",

  "previous tab": "previous-tab",
  "switch left": "previous-tab",
  "tab left": "previous-tab",
  "go to the previous tab": "previous-tab",

  "first tab": "first-tab",
  "last tab": "last-tab",

  "close tab": "close-tab",
  "close this tab": "close-tab",
  "close current tab": "close-tab",

  "reopen tab": "restore-tab",
  "reopen last tab": "restore-tab",
  "reopen closed tab": "restore-tab",
  "reopen the last tab": "restore-tab",
  "reopen the tab i just closed": "restore-tab",
  "undo close tab": "restore-tab",
  "restore tab": "restore-tab",

  "duplicate tab": "duplicate-tab",
  "duplicate this tab": "duplicate-tab",

  "pin tab": "pin-tab",
  "pin this tab": "pin-tab",
  "unpin tab": "unpin-tab",
  "unpin this tab": "unpin-tab",

  "go back": "back",
  "back": "back",
  "previous page": "back",

  "go forward": "forward",
  "forward": "forward",
  "next page": "forward",

  "refresh": "reload",
  "reload": "reload",
  "refresh page": "reload",
  "refresh this page": "reload",
  "reload page": "reload",

  "scroll down": "scroll-down",
  "scroll up": "scroll-up",

  "zoom in": "zoom-in",
  "zoom out": "zoom-out",
  "reset zoom": "reset-zoom",

  "mute": "mute-tab",
  "mute tab": "mute-tab",
  "mute this tab": "mute-tab",

  "unmute": "unmute-tab",
  "unmute tab": "unmute-tab",
  "unmute this tab": "unmute-tab",

  "stop listening": "stop-listening",
};

const NUMBERS = [
  "zero",
  "one",
  "two",
  "three",
  "four",
  "five",
  "six",
  "seven",
  "eight",
  "nine",
  "ten",
  "eleven",
  "twelve",
  "thirteen",
  "fourteen",
  "fifteen",
  "sixteen",
  "seventeen",
  "eighteen",
  "nineteen",
  "twenty",
];

function normalize(text) {
  return text
    .toLowerCase()
    .replace(/[,.!?;:]+$/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function parseNumber(value) {
  if (/^\d+$/.test(value)) {
    return Number(value);
  }

  return NUMBERS.indexOf(
    value.toLowerCase()
  );
}

function cleanTarget(target) {
  return target
    .replace(/^(?:my|the)\s+/i, "")
    .replace(/\s+tab$/i, "")
    .trim();
}

export function parseCommand(transcript) {
  const text = transcript
    .trim()
    .replace(/[.!?]+$/, "");

  const normalized = normalize(text);

  // Exact commands and aliases.

  if (Object.hasOwn(ALIASES, normalized)) {
    return {
      type: ALIASES[normalized],
    };
  }

  // Search inside a specific website.

  const siteSearch = text.match(
    /^search\s+(youtube|wikipedia|github|reddit)\s+for\s+(.+)$/i
  );

  if (siteSearch) {
    return {
      type: "site-search",
      site: siteSearch[1].toLowerCase(),
      query: siteSearch[2].trim(),
    };
  }

  // General web search.

  const search = text.match(
    /^(?:search(?:\s+for)?|google|look\s+up|find\s+online)\s+(.+)$/i
  );

  if (search) {
    return {
      type: "search",
      query: search[1].trim(),
    };
  }

  // Navigate directly to a numbered tab.

  const numberedTab = normalized.match(
    /^(?:(?:go to|switch to|open|select)\s+)?(?:the\s+)?tab\s+(?:number\s+)?(\d+|[a-z]+)$/
  );

  if (numberedTab) {
    const number = parseNumber(
      numberedTab[1]
    );

    if (number > 0) {
      return {
        type: "numbered-tab",
        number,
      };
    }
  }

  // Explicitly open another tab.

  const newSite =
    text.match(
      /^(?:open\s+(?:a\s+)?|create\s+(?:a\s+)?)?new\s+(.+?)\s+tab$/i
    ) ||
    text.match(
      /^open\s+(.+?)\s+in\s+(?:a\s+)?new\s+tab$/i
    );

  if (newSite) {
    return {
      type: "open-new-site",
      target: cleanTarget(newSite[1]),
    };
  }

  // Switch to an existing website or page.

  const switchSite = text.match(
    /^(?:switch to|return to|find my tab for)\s+(.+)$/i
  );

  if (switchSite) {
    return {
      type: "switch-site",
      target: cleanTarget(switchSite[1]),
    };
  }

  // Smart website navigation.

  const open = text.match(
    /^(?:open|go to|visit|take me to)\s+(.+)$/i
  );

  if (open) {
    return {
      type: /\s+tab$/i.test(open[1])
        ? "switch-site"
        : "open-site",

      target: cleanTarget(open[1]),
    };
  }

  return {
    type: "unknown",
    text,
  };
}

function checkResult(result, message) {
  if (!result?.ok) {
    throw new Error(
      result?.error ||
      "Action unavailable."
    );
  }

  if (result.pageAvailable === false) {
    throw new Error(
      "Page controls are unavailable here."
    );
  }

  return result.message || message;
}

export async function executeCommand(command) {
  switch (command.type) {

    case "search":
      return checkResult(
        await actions.search(command.query),
        "Search opened."
      );

    case "new-tab":
      return checkResult(
        await actions.newTab(),
        "New tab opened."
      );

    case "next-tab":
    case "previous-tab": {
      const result =
        command.type === "next-tab"
          ? await actions.nextTab()
          : await actions.previousTab();

      checkResult(result, "");

      return result.changed
        ? "Tab switched."
        : "End of tab list.";
    }

    case "back":
      return checkResult(
        await actions.back(),
        "Navigated back."
      );

    case "forward":
      return checkResult(
        await actions.forward(),
        "Navigated forward."
      );

    case "reload":
      return checkResult(
        await actions.reload(),
        "Page refreshed."
      );

    case "scroll-down":
      return checkResult(
        await actions.scroll(250),
        "Scrolled down."
      );

    case "scroll-up":
      return checkResult(
        await actions.scroll(-250),
        "Scrolled up."
      );

    case "zoom-in":
      return checkResult(
        await actions.zoomIn(),
        "Zoomed in."
      );

    case "zoom-out":
      return checkResult(
        await actions.zoomOut(),
        "Zoomed out."
      );

    case "reset-zoom":
      return checkResult(
        await executeAction("EVE_RESET_ZOOM"),
        "Zoom reset."
      );

    case "site-search":
    case "open-site":
    case "open-new-site":
    case "switch-site":
    case "numbered-tab":
    case "first-tab":
    case "last-tab":
    case "close-tab":
    case "restore-tab":
    case "duplicate-tab":
    case "pin-tab":
    case "unpin-tab":
    case "mute-tab":
    case "unmute-tab":
      return checkResult(
        await executeAction(
          "EVE_BROWSER_COMMAND",
          command
        ),
        "Action completed."
      );

    default:
      throw new Error(
        "Command not recognized."
      );
  }
}
