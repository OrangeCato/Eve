
const SITES = {
  google: "https://www.google.com/",
  youtube: "https://www.youtube.com/",
  wikipedia: "https://en.wikipedia.org/",
  github: "https://github.com/",
  reddit: "https://www.reddit.com/",
  gmail: "https://mail.google.com/",
  linkedin: "https://www.linkedin.com/",
  spotify: "https://open.spotify.com/",
  chatgpt: "https://chatgpt.com/",
  claude: "https://claude.ai/",
  gemini: "https://gemini.google.com/",
  netflix: "https://www.netflix.com/",
  amazon: "https://www.amazon.com/",
  maps: "https://maps.google.com/",
  googlemaps: "https://maps.google.com/",
  googledrive: "https://drive.google.com/",
  googledocs: "https://docs.google.com/",
  instagram: "https://www.instagram.com/",
  facebook: "https://www.facebook.com/",
  outlook: "https://outlook.live.com/",
};

const SEARCH_ENGINES = {
  youtube:
    "https://www.youtube.com/results?search_query=",

  wikipedia:
    "https://en.wikipedia.org/wiki/Special:Search?search=",

  github:
    "https://github.com/search?q=",

  reddit:
    "https://www.reddit.com/search/?q=",
};

function success(message) {
  return {
    ok: true,
    message,
  };
}

function cleanText(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeHost(host) {
  return host.replace(/^www\./, "");
}

function resolveWebsite(target) {
  const text = cleanText(target);

  const key = text.replace(/\s+/g, "");

  if (Object.hasOwn(SITES, key)) {
    return SITES[key];
  }

  // Support spoken domain names:
  // "example dot com" -> "example.com".

  const domain = text
    .replace(/\s+dot\s+/g, ".")
    .replace(/\s*\.\s*/g, ".")
    .replace(/^https?:\/\//, "");

  if (
    /^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,63}$/i
      .test(domain)
  ) {
    return new URL(
      "https://" + domain
    ).href;
  }

  return null;
}

async function getTabs(windowId) {
  const tabs = await chrome.tabs.query({
    windowId,
  });

  return tabs.sort(
    (a, b) => a.index - b.index
  );
}

async function activateTab(tab) {
  await chrome.tabs.update(
    tab.id,
    { active: true }
  );

  return success(
    `Switched to tab ${tab.index + 1}.`
  );
}

async function openTab(windowId, url) {
  const parsed = new URL(url);

  if (
    parsed.protocol !== "https:" ||
    parsed.username ||
    parsed.password
  ) {
    throw new Error(
      "Unsupported destination."
    );
  }

  await chrome.tabs.create({
    windowId,
    url: parsed.href,
    active: true,
  });
}

function matchesWebsite(tab, target, website) {
  if (website) {
    // When a known website is requested,
    // match its actual domain, not page titles.

    if (!tab.url) return false;

    try {
      const actual = normalizeHost(
        new URL(tab.url).hostname
      );

      const requested = normalizeHost(
        new URL(website).hostname
      );

      if (requested === "google.com") {
        return actual === requested;
      }

      if (requested === "en.wikipedia.org") {
        return (
          actual === "wikipedia.org" ||
          actual.endsWith(".wikipedia.org")
        );
      }

      return (
        actual === requested ||
        actual.endsWith("." + requested)
      );

    } catch {
      return false;
    }
  }

  // Unknown names may match the title
  // of an already-open webpage.

  const title = cleanText(tab.title);

  return Boolean(
    title &&
    title.includes(cleanText(target))
  );
}

async function findWebsite(
  current,
  target,
  mode
) {
  target = String(target || "").trim();

  if (!target || target.length > 200) {
    throw new Error("Invalid website name.");
  }

  const website = resolveWebsite(target);

  // Explicitly requesting a new tab
  // must never reuse an existing tab.

  if (mode === "open-new-site") {
    if (!website) {
      return success(
        "Website not recognized. Say its domain " +
        "or ask me to search for it."
      );
    }

    await openTab(current.windowId, website);

    return success(
      `Opened a new ${target} tab.`
    );
  }

  const tabs = await getTabs(
    current.windowId
  );

  const matches = tabs.filter(
    tab => matchesWebsite(
      tab,
      target,
      website
    )
  );

  if (
    matches.some(tab => tab.id === current.id)
  ) {
    return success(
      `You're already on ${target}.`
    );
  }

  if (matches.length === 1) {
    await activateTab(matches[0]);

    return success(
      `Switched to ${target}.`
    );
  }

  if (matches.length > 1) {
    const numbers = matches.map(
      tab => tab.index + 1
    );

    return success(
      `Multiple matching tabs: ${numbers.join(", ")}. ` +
      "Say go to tab followed by its number."
    );
  }

  if (mode === "switch-site") {
    return success(
      `No accessible ${target} tab found.`
    );
  }

  if (website) {
    await openTab(current.windowId, website);

    return success(
      `Opened ${target}.`
    );
  }

  return success(
    "Website not recognized. " +
    "Say its domain or ask me to search."
  );
}

export async function executeBrowserCommand(
  current,
  command
) {
  switch (command.type) {

    // SMART WEBSITE NAVIGATION

    case "open-site":
    case "open-new-site":
    case "switch-site":
      return findWebsite(
        current,
        command.target,
        command.type
      );

    // WEBSITE-SPECIFIC SEARCH

    case "site-search": {
      if (
        !Object.hasOwn(
          SEARCH_ENGINES,
          command.site
        )
      ) {
        throw new Error(
          "Unsupported search website."
        );
      }

      const query = String(
        command.query || ""
      ).trim();

      if (!query || query.length > 1000) {
        throw new Error(
          "Invalid search query."
        );
      }

      await openTab(
        current.windowId,

        SEARCH_ENGINES[command.site] +
          encodeURIComponent(query)
      );

      return success(
        `Searching ${command.site} for ${query}.`
      );
    }

    // TAB NAVIGATION

    case "numbered-tab":
    case "first-tab":
    case "last-tab": {
      const tabs = await getTabs(
        current.windowId
      );

      const index =
        command.type === "first-tab"
          ? 0
          : command.type === "last-tab"
            ? tabs.length - 1
            : command.number - 1;

      if (
        !Number.isInteger(index) ||
        index < 0 ||
        index >= tabs.length
      ) {
        return success(
          `There are ${tabs.length} tabs in this window.`
        );
      }

      return activateTab(tabs[index]);
    }

    // TAB MANAGEMENT

    case "close-tab": {
      const tabs = await getTabs(
        current.windowId
      );

      if (tabs.length <= 1) {
        return success(
          "I won't close the last tab in this window."
        );
      }

      if (current.pinned) {
        return success(
          "This tab is pinned. Unpin it first."
        );
      }

      await chrome.tabs.remove(current.id);

      return success("Tab closed.");
    }

    case "duplicate-tab": {
      const duplicate =
        await chrome.tabs.duplicate(
          current.id
        );

      if (duplicate?.id != null) {
        await chrome.tabs.update(
          duplicate.id,
          { active: true }
        );
      }

      return success("Tab duplicated.");
    }

    case "restore-tab": {
      const granted =
        await chrome.permissions.contains({
          permissions: ["sessions"],
        });

      if (!granted) {
        return success(
          "Enable restore-tab permission " +
          "in the voice settings first."
        );
      }

      const sessions =
        await chrome.sessions.getRecentlyClosed();

      const recentTab = sessions.find(
        session => session.tab?.sessionId
      );

      if (!recentTab) {
        return success(
          "No recently closed tab found."
        );
      }

      await chrome.sessions.restore(
        recentTab.tab.sessionId
      );

      return success("Tab reopened.");
    }

    case "pin-tab":
    case "unpin-tab":
      await chrome.tabs.update(
        current.id,
        {
          pinned: command.type === "pin-tab",
        }
      );

      return success(
        command.type === "pin-tab"
          ? "Tab pinned."
          : "Tab unpinned."
      );

    case "mute-tab":
    case "unmute-tab":
      await chrome.tabs.update(
        current.id,
        {
          muted: command.type === "mute-tab",
        }
      );

      return success(
        command.type === "mute-tab"
          ? "Tab muted."
          : "Tab unmuted."
      );

    default:
      throw new Error(
        "Unsupported browser command."
      );
  }
}
