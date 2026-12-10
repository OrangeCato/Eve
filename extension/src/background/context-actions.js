import {
    executeBrowserCommand,
  } from "./browser-commands.js";

const SEARCH_SITES = {
  google: {
    host: "google.com",
    url: "https://www.google.com/search?q=",
  },
  youtube: {
    host: "youtube.com",
    url: "https://www.youtube.com/results?search_query=",
  },
  wikipedia: {
    host: "wikipedia.org",
    url: "https://en.wikipedia.org/wiki/Special:Search?search=",
  },
  github: {
    host: "github.com",
    url: "https://github.com/search?q=",
  },
  reddit: {
    host: "reddit.com",
    url: "https://www.reddit.com/search/?q=",
  },
};

export function websiteFor(url) {
  try {
    const host = new URL(url).hostname;

    for (const [name, site] of Object.entries(SEARCH_SITES)) {
      if (
        host === site.host ||
        host.endsWith("." + site.host)
      ) {
        return name;
      }
    }
  } catch {
    // Page information unavailable.
  }

  return null;
}

function success(message) {
  return { ok: true, message };
}

async function assertCurrentPage(tab, command) {
  const [active] = await chrome.tabs.query({
    active: true,
    windowId: tab.windowId,
  });

  if (
    !active ||
    active.id !== tab.id ||
    active.id !== command.tabId ||
    (
      command.pageUrl &&
      active.url !== command.pageUrl
    )
  ) {
    throw new Error(
      "The active page changed. Please repeat your command."
    );
  }
}

async function search(tab, command) {
  const query = String(command.query || "").trim();

  if (!query || query.length > 1000) {
    throw new Error("Invalid search query.");
  }

  const currentSite = websiteFor(tab.url);

  const destination =
    command.destination === "auto"
      ? currentSite || "google"
      : command.destination;

  if (!Object.hasOwn(SEARCH_SITES, destination)) {
    throw new Error("Unsupported search destination.");
  }

  const url =
    SEARCH_SITES[destination].url +
    encodeURIComponent(query);

  await assertCurrentPage(tab, command);

  if (currentSite === destination) {
    await chrome.tabs.update(tab.id, { url });
  } else {
    await chrome.tabs.create({
      windowId: tab.windowId,
      url,
      active: true,
    });
  }

  return success(
    `Searching ${destination} for ${query}.`
  );
}

async function controlMedia(tab, command) {
  const actions = [
    "play",
    "pause",
    "volume-up",
    "volume-down",
    "mute-media",
    "unmute-media",
  ];

  if (!actions.includes(command.action)) {
    throw new Error("Unsupported media action.");
  }

  await assertCurrentPage(tab, command);

  const [execution] =
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },

      args: [
        command.action,
        command.pageUrl,
      ],

      func: async (action, expectedUrl) => {
        if (expectedUrl && location.href !== expectedUrl) {
          return {
            ok: false,
            error: "The active page changed.",
          };
        }

        const isYouTube =
            location.hostname === "youtube.com" ||
            location.hostname.endsWith(".youtube.com");

        const mainPlayer = isYouTube
            ? document.querySelector(
                "#movie_player video.html5-main-video"
                )
            : null;

const players = mainPlayer
  ? [mainPlayer]
  : Array.from(
      document.querySelectorAll("video, audio")
    );

        const playing = players.filter(
          p => !p.paused && !p.ended
        );

        const visible = players.filter(p => {
          const rect = p.getBoundingClientRect();

          return rect.width > 0 &&
            rect.height > 0;
        });

        const candidates = playing.length
          ? playing
          : visible.length
            ? visible
            : players;

        if (candidates.length !== 1) {
          return {
            ok: false,
            error: candidates.length
              ? "Multiple media players found."
              : "No media player found.",
          };
        }

        const player = candidates[0];

        switch (action) {
          case "play":
            try {
              await player.play();

              return {
                ok: true,
                message: "Playing.",
              };
            } catch {
              return {
                ok: false,
                error: "The website blocked playback.",
              };
            }

            case "pause":
                player.pause();
              
                await new Promise(
                  resolve => setTimeout(resolve, 200)
                );
              
                if (!player.paused) {
                  return {
                    ok: false,
                    error: "The player did not remain paused.",
                  };
                }
              
                return {
                  ok: true,
                  message: "Paused.",
                };

          case "volume-up":
            player.volume = Math.min(
              1, player.volume + 0.1
            );
            break;

          case "volume-down":
            player.volume = Math.max(
              0, player.volume - 0.1
            );
            break;

          case "mute-media":
            player.muted = true;

            return {
              ok: true,
              message: "Media muted.",
            };

          case "unmute-media":
            player.muted = false;

            return {
              ok: true,
              message: "Media unmuted.",
            };
        }

        return {
          ok: true,
          message:
            "Volume " +
            Math.round(player.volume * 100) +
            "%",
        };
      },
    });

  return execution?.result || {
    ok: false,
    error: "Media controls unavailable.",
  };
}

async function selectYouTubeResult(tab, command) {
  if (
    websiteFor(tab.url) !== "youtube" ||
    new URL(tab.url).pathname !== "/results"
  ) {
    throw new Error(
      "Open YouTube search results first."
    );
  }

  const index = Number(command.index);

  if (
    !Number.isInteger(index) ||
    index < 1 ||
    index > 10
  ) {
    throw new Error("Invalid video number.");
  }

  await assertCurrentPage(tab, command);

  const [execution] =
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },

      func: () => {
        const links = Array.from(
          document.querySelectorAll(
            "ytd-video-renderer a#video-title"
          )
        );

        const seen = new Set();

        return links
          .filter(link => {
            if (!link.getClientRects().length) {
              return false;
            }

            try {
              const url = new URL(link.href);
              const id = url.searchParams.get("v");

              if (
                url.origin !== location.origin ||
                url.pathname !== "/watch" ||
                !id ||
                seen.has(id)
              ) {
                return false;
              }

              seen.add(id);
              return true;

            } catch {
              return false;
            }
          })
          .slice(0, 10)
          .map(link => ({
            title: (
              link.textContent ||
              link.title ||
              "Video"
            ).trim().slice(0, 200),

            url: link.href,
          }));
      },
    });

  const results = execution?.result || [];
  const selected = results[index - 1];

  if (!selected) {
    throw new Error(
      `Could not find video result ${index}.`
    );
  }

  const url = new URL(selected.url);

  if (
    url.protocol !== "https:" ||
    websiteFor(url.href) !== "youtube" ||
    url.pathname !== "/watch" ||
    !url.searchParams.get("v")
  ) {
    throw new Error("Invalid video destination.");
  }

  await assertCurrentPage(tab, command);

  await chrome.tabs.update(tab.id, {
    url: url.href,
  });

  return success(`Opening ${selected.title}.`);
}

export async function executeContextAction(
  tab,
  command
) {
  await assertCurrentPage(tab, command);

  switch (command.action) {
    case "search":
      return search(tab, command);

    case "play-result":
      return selectYouTubeResult(tab, command);

    case "open-site":
    case "switch-site":
    case "open-new-site":
    return executeBrowserCommand(tab, {
        type: command.action,
        target: command.query,
    });

    case "back":
    await chrome.tabs.goBack(tab.id);
    return success("Navigated back.");

    case "forward":
    await chrome.tabs.goForward(tab.id);
    return success("Navigated forward.");

    case "reload":
    await chrome.tabs.reload(tab.id);
    return success("Page refreshed.");

    case "next-tab":
    case "previous-tab": {
    const tabs = await chrome.tabs.query({
        windowId: tab.windowId,
    });

    tabs.sort((a, b) => a.index - b.index);

    const index = tabs.findIndex(
        item => item.id === tab.id
    );

    const direction =
        command.action === "next-tab" ? 1 : -1;

    const target = tabs[index + direction];

    if (!target) {
        return success("End of tab list.");
    }

    await chrome.tabs.update(target.id, {
        active: true,
    });

    return success("Tab switched.");
    }
    case "play":
    case "pause":
    case "volume-up":
    case "volume-down":
    case "mute-media":
    case "unmute-media":
      return controlMedia(tab, command);

    default:
      throw new Error(
        "Unsupported contextual action."
      );
  }
}
