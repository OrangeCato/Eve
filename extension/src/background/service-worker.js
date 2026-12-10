
import { MESSAGE } from "../shared/messages.js";

import {
  getActiveTab,
  switchTab,
  changeZoom,
} from "./tabs.js";

import {
  executeContextAction,
} from "./context-actions.js";

import {
  executeBrowserCommand,
} from "./browser-commands.js";

async function sendToTab(tabId, type, payload = {}) {
  return chrome.tabs.sendMessage(
    tabId,
    { type, payload },
    { frameId: 0 }
  );
}

function unavailablePage() {
  return {
    ok: true,
    pageAvailable: false,
    message:
      "Page controls unavailable. " +
      "Browser navigation is still enabled.",
  };
}

function isAccessError(error) {
  return /cannot access|missing host permission|extensions gallery|not allowed to access/i
    .test(error.message || "");
}

async function connectTab(tab) {
  if (
    tab.url &&
    !/^https?:\/\//i.test(tab.url)
  ) {
    return unavailablePage();
  }

  try {
    let status;

    try {
      status = await sendToTab(
        tab.id,
        MESSAGE.PING
      );
    } catch {
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        files: ["content.js"],
      });
    }

    if (!status?.connected) {
      const result = await sendToTab(
        tab.id,
        MESSAGE.CONNECT
      );

      if (!result?.ok) {
        throw new Error(
          "Could not connect to this page."
        );
      }
    }

    return {
      ok: true,
      pageAvailable: true,
      tabId: tab.id,
    };

  } catch (error) {
    if (isAccessError(error)) {
      return unavailablePage();
    }

    throw error;
  }
}

chrome.action.onClicked.addListener(tab => {
  chrome.sidePanel.open({
    windowId: tab.windowId,
  }).catch(console.warn);
});

async function handleMessage(message) {
  const tab = await getActiveTab();

  if (!tab?.id) {
    throw new Error("No active browser tab.");
  }

  if (message.type === MESSAGE.GET_STATUS) {
    try {
      const result = await sendToTab(
        tab.id,
        MESSAGE.PING
      );

      return {
        ok: true,
        connected: Boolean(result?.connected),
      };

    } catch {
      return {
        ok: true,
        connected: false,
      };
    }
  }

  if (message.type !== MESSAGE.EXECUTE) {
    throw new Error("Unsupported message.");
  }

  const action = message.action;
  const payload = message.payload || {};

  switch (action) {

    case "EVE_CONTEXT_ACTION":
      return executeContextAction(
        tab,
        payload
      );

    case "EVE_BROWSER_COMMAND":
      return executeBrowserCommand(
        tab,
        payload
      );

    // BROWSER-LEVEL ACTIONS

    case MESSAGE.NEXT_TAB:
      return {
        ok: true,
        changed: await switchTab(1),
      };

    case MESSAGE.PREVIOUS_TAB:
      return {
        ok: true,
        changed: await switchTab(-1),
      };

    case "EVE_SEARCH": {
      const query = String(
        payload.query || ""
      ).trim();

      if (!query || query.length > 1000) {
        throw new Error("Invalid search query.");
      }

      await chrome.tabs.create({
        windowId: tab.windowId,
        url:
          "https://www.google.com/search?q=" +
          encodeURIComponent(query),
        active: true,
      });

      return { ok: true };
    }

    
    case "EVE_OPEN_URL": {
      const url = new URL(
        String(payload.url || "")
      );
    
      if (
        url.protocol !== "https:" ||
        url.username ||
        url.password
      ) {
        throw new Error(
          "Unsupported website URL."
        );
      }
    
      await chrome.tabs.create({
        windowId: tab.windowId,
        url: url.href,
        active: true,
      });
    
      return { ok: true };
    }
    
    case "EVE_RESET_ZOOM":
      await chrome.tabs.setZoom(
        tab.id,
        1
      );
    
      return { ok: true };    

    case "EVE_NEW_TAB":
      await chrome.tabs.create({
        windowId: tab.windowId,
        url: "https://www.google.com/",
        active: true,
      });

      return { ok: true };

    case "EVE_BACK":
      await chrome.tabs.goBack(tab.id);
      return { ok: true };

    case "EVE_FORWARD":
      await chrome.tabs.goForward(tab.id);
      return { ok: true };

    case "EVE_RELOAD":
      await chrome.tabs.reload(tab.id);
      return { ok: true };

    case MESSAGE.ZOOM_IN:
      return {
        ok: true,
        zoom: await changeZoom(tab.id, 1),
      };

    case MESSAGE.ZOOM_OUT:
      return {
        ok: true,
        zoom: await changeZoom(tab.id, -1),
      };

    // PAGE-LEVEL ACTIONS

    case MESSAGE.CONNECT:
      return connectTab(tab);

    case MESSAGE.MOVE_CURSOR:
    case MESSAGE.SCROLL: {
      const connection = await connectTab(tab);

      if (!connection.pageAvailable) {
        return connection;
      }

      const current = await getActiveTab();

      if (current?.id !== tab.id) {
        return {
          ok: true,
          pageAvailable: false,
        };
      }

      const result = await sendToTab(
        tab.id,
        action,
        payload
      );

      return {
        ...result,
        pageAvailable: true,
      };
    }

    case MESSAGE.CLICK: {
      // Never automatically reconnect and click.
      // The cursor must already be on the page.

      let status;

      try {
        status = await sendToTab(
          tab.id,
          MESSAGE.PING
        );
      } catch {
        return unavailablePage();
      }

      if (!status?.connected) {
        return {
          ok: false,
          error: "Point at an element before selecting.",
        };
      }

      const current = await getActiveTab();

      if (current?.id !== tab.id) {
        return unavailablePage();
      }

      return sendToTab(
        tab.id,
        MESSAGE.CLICK,
        payload
      );
    }

    case MESSAGE.DISCONNECT:
    case MESSAGE.CANCEL:
      try {
        await sendToTab(tab.id, action);
      } catch {
        // Already disconnected.
      }

      return { ok: true };

    default:
      throw new Error("Unsupported action.");
  }
}

chrome.runtime.onMessage.addListener(
  (message, sender, sendResponse) => {

    const panelUrl = chrome.runtime.getURL(
      "src/sidepanel/index.html"
    );

    if (
      sender.id !== chrome.runtime.id ||
      sender.url !== panelUrl
    ) {
      return false;
    }

    handleMessage(message)
      .then(sendResponse)
      .catch(error => {
        console.warn(
          "E.V.E. action:",
          message.action,
          error.message
        );

        sendResponse({
          ok: false,
          error: error.message,
        });
      });

    return true;
  }
);
