
import { MESSAGE } from "../shared/messages.js";

export async function executeAction(
  action,
  payload = {}
) {
  try {
    const result =
      await chrome.runtime.sendMessage({
        type: MESSAGE.EXECUTE,
        action,
        payload,
      });

    return result || {
      ok: false,
      error: "No response from E.V.E.",
    };

  } catch (error) {
    return {
      ok: false,
      error: error.message ||
        "Browser action unavailable.",
    };
  }
}

export const actions = {
  connect: () =>
    executeAction(MESSAGE.CONNECT),

  disconnect: () =>
    executeAction(MESSAGE.DISCONNECT),

  move: pointer =>
    executeAction(
      MESSAGE.MOVE_CURSOR,
      pointer
    ),

  click: () =>
    executeAction(MESSAGE.CLICK),

  scroll: amount =>
    executeAction(
      MESSAGE.SCROLL,
      { amount }
    ),

  nextTab: () =>
    executeAction(MESSAGE.NEXT_TAB),

  previousTab: () =>
    executeAction(MESSAGE.PREVIOUS_TAB),

  zoomIn: () =>
    executeAction(MESSAGE.ZOOM_IN),

  zoomOut: () =>
    executeAction(MESSAGE.ZOOM_OUT),

  cancel: () =>
    executeAction(MESSAGE.CANCEL),

  search: query =>
    executeAction(
      "EVE_SEARCH",
      { query }
    ),

  newTab: () =>
    executeAction("EVE_NEW_TAB"),

  back: () =>
    executeAction("EVE_BACK"),

  forward: () =>
    executeAction("EVE_FORWARD"),

  reload: () =>
    executeAction("EVE_RELOAD"),
};
