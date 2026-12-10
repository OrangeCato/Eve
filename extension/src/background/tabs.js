
export async function getActiveTab() {
  const tabs = await chrome.tabs.query({
    active: true,
    currentWindow: true,
  });

  return tabs[0] || null;
}

export async function switchTab(direction) {
  const current = await getActiveTab();

  if (!current) {
    throw new Error("No active browser tab.");
  }

  const tabs = await chrome.tabs.query({
    windowId: current.windowId,
  });

  const ordered = tabs.sort(
    (a, b) => a.index - b.index
  );

  const index = ordered.findIndex(
    tab => tab.id === current.id
  );

  if (index < 0) return false;

  const nextIndex = index + direction;

  // Do not wrap around the tab list.

  if (
    nextIndex < 0 ||
    nextIndex >= ordered.length
  ) {
    return false;
  }

  await chrome.tabs.update(
    ordered[nextIndex].id,
    { active: true }
  );

  return true;
}

export async function changeZoom(tabId, direction) {
  const current = await chrome.tabs.getZoom(tabId);

  const next = Math.max(
    0.5,
    Math.min(
      2.5,
      Math.round(
        (current + direction * 0.1) * 100
      ) / 100
    )
  );

  await chrome.tabs.setZoom(tabId, next);

  return next;
}
