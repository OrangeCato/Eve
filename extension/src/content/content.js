(() => {
    if (globalThis.__EVE_INSTALLED__) return;
  
    globalThis.__EVE_INSTALLED__ = true;
  
    let connected = false;
    let cursor = null;
    let host = null;
  
    let position = {
      x: window.innerWidth / 2,
      y: window.innerHeight / 2,
    };
  
    function createCursor() {
      if (host) return;
  
      host = document.createElement("div");
  
      host.style.cssText = `
        position: fixed !important;
        inset: 0 !important;
        pointer-events: none !important;
        z-index: 2147483647 !important;
      `;
  
      const shadow = host.attachShadow({
        mode: "closed",
      });
  
      cursor = document.createElement("div");
  
      const style = document.createElement("style");
  
      style.textContent = `
      
      .eve-cursor {
        position: fixed;
        width: 28px;
        height: 28px;
      
        border: 2px solid #111111;
        border-radius: 50%;
      
        background: rgba(255, 255, 255, .18);
      
        box-shadow:
          0 0 0 2px rgba(255, 255, 255, .9);
      
        transform: translate(-50%, -50%);
        pointer-events: none;
      }
      
      .eve-cursor::after {
        content: "";
        position: absolute;
      
        width: 5px;
        height: 5px;
      
        left: 50%;
        top: 50%;
      
        border-radius: 50%;
        transform: translate(-50%, -50%);
      
        background: #111111;
      }
      
      .eve-cursor.target {
        border-color: #4874f5;
        background: rgba(72, 116, 245, .18);
      }
      
      .eve-cursor.clicking {
        background: rgba(72, 116, 245, .65);
      }      
      `;
  
      cursor.className = "eve-cursor";
  
      shadow.append(style, cursor);
      document.documentElement.append(host);
  
      renderCursor();
    }
  
    function removeCursor() {
      host?.remove();
      host = null;
      cursor = null;
    }
  
    function getTarget() {
      const element = document.elementFromPoint(
        position.x,
        position.y
      );
  
      return element?.closest(
        "a[href], button, [role='button'], summary"
      ) || null;
    }
  
    function renderCursor() {
      if (!cursor) return;
  
      cursor.style.left = position.x + "px";
      cursor.style.top = position.y + "px";
  
      cursor.classList.toggle(
        "target",
        Boolean(getTarget())
      );
    }
  
    function clamp(value, min, max) {
      return Math.max(
        min,
        Math.min(max, value)
      );
    }
  
    function move(payload) {
      if (
        !Number.isFinite(payload.x) ||
        !Number.isFinite(payload.y)
      ) {
        return;
      }
  
      position = {
        x: clamp(
          payload.x * window.innerWidth,
          0,
          window.innerWidth - 1
        ),
  
        y: clamp(
          payload.y * window.innerHeight,
          0,
          window.innerHeight - 1
        ),
      };
  
      renderCursor();
    }
  
    function click() {
      const target = getTarget();
  
      if (!target) {
        return {
          ok: false,
          error: "No supported control selected.",
        };
      }
  
      if (
        target.disabled ||
        target.getAttribute("aria-disabled") === "true"
      ) {
        return {
          ok: false,
          error: "This control is disabled.",
        };
      }
  
      // Do not directly activate form submission
      // controls in this initial version.
      if (
        target.matches(
          "button[type='submit'], button:not([type])"
        ) &&
        target.closest("form")
      ) {
        return {
          ok: false,
          error: "Form submission is not supported.",
        };
      }
  
      if (target.matches("a[href]")) {
        const url = new URL(
          target.href,
          document.baseURI
        );
  
        if (!["http:", "https:"].includes(url.protocol)) {
          return {
            ok: false,
            error: "Unsupported link.",
          };
        }
      }
  
      target.click();
  
      cursor?.classList.add("clicking");
  
      setTimeout(() => {
        cursor?.classList.remove("clicking");
      }, 180);
  
      return { ok: true };
    }
  
    
    function scroll(payload) {
      const amount = Number(payload.amount);

      if (!Number.isFinite(amount)) return;

      const delta = clamp(amount, -900, 900);

      let element = document.elementFromPoint(
        position.x,
        position.y
      );

      // Scroll a container under the cursor
      // if it supports vertical scrolling.

      while (
        element &&
        element !== document.body &&
        element !== document.documentElement
      ) {
        const style =
          window.getComputedStyle(element);

        const scrollable =
          /auto|scroll|overlay/.test(
            style.overflowY
          ) &&
          element.scrollHeight >
            element.clientHeight + 1;

        const canScrollDown =
          element.scrollTop +
          element.clientHeight <
          element.scrollHeight - 1;

        const canScrollUp =
          element.scrollTop > 1;

        if (
          scrollable &&
          (
            (delta > 0 && canScrollDown) ||
            (delta < 0 && canScrollUp)
          )
        ) {
          element.scrollBy({
            top: delta,
            behavior: "instant",
          });

          return;
        }

        element = element.parentElement;
      }

      // Otherwise scroll the main webpage.

      window.scrollBy({
        top: delta,
        behavior: "instant",
      });
    }

  
    chrome.runtime.onMessage.addListener(
      (message, sender, respond) => {
        if (sender.id !== chrome.runtime.id) {
          return false;
        }
  
        const payload = message.payload || {};
  
        switch (message.type) {
          case "EVE_PING":
            respond({ connected });
            break;
  
          case "EVE_CONNECT":
            connected = true;
            createCursor();
            respond({ ok: true });
            break;
  
          case "EVE_DISCONNECT":
          case "EVE_CANCEL":
            connected = false;
            removeCursor();
            respond({ ok: true });
            break;
  
          case "EVE_MOVE_CURSOR":
            if (connected) move(payload);
            respond({ ok: connected });
            break;
  
          case "EVE_CLICK":
            respond(
              connected
                ? click()
                : { ok: false }
            );
            break;
  
          case "EVE_SCROLL":
            if (connected) scroll(payload);
            respond({ ok: connected });
            break;
  
          default:
            respond({ ok: false });
        }
  
        return false;
      }
    );
    
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        connected = false;
        removeCursor();
      }
    });
    
    window.addEventListener("resize", () => {
      position.x = clamp(
        position.x, 0, window.innerWidth - 1
      );
  
      position.y = clamp(
        position.y, 0, window.innerHeight - 1
      );
  
      renderCursor();
    });
  
    window.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        connected = false;
        removeCursor();
      }
    });
  })();