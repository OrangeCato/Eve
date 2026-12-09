
import { useState } from "react";

export default function TopNotice() {
  const [visible, setVisible] = useState(true);

  if (!visible) return null;

  return (
    <div className="eve-top-notice">
      <div>
        <strong>Experimental interface.</strong>
        {" "}
        Camera processing happens in your browser.
        Conversation uses a cloud AI service, which
        may occasionally be unavailable.
      </div>

      <button
        type="button"
        className="eve-text-button"
        aria-label="Dismiss information notice"
        onClick={() => setVisible(false)}
      >
        Dismiss
      </button>
    </div>
  );
}
