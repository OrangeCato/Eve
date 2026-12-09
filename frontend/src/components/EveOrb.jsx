
export default function EveOrb({
  state = "idle",
}) {
  const labels = {
    idle: "Awaiting interaction",
    listening: "Listening",
    thinking: "Thinking",
    preparingVoice: "Preparing speech",
    speaking: "Speaking",
    active: "Ready",
  };

  return (
    <div
      className={"eve-orb-container is-" + state}
      role="status"
    >
      <div className="eve-orb">
        <div className="orb-glow" />
        <div className="orb-core" />

        {Array.from({ length: 10 }, (_, index) => (
          <span
            key={index}
            className="orb-ring"
            style={{
              "--rotation": index * 18 + "deg",
              "--delay": index * -0.3 + "s",
            }}
          />
        ))}

        <div className="orb-orbit" />
      </div>

      <div className="orb-caption">
        {labels[state] || labels.idle}
      </div>
    </div>
  );
}
