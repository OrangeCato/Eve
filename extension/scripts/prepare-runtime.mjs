import { readFileSync, writeFileSync } from "node:fs";

const files = [
  "src/backends/onnx.js",
  "dist/transformers.web.js",
];

const original =
  '`https://cdn.jsdelivr.net/npm/@huggingface/transformers@${env.version}/dist/`';

const replacement =
  'globalThis.chrome.runtime.getURL("tts-runtime/")';

for (const path of files) {
  const file = new URL(
    "../node_modules/@huggingface/transformers/" + path,
    import.meta.url
  );

  const source = readFileSync(file, "utf8");

  if (!source.includes("cdn.jsdelivr.net")) {
    console.log("[EVE] Already local:", path);
    continue;
  }

  if (!source.includes(original)) {
    throw new Error(
      "Unexpected runtime configuration in " + path
    );
  }

  const patched = source.replaceAll(
    original,
    replacement
  );

  writeFileSync(file, patched);

  console.log("[EVE] Patched:", path);
}
