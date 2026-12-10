import { readFileSync, writeFileSync } from "node:fs";

const files = [
  "src/backends/onnx.js",
  "dist/transformers.web.js",
];

const pattern =
  /`https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@\$\{[^}]+\}\/dist\/`/g;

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

  const patched = source.replace(
    pattern,
    replacement
  );

  if (patched.includes("cdn.jsdelivr.net")) {
    throw new Error(
      "Unresolved CDN reference in " + path
    );
  }

  writeFileSync(file, patched);

  console.log("[EVE] Patched:", path);
}
