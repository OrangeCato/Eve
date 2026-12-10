# E.V.E. — Multimodal AI Browser Assistance

E.V.E. combines computer vision, natural language processing, speech recognition and speech synthesis to provide local-first browser assistance.

## Features

- Real-time hand tracking and gesture navigation
- Virtual cursor and gesture-based clicking
- Voice-controlled browser navigation
- Context-aware website searches
- Tab management and media controls
- Natural spoken feedback
- Optional on-device AI reasoning

## Technology

| Component | Technology |
|---|---|
| Computer vision | MediaPipe |
| Speech recognition | Chrome on-device speech |
| Language reasoning | Gemini Nano |
| Speech synthesis | Kokoro |
| Local inference | Transformers.js and ONNX Runtime |
| Interface | React |
| Build system | Vite |
| Distribution | Chrome Extension, Manifest V3 |

## Architecture

E.V.E. combines deterministic browser capabilities with contextual AI interpretation. AI inference runs locally on compatible devices, without mandatory cloud inference APIs or a dedicated backend.

## Development installation

```bash
cd extension
npm ci
npm run build
```

Open `chrome://extensions`, enable Developer mode, select Load unpacked and choose `extension/dist`.

Camera and microphone access are optional. Some features require compatible hardware and initial model downloads.

## Release status

Version 1.0 Beta.

## Privacy

E.V.E. does not require an account or paid subscription. Camera, microphone and website permissions are user-controlled.

## License

E.V.E.'s original source code is licensed under GPL-3.0-only.

Third-party components retain their respective licenses. License notices are available in `extension/public/licenses/`.

Third-party source archives and provenance information are maintained in `third-party/`. Exact corresponding-source verification for the bundled eSpeak NG engine remains outstanding.

## Developer

Alessandra Zamora

Independent software engineering project exploring multimodal interaction, local AI and human assistance.