# Bernard: Desktop AI Companion

Bernard is a Windows desktop AI companion built with Tauri. It lives as a small always-on-top avatar, supports quick chat from a docked panel, and can attach screen snips for visual questions.

## What it does

- **Desktop avatar + chat panel**: A transparent, draggable avatar with a docked conversation panel.
- **Screen snips**: Global hotkey (`Alt+B` by default) to capture a display region and attach it to chat.
- **Gemini-powered replies**: Sends chat messages (and attached snip images) to the configured Gemini model through the Gemini API.
- **Local app data**: Conversations, settings, and captured snips are stored locally in `%APPDATA%/com.bernard.desktop`.

## Requirements

- Windows 10/11
- A Gemini API key

## Development

### Prerequisites

- Node.js + npm
- Rust toolchain
- Tauri prerequisites for Windows

### Run locally

```powershell
npm install
npm run app:dev
```

### Build

```powershell
npm run app:build
```

## Configuration

Open Settings in the app to configure:

- **Gemini API key**: Required for chat requests.
- **Model**: Gemini model ID (default: `gemini-1.5-flash`).
- **Hotkey**: Global snip shortcut (default: `Alt+B`).
- **Theme**: Light, Dark, or System.
- **Avatar size**: Desktop avatar size.

## Privacy notes

- Chat text and attached images are sent to Google’s Gemini API when you request a response.
- Bernard does not include analytics/telemetry code.
- Local conversation history and snips are stored on your machine.

## License

MIT. See [LICENSE](LICENSE).
