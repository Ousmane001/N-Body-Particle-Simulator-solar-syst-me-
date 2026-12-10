# How the browser talks to the CPU engine

The relay starts `build/nbody_cpu` and sends it commands such as `step 10`.
The engine replies with one JSON message per line. The relay forwards the
messages to the browser as Server-Sent Events, and the renderer uses the
positions to draw each frame.

- [server.mjs](server.mjs) starts the engine and forwards messages.
- [client.ts](client.ts) listens for updates and sends the browser controls.
- [types.ts](types.ts) describes the messages and frame data.
- [solar-bodies.json](data/solar-bodies.json) stores display details such as names, textures and visual sizes.

The relay asks for one batch at a time. Pause stops it from asking for the next
batch. Restart starts a new engine process with the current settings. A new
browser connection gets the initial scene data and the latest update, and the
relay pauses when the last browser disconnects.

Vite forwards `/api` calls to the relay at `127.0.0.1:8787`.

- **GET** `/api/events` for live updates and `/api/health` for a status check.
- **POST** `/api/session`, `/api/play`, `/api/pause`, `/api/reset` and `/api/speed` for the controls.
