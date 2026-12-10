# Live CPU frontend

This is the part of the project you see in the browser. The C++ engine
calculates the positions on the CPU, and React and Three.js draw the scene.

From the project root, run these commands. You need Node.js 24 and npm for
the frontend, plus a C++17 compiler and CMake 3.21 or later for the engine.

```sh
cd front
npm ci
npm run dev
```

`npm run dev` builds the CPU engine and starts the relay and Vite. Choose a
scene in the browser, then press Play. You can pause, restart, change the
speed and move the camera. [Open the live interface](http://127.0.0.1:5173/)

For CPU and CUDA benchmark commands, see the project README. To follow the
messages between the engine and the browser, see the bridge README.
[Project README](../README.md) · [Bridge README](bridge/README.md)
