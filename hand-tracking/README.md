# Hand tracker

Follows up to two hands through your webcam, draws 21 points on each one, and counts the fingers you hold up.

Open `index.html` in Chrome or Edge, press **Start camera**, and allow the camera. There is nothing to install.

The first start downloads the hand model and its library (about 22 MB), so it needs an internet connection. Tracking runs in your browser, and the video is never uploaded.

To put it online, host it on an `https` address. Browsers block the camera on plain `http` pages, except on `localhost`.

Tracking uses Google's [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker). `index.html` pins the versions it uses.
