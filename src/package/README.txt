Irodori
=======

Text-to-speech application (Irodori-TTS v5-Small on its own inference engine).

Start
-----
  With a window:
    Windows  double-click irodori-app.exe
    macOS    double-click irodori-tts-server.app
    Linux    ./irodori-app
  Closing the window stops the server.

  Server only (use it from a browser or through the API):
    Windows  irodori-server.exe
    macOS    irodori-tts-server.app/Contents/MacOS/irodori-server --port 18889
    Linux    ./irodori-server
  Then open http://127.0.0.1:18889/ in a browser. If port 18889 is in use, the
  server takes the next free port; the address is printed when it starts.

First start
-----------
The models are not included. On the first start about 5 GB is downloaded from
Hugging Face into the data folder:
    Windows  %APPDATA%\irodori-tts-server
    macOS    ~/Library/Application Support/irodori-tts-server
    Linux    ~/.local/share/irodori-tts-server

GPU
---
Choose the backend in "Advanced settings".
    Windows  Direct3D 12 (any vendor)
    macOS    Metal (Apple silicon)
    Linux    NVIDIA CUDA. The NVIDIA driver is required. If CUDA 12 is not
             installed, the dialog offers to download NVIDIA's libraries
             (about 0.6 GB, under NVIDIA's license agreement).

Requirements
------------
    Windows  Windows 10/11 (x64, AVX2), WebView2 runtime (part of Windows 11)
    macOS    Apple silicon, macOS 14 or later
    Linux    x86-64 (AVX2), glibc 2.39 or later; the window needs WebKitGTK 4.1
             (Ubuntu: libwebkit2gtk-4.1-0)

The application is not code-signed.
    Windows  SmartScreen may warn: "More info" -> "Run anyway".
    macOS    The first time, right-click irodori-tts-server.app -> "Open". If macOS still
             refuses, run:  xattr -dr com.apple.quarantine irodori-tts-server.app

Licenses
--------
LICENSE.txt (this application, MIT) and THIRD-PARTY-LICENSES.txt. The same
information is shown in the application ("License information").
The models have their own terms of use; see their model cards.
