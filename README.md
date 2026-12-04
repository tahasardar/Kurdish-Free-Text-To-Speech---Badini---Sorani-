# Local Badini Text to Speech

Generate audio from Badini Kurdish text on your Mac. This preview runs separately from the Dengê Me mobile app, which uses OpenRouter.

## Start the server

The Python runtime and voice models should already be installed on your Mac. Open Terminal and run:

```bash
cd "$HOME/Documents/flutter_projects/local_dev" &&
  HF_HUB_OFFLINE=1 "$HOME/Library/Application Support/Dengê Me/voice-clone/runtime/bin/python" server.py
```

Wait for the server address to appear, then open [localhost:8790](http://127.0.0.1:8790/). Keep Terminal open while using the preview. Press **Control+C** to stop the server.

## Generate speech

1. Enter Badini Kurdish text in Arabic script, such as `سلاڤ، تو چەوای؟`.
2. Select a speech engine and voice.
3. Click **Generate speech**. When the audio is ready, press **Play**.

Open the [local tools page](http://127.0.0.1:8790/tools) for reference recordings, voice design, and speech recognition. To use your own voice, choose **My own voice**, provide a WAV recording, and enter the exact words spoken in it.
