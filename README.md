# RAG-Powered Voice Chat Agent

A voice-based conversational agent with RAG (Retrieval-Augmented Generation) capabilities built using LiveKit and LlamaIndex.

## Features

- Real-time voice conversations using LiveKit's audio streaming
- Voice activity detection for natural conversation flow
- RAG integration with LlamaIndex for knowledge-based responses
- High-quality text-to-speech using Cartesia
- Speech-to-text using AssemblyAI

## Prerequisites

- Python 3.8+
- Ollama (for local LLM)
- API keys for:
  - LiveKit
  - AssemblyAI
  - Cartesia

## Setup

1. Clone this repository:
   ```
   git clone <your-repo-url>
   cd <repo-directory>
   ```

2. Create and activate a virtual environment:
   ```
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

4. Create a `.env` file with your API keys:
   ```
   LIVEKIT_URL=<your-livekit-url>
   LIVEKIT_API_KEY=<your-livekit-api-key>
   LIVEKIT_API_SECRET=<your-livekit-api-secret>
   ASSEMBLYAI_API_KEY=<your-assemblyai-api-key>
   CARTESIA_API_KEY=<your-cartesia-api-key>
   ```

5. Place your knowledge base documents in the `docs/` directory.

## Usage

### Using the runner script

Run the voice agent using the provided runner script in development mode (default):

```
python run_voice_agent.py
```

Or specify a custom room name and mode:

```
python run_voice_agent.py --room my-custom-room --mode dev
```

### Using voice_agent.py directly

You can also run the agent directly with the following commands:

- Development mode:
  ```
  python voice_agent.py dev
  ```

- Connect to a specific room:
  ```
  python voice_agent.py connect --room my-room-name
  ```

- Production mode:
  ```
  python voice_agent.py start
  ```

- Download dependencies:
  ```
  python voice_agent.py download-files
  ```

## Connecting to the Voice Agent

1. After starting the agent, note the LiveKit room name that is displayed.
2. Use a LiveKit client application to connect to the same room:
   - You can use the web client at: https://example.livekit.io
   - Enter your LIVEKIT_URL value (e.g., wss://audi-agent-bumbxuzx.livekit.cloud)
   - Enter the same room name that you used when starting the agent
   - Enter any username for yourself
   - Click "Join Room" and allow microphone permissions

## Example Room Names

Here are some example room names you can use:
- voice-agent-test
- demo-room-123
- my-voice-assistant
- rag-voice-demo

## Customizing the Agent

### Changing the Voice

Edit the `voice_agent.py` file and modify the voice ID in the `cartesia.TTS` configuration:

```python
tts=cartesia.TTS(
    model="sonic-2",
    voice="<your-preferred-voice-id>",
),
```

### Updating the Knowledge Base

1. Add or replace documents in the `docs/` directory
2. Delete the `chat-engine-storage` directory to force reindexing:
   ```
   rm -rf chat-engine-storage
   ```
3. Run the agent again, and it will create a new index

## Troubleshooting

- **Missing dependencies**: Run `pip install -r requirements.txt` to ensure all dependencies are installed
- **API key errors**: Double-check your `.env` file for correct API keys
- **Voice not working**: Ensure your microphone is properly connected and permissions are granted
- **LLM errors**: Make sure Ollama is running and the specified model is installed
- **Connection errors**: Verify your LiveKit URL, API key, and secret are correct
- **"invalid authorization token" error**: Try using the commands directly:
  ```
  python voice_agent.py dev
  ```
  or regenerate a token with:
  ```
  livekit-cli create-token --api-key=YOUR_API_KEY --api-secret=YOUR_API_SECRET --join --room=test-room --identity=agent
  ```

## License

[Specify your license here] 