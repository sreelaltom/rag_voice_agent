# Simple Voice RAG Chatbot

A lightweight voice-enabled chatbot with RAG (Retrieval-Augmented Generation) capabilities built with Flask and OpenRouter API.

## Features

- Voice recognition using browser's Web Audio API and Google's Speech Recognition
- Text-to-speech using pyttsx3
- RAG capabilities using LangChain and Chroma vector store
- Responsive web interface
- Easy document ingestion
- No need for LiveKit or other complex setups

## Prerequisites

- Python 3.8+
- OpenRouter API key
- Documents for your knowledge base (PDF files)

## Setup

1. Create a virtual environment:
   ```
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root with your OpenRouter API key:
   ```
   OPENROUTER_API_KEY=your_openrouter_api_key
   ```

4. Add your PDF documents to the `docs` directory.

## Usage

1. Start the application:
   ```
   python app.py
   ```

2. Open your browser and navigate to:
   ```
   http://localhost:5000
   ```

3. You can interact with the chatbot in two ways:
   - Type your questions in the text input
   - Click the microphone button and speak your questions

## How It Works

1. **RAG Processing**:
   - PDF documents are ingested and split into chunks
   - Text chunks are embedded using HuggingFace embeddings
   - Embeddings are stored in a Chroma vector store
   - When a question is asked, the system retrieves the most relevant text chunks

2. **Voice Interaction**:
   - Browser's Web Audio API captures your voice
   - Audio is sent to Google's Speech Recognition API for transcription
   - OpenRouter processes your question along with relevant document context
   - Response is converted to speech using pyttsx3

3. **Web Interface**:
   - Clean, responsive design
   - Real-time recording indicator
   - Chat history display

## Customizing

- **Change the LLM Model**: Edit the `model` parameter in the `query_openrouter` function
- **Adjust Voice Settings**: Modify the TTS settings in the `text_to_speech` function
- **Add More Document Types**: Extend the `get_vector_db` function with additional loaders

## Troubleshooting

- **Microphone not working**: Check browser permissions for microphone access
- **Speech recognition errors**: Ensure you're speaking clearly and in a quiet environment
- **"No module named X" error**: Make sure all dependencies are installed with `pip install -r requirements.txt`

## License

[Insert your license information here] 