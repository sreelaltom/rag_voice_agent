import os
import json
import requests
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import tempfile
import base64
import uuid

# RAG components
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document  # For creating documents manually
from langchain.memory import ConversationBufferMemory

# Direct PDF extraction without langchain loaders
import pypdf

# TTS and STT imports
import pyttsx3  # For text-to-speech
import speech_recognition as sr  # For speech recognition

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS

# OpenRouter API Key
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Define conversation memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Define paths
PERSIST_DIR = "./vector_db"

# Initialize embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def extract_text_from_pdf(pdf_path):
    """Extract text directly from PDF using PyPDF2"""
    text = ""
    try:
        with open(pdf_path, "rb") as file:
            pdf_reader = pypdf.PdfReader(file)
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n\n"
        
        # Create metadata including page numbers and source
        metadata = {"source": pdf_path}
        return Document(page_content=text, metadata=metadata)
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return None


def get_vector_db():
    """Load or create vector database"""
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print(f"Loading existing vector store from {PERSIST_DIR}")
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    
    print("Creating new vector store from documents")
    # Load PDF documents from docs directory
    if not os.path.exists("docs"):
        print("Warning: docs directory not found. Creating empty vector store.")
        os.makedirs("docs", exist_ok=True)
        docs = []
    else:
        # Extract text from PDFs directly
        docs = []
        for root, _, files in os.walk("docs"):
            for file in files:
                if file.lower().endswith(".pdf"):
                    pdf_path = os.path.join(root, file)
                    print(f"Loading PDF: {pdf_path}")
                    doc = extract_text_from_pdf(pdf_path)
                    if doc:
                        docs.append(doc)
        
    # Split documents into chunks
    if docs:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.split_documents(docs)
    else:
        splits = []
    
    # Create and persist vector store
    vectordb = Chroma.from_documents(
        documents=splits, embedding=embeddings, persist_directory=PERSIST_DIR
    )
    vectordb.persist()
    print(f"Vector store created and saved to {PERSIST_DIR}")
    return vectordb


# Initialize the vector database
vector_db = get_vector_db()


def text_to_speech(text, output_file="static/response.mp3"):
    """Convert text to speech using pyttsx3"""
    engine = pyttsx3.init()
    
    # Configure voice settings
    voices = engine.getProperty('voices')
    # Try to set a female voice if available
    for voice in voices:
        if 'female' in voice.name.lower():
            engine.setProperty('voice', voice.id)
            break
    
    # Set properties
    engine.setProperty('rate', 150)  # Speed of speech
    engine.setProperty('volume', 1.0)  # Volume (0.0 to 1.0)
    
    # Save to file
    engine.save_to_file(text, output_file)
    engine.runAndWait()
    return output_file


def query_openrouter(user_message, relevant_docs=None):
    """Query OpenRouter API with user message and relevant docs"""
    try:
        # Construct system message with relevant documents if available
        system_message = "You are a helpful, friendly voice assistant."
        
        if relevant_docs:
            system_message += " Here are some relevant documents that might help with the query:\n\n"
            for i, doc in enumerate(relevant_docs):
                system_message += f"Document {i+1}:\n{doc.page_content}\n\n"
        
        # Get conversation history
        chat_history = memory.load_memory_variables({}).get("chat_history", [])
        messages = []
        
        # Add system message
        messages.append({
            "role": "system",
            "content": system_message
        })
        
        # Add chat history (up to 5 most recent exchanges)
        for msg in chat_history[-10:]:
            role = "user" if msg.type == "human" else "assistant"
            messages.append({
                "role": role,
                "content": msg.content
            })
        
        # Add current user message
        messages.append({
            "role": "user",
            "content": user_message
        })
        
        # Make API call to OpenRouter
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "mistralai/mistral-small-3.1-24b-instruct:free",
                "messages": messages,
            },
        )
        
        response_json = response.json()
        if "choices" in response_json and len(response_json["choices"]) > 0:
            assistant_response = response_json["choices"][0]["message"]["content"]
            
            # Save the exchange to memory
            memory.save_context({"input": user_message}, {"output": assistant_response})
            
            return assistant_response
        else:
            print(f"Unexpected response format: {response_json}")
            return "I'm sorry, I couldn't process that request."
            
    except Exception as e:
        print(f"Error querying OpenRouter: {e}")
        return "I'm sorry, there was an error processing your request."


@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')


@app.route('/static/<path:path>')
def serve_static(path):
    """Serve static files"""
    return send_from_directory('static', path)


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    data = request.json
    user_message = data.get('message', '')
    
    # Search in vector database for relevant documents
    results = vector_db.similarity_search(user_message, k=3)
    
    # Get response from OpenRouter with RAG
    assistant_response = query_openrouter(user_message, results)
    
    # Convert response to speech
    audio_file = text_to_speech(assistant_response)
    
    # Return response
    return jsonify({
        'text': assistant_response,
        'audio_url': f"/static/response.mp3?t={uuid.uuid4()}"  # Add UUID to prevent caching
    })


@app.route('/api/transcribe', methods=['POST'])
def transcribe():
    """Handle speech-to-text requests"""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    audio_file = request.files['audio']
    
    # Save the audio to a temporary file
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name
    
    # Perform speech recognition
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)  # Using Google's API
            return jsonify({'text': text})
    except Exception as e:
        print(f"Error in speech recognition: {e}")
        return jsonify({'error': f'Error in speech recognition: {str(e)}'}), 500
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == '__main__':
    # Make sure directories exist
    os.makedirs("static", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    
    print("Starting Voice RAG Chatbot...")
    app.run(debug=True, port=5000) 