import logging
import os
import time
import asyncio
from dotenv import load_dotenv
from livekit.agents import JobContext, JobProcess, WorkerOptions, cli
from livekit.agents.job import AutoSubscribe
from livekit.agents.llm import (
    ChatContext,
)
from livekit.agents.pipeline import VoicePipelineAgent
from livekit.plugins import cartesia, silero, openai, llama_index

# Load environment variables
load_dotenv()

logger = logging.getLogger("voice-assistant")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Custom LLM implementation using OpenRouter
from livekit.agents.llm import LLM
import requests
import json

class OpenRouterLLM(LLM):
    def __init__(self, api_key=None, model="mistralai/mistral-small-3.1-24b-instruct:free"):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.model = model
        super().__init__()
        
    async def generate(self, ctx):
        messages = []
        
        # Add system message if it exists
        if ctx.messages and ctx.messages[0].role == "system":
            messages.append({
                "role": "system", 
                "content": ctx.messages[0].text
            })
        
        # Add other messages
        for msg in ctx.messages:
            if msg.role != "system":
                messages.append({
                    "role": "user" if msg.role == "user" else "assistant",
                    "content": msg.text
                })
        
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                },
            )
            
            response_json = response.json()
            if "choices" in response_json and len(response_json["choices"]) > 0:
                return response_json["choices"][0]["message"]["content"]
            else:
                logger.error(f"Unexpected response format: {response_json}")
                return "I'm sorry, I couldn't process that request."
        
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I'm sorry, there was an error processing your request."

# Load or create RAG knowledge base from documents
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, DirectoryLoader
import os

# Initialize embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Define paths
PERSIST_DIR = "./chat-engine-storage"

# Load or create vector database
def get_vector_db():
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        logger.info(f"Loading existing vector store from {PERSIST_DIR}")
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    
    logger.info("Creating new vector store from documents")
    # Load PDF documents from docs directory
    if not os.path.exists("docs"):
        logger.warning("docs directory not found. Creating empty vector store.")
        docs = []
    else:
        loader = DirectoryLoader("docs", glob="**/*.pdf", loader_cls=PyPDFLoader)
        docs = loader.load()
        
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = text_splitter.split_documents(docs)
    
    # Create and persist vector store
    vectordb = Chroma.from_documents(
        documents=splits, embedding=embeddings, persist_directory=PERSIST_DIR
    )
    vectordb.persist()
    logger.info(f"Vector store created and saved to {PERSIST_DIR}")
    return vectordb

# Get vector DB
vector_db = get_vector_db()

def prewarm(proc: JobProcess):
    """Preload models to improve startup performance"""
    logger.info("Prewarming voice activity detection model...")
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    """Main entry point for the voice agent"""
    # Create a detailed system prompt for better agent responses
    chat_context = ChatContext().append(
        role="system",
        text=(
            "You are a helpful, friendly voice assistant with access to a knowledge base. "
            "You should respond intelligently to user queries by utilizing relevant information "
            "from your knowledge base when appropriate. "
            "Keep your responses concise and conversational - suitable for speech. "
            "Avoid using symbols, emojis, or formatting that wouldn't work well in speech. "
            "If you don't know the answer, admit it rather than making up information. "
            "Always maintain a helpful, respectful tone."
        ),
    )
    
    # Initialize the OpenRouter LLM
    open_router_llm = OpenRouterLLM()
    
    logger.info(f"Connecting to room {ctx.room.name}")
   
    try:
        await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
        logger.info("Successfully connected to room")
    except Exception as e:
        logger.error(f"Failed to connect to room: {e}")
        return
   
    try:
        participant = await ctx.wait_for_participant()
        logger.info(f"Starting voice assistant for participant {participant.identity}")
    except Exception as e:
        logger.error(f"Error waiting for participant: {e}")
        return
    
    # Use Whisper for speech-to-text (free option)
    try:
        # Initialize Whisper STT through OpenAI plugin
        stt_impl = openai.STT(model="whisper-1")
        logger.info("Using OpenAI Whisper for speech recognition")
    except Exception as e:
        logger.error(f"Failed to initialize Whisper STT: {e}")
        logger.info("Falling back to Silero STT")
        # Fallback to Silero's free STT
        from livekit.plugins.silero import STT
        stt_impl = STT()
    
    # Create and start the voice pipeline agent
    agent = VoicePipelineAgent(
        vad=ctx.proc.userdata["vad"],
        stt=stt_impl,
        llm=open_router_llm,
        tts=cartesia.TTS(
            model="sonic-2",
            voice="794f9389-aac1-45b6-b726-9d9369183238",
        ),
        chat_ctx=chat_context,
    )

    try:
        agent.start(ctx.room, participant)
        logger.info("Voice agent pipeline started successfully")
        
        # Welcome the user
        await agent.say(
            "Hello! I'm your voice assistant. I can answer questions and have a conversation with you. How can I help you today?",
            allow_interruptions=True,
        )
        
        # Keep the agent running - fixed the wait_until_canceled issue
        while True:
            await asyncio.sleep(1)
            
    except asyncio.CancelledError:
        logger.info("Agent task was cancelled")
    except Exception as e:
        logger.error(f"Error in voice agent: {e}")
    finally:
        logger.info("Voice agent session ended")


if __name__ == "__main__":
    print("Starting voice agent with free APIs...")
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        ),
    )