#!/usr/bin/env python
import os
import sys
import subprocess
import argparse
import time

def check_requirements():
    """Check if all requirements are installed"""
    try:
        import livekit
        import cartesia
        import llama_index
        import dotenv
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def check_env_vars():
    """Check if required environment variables are set"""
    from dotenv import load_dotenv
    load_dotenv()
    
    required_vars = [
        "LIVEKIT_URL", 
        "LIVEKIT_API_KEY", 
        "LIVEKIT_API_SECRET",
        "ASSEMBLYAI_API_KEY",
        "CARTESIA_API_KEY"
    ]
    
    missing = [var for var in required_vars if not os.environ.get(var)]
    
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}")
        print("Please update your .env file with the required values")
        return False
    return True

def start_voice_agent(room_name, mode="dev"):
    """Start the voice agent in the specified room"""
    # Set the LIVEKIT_ROOM environment variable
    os.environ["LIVEKIT_ROOM"] = room_name
    
    print(f"Starting voice agent in room: {room_name} (mode: {mode})")
    print("Press Ctrl+C to stop the agent")
    
    try:
        # Run the voice_agent.py script with the proper command
        if mode == "dev":
            subprocess.run([sys.executable, "voice_agent.py", "dev"], check=True)
        else:
            subprocess.run([sys.executable, "voice_agent.py", "connect", "--room", room_name], check=True)
    except KeyboardInterrupt:
        print("\nStopping voice agent...")
    except subprocess.CalledProcessError as e:
        print(f"Error running voice agent: {e}")

def main():
    parser = argparse.ArgumentParser(description="Run the RAG Voice Agent")
    parser.add_argument("--room", "-r", default=f"voice-agent-{int(time.time())}", 
                        help="LiveKit room name (default: auto-generated)")
    parser.add_argument("--mode", "-m", choices=["dev", "connect"], default="dev",
                        help="Mode to run the agent in (default: dev)")
    args = parser.parse_args()
    
    print("=== RAG Voice Agent Runner ===")
    
    # Perform checks
    if not check_requirements():
        return 1
    
    if not check_env_vars():
        return 1
    
    # Start the voice agent
    start_voice_agent(args.room, args.mode)
    return 0

if __name__ == "__main__":
    sys.exit(main()) 