import os
from dotenv import load_dotenv

def load_config():
    """Load and validate environment configurations."""
    load_dotenv()
    
    # Fetch API keys
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    
    # We still allow Gemini for embeddings if needed, but OpenAI is now primary for chat
    if not gemini_key and not openai_key:
        raise ValueError("Neither GEMINI_API_KEY nor OPENAI_API_KEY is properly set in the .env file.")
    
    return {
        "gemini_api_key": gemini_key,
        "openai_api_key": openai_key
    }

