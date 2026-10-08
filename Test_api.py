import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

env_path = Path(__file__).parent / ".env"
print("Looking for:", env_path)
print("File exists:", env_path.exists())

load_dotenv(env_path)
key = os.getenv("GEMINI_API_KEY")
print("Key loaded:", bool(key))

if not key:
    raise SystemExit("Stopping: no key found. Fix the .env file first.")

client = genai.Client(api_key=key)
chat = client.chats.create(model="gemini-2.5-flash")
response = chat.send_message("Say 'API connection successful!'")
print(response.text)