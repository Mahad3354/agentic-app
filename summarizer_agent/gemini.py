import os
from dotenv import load_dotenv


load_dotenv()
def make_generator():
    from google import genai
    from google.genai import types
    key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not key:
        raise RuntimeError('Set GEMINI_API_KEY before running the live API.')
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=20000, retry_options=types.HttpRetryOptions(attempts=1)))
    model = 'gemini-3.5-flash-lite'
    def generate(prompt):
        return client.models.generate_content(model=model, contents=prompt).text
    return generate
