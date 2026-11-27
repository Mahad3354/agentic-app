import os

def make_generator():
    from google import genai
    from google.genai import types
    key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not key:
        raise RuntimeError('Set GEMINI_API_KEY before running the live API.')
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=20000, retry_options=types.HttpRetryOptions(attempts=1)))
    model = os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')
    def generate(prompt):
        return client.models.generate_content(model=model, contents=prompt).text
    return generate
