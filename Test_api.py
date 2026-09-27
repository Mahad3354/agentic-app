

from google import genai

client = genai.Client(api_key="AQ.Ab8RN6JWAn-iO187z6nEer0RmkyO8mQWaLC93903fUreN9M78w")


chat = client.chats.create(model='gemini-3.5-flash')
response = chat.send_message("Say 'API connection successful!'")

print("\n=== Google AI Response ===")
print(response.text)
print("END")