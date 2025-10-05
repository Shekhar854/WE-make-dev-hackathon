from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from cerebras.cloud.sdk import Cerebras
from langdetect import detect
import os
from dotenv import load_dotenv
import json
import time

load_dotenv()
app = FastAPI()

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Cerebras
client = Cerebras(api_key=os.getenv("CEREBRAS_API_KEY"))

# Simple sentiment analysis
def analyze_sentiment(text):
    negative_words = ['angry', 'frustrated', 'terrible', 'worst', 'hate', 'disappointed']
    return "negative" if any(word in text.lower() for word in negative_words) else "neutral"

# Language-aware system prompts
SYSTEM_PROMPTS = {
    "en": "You are a helpful customer support agent. Be empathetic, professional, and solve problems quickly.",
    "es": "Eres un agente de soporte al cliente. Sé empático, profesional y resuelve problemas rápidamente.",
    "fr": "Vous êtes un agent de support client. Soyez empathique, professionnel et résolvez les problèmes rapidement.",
    "de": "Sie sind ein Kundendienstmitarbeiter. Seien Sie einfühlsam, professionell und lösen Sie Probleme schnell.",
}

@app.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    conversation_history = []
    
    while True:
        try:
            data = await websocket.receive_text()
            message = json.loads(data)
            user_message = message.get("message", "")
            
            # Track start time
            start_time = time.time()
            
            # Detect language
            detected_lang = detect(user_message)
            lang_code = detected_lang if detected_lang in SYSTEM_PROMPTS else "en"
            
            # Analyze sentiment
            sentiment = analyze_sentiment(user_message)
            
            # Build conversation
            conversation_history.append({"role": "user", "content": user_message})
            
            # Get response from Cerebras
            response = client.chat.completions.create(
                model="llama3.1-8b",  # Fast model
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS[lang_code]},
                    *conversation_history
                ],
                max_tokens=200,
                temperature=0.7
            )
            
            ai_response = response.choices[0].message.content
            response_time = (time.time() - start_time) * 1000  # Convert to ms
            
            conversation_history.append({"role": "assistant", "content": ai_response})
            
            # Send response with metadata
            await websocket.send_json({
                "response": ai_response,
                "language": lang_code,
                "sentiment": sentiment,
                "response_time_ms": round(response_time, 2),
                "timestamp": time.time()
            })
            
        except Exception as e:
            await websocket.send_json({"error": str(e)})
            break

@app.get("/")
async def root():
    return {"status": "Customer Support AI Running"}

# Run with: uvicorn main:app --reload --port 8000