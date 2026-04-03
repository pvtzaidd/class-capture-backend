import os
import json
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image
import io

# 1. Load the Secure API Key
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("No API Key found! Did you create the .env file?")

# 2. Configure Gemini AI
genai.configure(api_key=API_KEY)

# 3. Initialize the App
app = FastAPI()

# Allow your React Frontend to talk to this Backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- THE AI PROMPT ---
SYSTEM_PROMPT = """
You are an expert AI tutor. Analyze the provided image of study notes.
Extract the key concepts and return a JSON object with exactly two fields:

1. "summary": A concise, bullet-point summary of the content (use emojis for bullet points).
2. "quiz": An array of 3 multiple-choice questions based on the content.

The JSON format must be strictly:
{
  "summary": "String with bullet points...",
  "quiz": [
    {
      "question": "Question text?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "The correct option text"
    }
  ]
}
IMPORTANT: Return ONLY raw JSON. Do not use Markdown formatting like ```json.
"""

@app.get("/")
def home():
    return {"status": "Backend is running", "active": True}

@app.post("/upload")
async def analyze_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # --- SMART MODEL DISCOVERY ---
        print("🔍 Scanning for available models...")
        available_models = []
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    name = m.name.replace("models/", "")
                    available_models.append(name)
            
            # Prioritize 'flash' models for speed, then 'pro'
            available_models.sort(key=lambda x: "flash" not in x)
        except Exception as e:
            print(f"⚠️ Listing failed, using defaults: {e}")
            available_models = ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-pro-latest"]

        print(f"📋 Trying these models: {available_models[:5]}")

        last_error = None
        for model_name in available_models:
            # Skip preview-tts or specialized models that might fail image input
            if "tts" in model_name or "embed" in model_name:
                continue

            print(f"🔄 Attempting with: {model_name}...")
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content([SYSTEM_PROMPT, image])
                
                # Cleanup Response
                raw_text = response.text.strip()
                if "```json" in raw_text:
                    clean_text = raw_text.split("```json")[1].split("```")[0].strip()
                elif "```" in raw_text:
                    clean_text = raw_text.split("```")[1].split("```")[0].strip()
                else:
                    clean_text = raw_text

                print(f"✅ SUCCESS using: {model_name}")
                return json.loads(clean_text)

            except Exception as e:
                print(f"⚠️ Model {model_name} failed: {str(e)}")
                last_error = e
                continue

        raise HTTPException(status_code=500, detail=f"All models failed. Last error: {str(last_error)}")

    except Exception as e:
        print(f"❌ CRITICAL ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
