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
    return {"status": "Backend is running", "ai_model": "Gemini 1.5 Flash"}

@app.post("/upload")
async def analyze_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Use the most reliable production model directly
        model = genai.GenerativeModel("gemini-1.5-flash")
        
        print(f"🔄 Processing image with gemini-1.5-flash...")
        response = model.generate_content([SYSTEM_PROMPT, image])
        
        # --- ROBUST JSON CLEANING ---
        raw_text = response.text.strip()
        
        # Remove Markdown code blocks if present
        if raw_text.startswith("```"):
            lines = raw_text.splitlines()
            # Remove first line if it's ``` or ```json
            if lines[0].startswith("```"):
                lines = lines[1:]
            # Remove last line if it's ```
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            clean_text = "\n".join(lines).strip()
        else:
            clean_text = raw_text

        # Final check for escape characters
        if "\\" in clean_text and "\\\\" not in clean_text:
            clean_text = clean_text.replace("\\", "\\\\")

        print(f"✅ SUCCESS: Data parsed")
        return json.loads(clean_text)

    except json.JSONDecodeError as je:
        print(f"❌ JSON Parsing Failed. Raw output: {raw_text}")
        raise HTTPException(status_code=500, detail="AI returned malformed data. Try a clearer image.")
    except Exception as e:
        print(f"❌ CRITICAL ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
 
if __name__ == "__main__":
    import uvicorn
    import os 
    
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
