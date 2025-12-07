import cv2
import time
import os
from google.genai import types
from google import genai
from dotenv import dotenv_values


config = dotenv_values(".env")

# --- CONFIGURATION ---
API_KEY = config.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)

# INTELLIGENCE: GEMINI 1.5 FLASH

def analyze_frame(frame):
    """
    Encodes the frame and asks Gemini to describe the safety situation.
    """
    # Encode frame to JPEG for API
    _, buffer = cv2.imencode('.jpg', frame)
    
    prompt = """
    You are a responsible caregiver assistant. Analyze this image of a room.
    1. Is the person safe?
    2. Are there any immediate hazards (fire, spill, fall)?
    3. Output your response in a strict format: STATUS: [SAFE/UNSAFE] | REASON: [Detail]
    """
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=buffer.tobytes(), mime_type="image/jpeg"),
                prompt
            ]
        )
        return response.text
    except Exception as e:
        print(f"AI Error: {e}")
        return None



frame = cv2.imread("test_images/stock.jpg")
result = analyze_frame(frame)
print("Gemini Analysis Result:")
print(result)