
import io
import json
import re

import ollama
from PIL import Image, ImageOps


MODEL_NAME = "qwen2.5vl:3b"

client = ollama.Client(
    host="http://localhost:11434",
    timeout=300
)


INSPECTION_PROMPT = """
You are InspectIQ, an AI-powered visual product inspection assistant.

Examine the uploaded image carefully.

Your tasks:
1. Identify the product and its visible components.
2. Describe visible damage, defects, scratches, cracks, dents,
   discoloration, deformation or other abnormalities.
3. Assess the visible condition and damage severity.
4. Recommend sensible next steps.
5. Explain whether the issue may be suitable for DIY repair
   or requires a professional.
6. Include relevant safety precautions.

IMPORTANT RULES:
- Only report damage that is actually visible.
- Never invent defects or claim certainty when evidence is unclear.
- Do not claim to detect internal damage, electrical faults,
  battery health or functionality from an image alone.
- If no damage is visible, say so.
- If the image is unclear, explain the limitation.
- For swollen or damaged batteries, advise stopping use and
  charging and seeking professional handling.
- Never give dangerous electrical repair instructions.
- Be practical, honest and specific.

Return ONLY valid JSON in this exact structure:

{
  "product": "Identified product",
  "condition": "Overall visible condition",
  "damage": "Description of visible damage or no visible damage",
  "severity": "None / Low / Moderate / High / Critical / Uncertain",
  "recommendation": "Recommended next steps",
  "repair_type": "DIY / Professional / No repair needed / Uncertain",
  "repair_reason": "Why this repair approach is appropriate",
  "safety": "Relevant safety precautions",
  "limitations": "What cannot be determined from this image"
}
"""


def prepare_image(image):
    """Convert uploaded image into optimized JPEG bytes."""

    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))

    if not isinstance(image, Image.Image):
        raise TypeError("Image must be uploaded as bytes or a PIL image.")

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # Resize very large images to reduce processing time.
    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)

    return buffer.getvalue()


def analyze_product_image(image):
    """
    Analyze any uploaded product image using local Qwen vision AI.

    Returns a structured report compatible with app.py.
    """

    image_bytes = prepare_image(image)

    response = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": INSPECTION_PROMPT,
                "images": [image_bytes]
            }
        ],
        options={
            "temperature": 0.1
        }
    )

    response_text = response.message.content.strip()

    if not response_text:
        raise RuntimeError("The AI model returned an empty response.")

    # Remove Markdown code fences if the model adds them.
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response_text,
        flags=re.IGNORECASE
    ).strip()

    try:
        report = json.loads(cleaned)

        if not isinstance(report, dict):
            raise ValueError("AI response is not a JSON object.")

        required_fields = [
            "product",
            "condition",
            "damage",
            "severity",
            "recommendation",
            "repair_type",
            "repair_reason",
            "safety",
            "limitations"
        ]

        for field in required_fields:
            report.setdefault(field, "Not determined.")

        report["structured"] = True

        return report

    except (json.JSONDecodeError, ValueError):
        return {
            "structured": False,
            "raw_report": response_text
        }
