# InspectIQ – AI-Powered Product Damage Inspection

InspectIQ is an AI-powered visual product inspection application that uses computer vision and a locally running vision-language model to identify products, analyze visible damage, assess condition and recommend appropriate next steps.

## Features

- **Automatic Product Identification:** Identifies products from uploaded images.
- **Visual Damage Analysis:** Detects and describes visible scratches, cracks, dents, discoloration and other defects.
- **Severity Assessment:** Categorizes visible damage based on its apparent severity.
- **Repair Recommendations:** Suggests whether professional repair or simple DIY action may be appropriate.
- **Safety Guidance:** Provides relevant precautions based on visible damage.
- **Local AI Processing:** Uses Ollama and Qwen2.5-VL 3B without requiring a paid cloud AI API.
- **Interactive Interface:** Provides a Streamlit-based application for uploading images and viewing inspection reports.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | User interface |
| Qwen2.5-VL 3B | Vision-language AI model |
| Ollama | Local AI model execution |
| Pillow | Image processing |

## System Architecture

1. User uploads a product image through the Streamlit interface.
2. The application prepares the image for analysis.
3. The image and inspection prompt are sent to Qwen2.5-VL through Ollama.
4. The AI analyzes the visible product condition and damage.
5. InspectIQ presents a structured inspection report with recommendations and safety guidance.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Ollama
- Sufficient RAM and GPU resources for the selected vision model

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd InspectIQ
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and download the AI model

Install Ollama from https://ollama.com/

Then run:

```bash
ollama pull qwen2.5vl:3b
```

Make sure Ollama is running.

### 5. Launch InspectIQ

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations

- Inspection is based only on visible information in the uploaded image.
- Internal defects, electrical faults, battery health and actual product functionality cannot be verified from an image alone.
- AI-generated assessments may be inaccurate and should not replace professional inspection.
- Model performance depends on image quality, lighting and the visibility of the damaged area.

## Academic Project

Developed as an academic project in Artificial Intelligence and Machine Learning.

**Project:** InspectIQ  
**AI Model:** Qwen2.5-VL 3B  
**Inference Engine:** Ollama  
**Interface:** Streamlit

## Disclaimer

InspectIQ is an AI-assisted visual inspection prototype intended for educational and demonstration purposes. Its recommendations are not a substitute for qualified professional assessment.
