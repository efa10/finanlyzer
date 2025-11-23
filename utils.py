import os
import io
import re
import base64
import logging
import pandas as pd
import matplotlib.pyplot as plt
import pdfplumber
from PIL import Image
import pytesseract
from vertexai import init as vertex_init
from vertexai.generative_models import GenerativeModel
from dotenv import load_dotenv
import google.api_core.exceptions as gexc

load_dotenv()

# ----- Tesseract Path Configuration (CRITICAL FIX) -----
TESSERACT_PATH = os.getenv("TESSERACT_CMD_PATH")
if TESSERACT_PATH:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
# -----------------------------------------------------

# ----- logging -----
log = logging.getLogger(__name__)
if not log.handlers:
    logging.basicConfig(level=logging.INFO)

# ----- helpers -----
def _vertex_available():
    """
    Ensure required env vars exist and the credentials file is present.
    """
    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not cred_path or not project:
        log.error("Missing GOOGLE_APPLICATION_CREDENTIALS or GOOGLE_CLOUD_PROJECT environment variables.")
        return False
    if not os.path.exists(cred_path):
        log.error(f"Credentials file not found at: {cred_path}")
        return False
    return True

def _safe_response_text(response):
    """
    Convert various SDK response shapes to a plain string.
    """
    try:
        if hasattr(response, "text"):
            return response.text
        if isinstance(response, dict):
            if "content" in response:
                return response["content"]
            if "candidates" in response and response["candidates"]:
                first = response["candidates"][0]
                if isinstance(first, dict) and "content" in first:
                    return first["content"]
                return str(first)
        return str(response)
    except Exception:
        log.exception("Failed to parse Vertex response")
        return str(response)

# ----- Vertex chat -----
def vertex_chat(prompt, context_data=None, model_name=None):
    """
    Ask Vertex AI a question with optional context (like financial data).
    Returns a string and never raises NotFound back to caller.
    """
    if not _vertex_available():
        return "Vertex AI not configured properly: check GOOGLE_APPLICATION_CREDENTIALS and GOOGLE_CLOUD_PROJECT."

    model_name = model_name or os.getenv("VERTEX_MODEL", "gemini-2.5-flash")
    location = os.getenv("VERTEX_LOCATION", "us-central1")
    project = os.getenv("GOOGLE_CLOUD_PROJECT")

    try:
        vertex_init(project=project, location=location)
    except Exception as e:
        log.exception("vertex_init failed")
        return f"Vertex initialization failed: {e}"

    system_prompt = (
        "You are a financial data analysis assistant. "
        "Prioritize answering questions based on the provided financial data context. "
        "If the answer is found in the data, state it directly and concisely. "
        "If the question is about general knowledge or a common concept (like 'what is a financial API'), "
        "and the answer is NOT in the data, use your internal knowledge to answer briefly. "
        "If the specific value requested (e.g., 'What is the Net Profit?') is not found in the data, "
        "say 'Data not available in the report.' No extra commentary."
    )

    if context_data:
        safe_context = context_data if len(context_data) < 38000 else context_data[:38000]
        full_prompt = f"{system_prompt}\n\nContext Data:\n{safe_context}\n\nQuestion:\n{prompt}"
    else:
        full_prompt = f"{system_prompt}\n\nQuestion:\n{prompt}"

    try:
        model = GenerativeModel(model_name)
        response = model.generate_content(full_prompt)
        return _safe_response_text(response)

    except gexc.NotFound:
        log.exception(f"Vertex model '{model_name}' not found.")
        return (
            "Vertex AI model not found (404). Possible causes:\n"
            "- The model id is invalid or retired.\n"
            "- Your project does not have access to that publisher model.\n"
        )

    except Exception as e:
        log.exception("Vertex generate_content failed")
        return f"Vertex API error: {e}"

# ----- KPI extraction -----
def extract_kpis(text):
    kpis = {}
    patterns = {
        "Revenue": r"Revenue[:\s]*([\d,\.]+)",
        "Net Profit": r"Net Profit[:\s]*([\d,\.]+)",
        "Debt Ratio": r"Debt Ratio[:\s]*([\d,\.]+)",
        "EBITDA": r"EBITDA[:\s]*([\d,\.]+)"
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            kpis[key] = match.group(1).replace(",", "") 
    return kpis

# ----- PDF text extraction (with OCR fallback) -----
def extract_text_from_pdf(path):
    text_parts = []
    
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = (page.extract_text() or "").strip()
                
                if not t:
                    log.info(f"Page {page.page_number} is image-based. Starting OCR...")
                    try:
                        pil_img = page.to_image(resolution=200).original 
                        t = pytesseract.image_to_string(pil_img)
                    except Exception:
                        log.exception("OCR on PDF page failed. Check Tesseract installation and TESSERACT_CMD_PATH.")
                        t = ""
                        
                if t:
                    text_parts.append(t)
    
    except Exception as e:
        log.exception(f"Failed to open or process PDF file: {e}")
        return f"Error: Failed to process PDF. Details: {e}"
        
    return "\n\n".join(text_parts)

# ... (rest of utils.py code remains the same above this function) ...

# ----- Visualizations (CORRECTED to iterate and return buffers) -----
def generate_visualizations(df):
    """
    Generates all required visualizations for the top N numeric columns.
    Returns:
        plots_base64 (dict): Plots formatted as base64 strings for HTML display.
        plots_buffers (list): Plots formatted as io.BytesIO buffers for PDF generation.
    """
    plots_base64 = {}
    plots_buffers = []
    
    # Select only numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns
    if len(numeric_cols) == 0:
        return plots_base64, plots_buffers

    # Get the top 3 numeric columns for detailed analysis
    # If 'adsh' is the first, it will be in this list.
    top_n_cols = numeric_cols[:3]
    
    # Helper to save plot to buffer, convert to base64, and reset for PDF list
    def create_plot_buffer(title):
        """Saves current plt figure to a buffer, resets, and returns base64 string."""
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        
        base64_img = base64.b64encode(buf.getvalue()).decode()
        
        # Reset the buffer position and append to the PDF list
        buf.seek(0) 
        plots_buffers.append(buf) 
        
        plt.close() # Close figure to free memory
        return base64_img
        
    # 1. Correlation heatmap (if there are multiple numeric columns)
    if len(numeric_cols) > 1:
        try:
            plt.figure(figsize=(6, 5))
            # Use all numeric columns for the full correlation map
            plt.imshow(df[numeric_cols].corr(), cmap="Blues", interpolation="nearest")
            plt.colorbar(label="Correlation")
            plt.title("Full Correlation Heatmap")
            plots_base64["Full Correlation Heatmap"] = create_plot_buffer("Full Correlation Heatmap")
        except Exception:
            log.exception("Failed to make correlation heatmap")

    # 2. Histograms and Correlation Bar Charts for the top N columns
    for col in top_n_cols:
        
        # --- Histogram (Distribution) ---
        try:
            plt.figure(figsize=(6, 4))
            # Filter out NaN values for the histogram
            data_to_plot = df[col].dropna()
            if not data_to_plot.empty:
                plt.hist(data_to_plot, bins=15)
                plt.title(f"Distribution of {col}")
                plt.xlabel(col)
                plt.ylabel("Frequency")
                plots_base64[f"Distribution of {col}"] = create_plot_buffer(f"Distribution of {col}")
        except Exception:
            log.exception(f"Failed to make histogram for {col}")
            
        # --- Correlation Bar Chart (Correlation with this column) ---
        if len(numeric_cols) > 1:
            try:
                # Calculate correlation with all *other* numeric columns
                corr = df[numeric_cols].corr()[col].drop(col, errors='ignore').sort_values(ascending=False)
                plt.figure(figsize=(6, 4))
                # Plot the top 10 correlations for a cleaner view
                corr.head(10).plot(kind="bar") 
                plt.title(f"Top 10 Correlations with {col}")
                plt.ylabel("Correlation Value")
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                plots_base64[f"Correlation Bar Chart for {col}"] = create_plot_buffer(f"Correlation Bar Chart for {col}")
            except Exception:
                log.exception(f"Failed to make correlation bar chart for {col}")

    # Return the dictionary for HTML and the list for PDF
    return plots_base64, plots_buffers

# ... (rest of utils.py code remains the same below this function) ...

# ----- Document analysis main -----
def analyze_document(path: str) -> dict:
    ext = os.path.splitext(path)[-1].lower()
    # Initialize with plots_buffers to be empty if not CSV
    output = {"summary": "", "kpis": {}, "df_head": None, "text": "", "data_path": os.path.abspath(path), "plots_buffers": []} 

    try:
        if ext in [".csv", ".xlsx", ".xls"]:
            df = pd.read_csv(path) if ext == ".csv" else pd.read_excel(path)
            
            text_data = df.head(100).to_csv(index=False)
            kpis = extract_kpis(text_data)
            
            summary = vertex_chat(f"Analyze and summarize this financial data.", context_data=text_data)
            
            # Call the updated visualization function
            plots_base64, plots_buffers = generate_visualizations(df) 
            
            output.update({
                "kpis": kpis,
                "summary": summary,
                "df_head": df.head(5).to_html(),
                "plots": plots_base64,       # For HTML display
                "plots_buffers": plots_buffers # For PDF generation
            })
            return output

        elif ext == ".pdf":
            # PDF logic remains the same
            text = extract_text_from_pdf(path)
            kpis = extract_kpis(text)
            summary = vertex_chat(f"Summarize this financial document.", context_data=text[:4000])
            
            output.update({
                "kpis": kpis,
                "summary": summary,
                "text": text[:5000]
            })
            return output

        else:
            output["summary"] = "Unsupported file type."
            return output

    except Exception as e:
        log.exception("analyze_document failed")
        output["summary"] = f"Analysis failed: {e}"
        return output