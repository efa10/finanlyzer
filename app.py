import os
import io
import pandas as pd
from flask import Flask, render_template, request, send_file, jsonify, session
from fpdf import FPDF
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dotenv import load_dotenv
# Ensure the import structure matches the new logic
from utils import analyze_document, generate_visualizations, vertex_chat, extract_text_from_pdf

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "defaultsecret")


# -------------------- HOME --------------------
@app.route("/")
def home():
    return render_template("home.html", current_page="home")


# -------------------- UPLOAD (UPDATED) --------------------
@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Handles file upload (CSV or PDF) and passes all data to the summary template."""
    if request.method == "POST":
        # ... (File upload and validation logic remains the same) ...
        if "file" not in request.files:
            return render_template("upload.html", error="No file part in the request.", current_page="upload")
            
        file = request.files["file"]
        if file.filename == "":
            return render_template("upload.html", error="No selected file.", current_page="upload")
        
        allowed_extensions = {".csv", ".pdf"}
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in allowed_extensions:
            return render_template("upload.html", error=f"Unsupported file type: {ext}", current_page="upload")

        os.makedirs("uploads", exist_ok=True)
        safe_filename = os.path.basename(file.filename)
        path = os.path.join("uploads", safe_filename)
        file.save(path)

        session["data_path"] = path

        # Call the unified analysis function
        analysis = analyze_document(path)
        
        # Prepare the summary for display as a list of points in HTML
        if analysis.get('summary'):
            summary_text = analysis['summary'].replace('\n* ', '\n').replace('\n- ', '\n').strip()
            analysis['summary_points'] = [p.strip() for p in summary_text.split('\n') if p.strip()]
        else:
             analysis['summary_points'] = ["AI summary is currently unavailable or empty."]

        # The plots key now comes directly from analyze_document (plots_base64)
        plots = analysis.get("plots", {}) 

        return render_template("summary.html", analysis=analysis, plots=plots, current_page="summary")
    
    return render_template("upload.html", current_page="upload")


# -------------------- QA PAGE --------------------
@app.route("/qa", methods=["GET"])
def qa():
    """Renders the Q&A chatbot page."""
    if not session.get("data_path"):
        return render_template("qa.html", error="Please upload a document first.", current_page="qa")
    return render_template("qa.html", current_page="qa")


# -------------------- QA ASK ENDPOINT --------------------
@app.route("/ask", methods=["POST"])
def ask():
    # ... (QA logic remains the same) ...
    question = request.form.get("question", "").strip()
    if not question:
        return jsonify({"response": "Please enter a question."})

    df_path = session.get("data_path")
    context_data = ""

    if df_path and os.path.exists(df_path):
        if df_path.endswith(".csv"):
            try:
                df = pd.read_csv(df_path)
                context_data = df.head(100).to_csv(index=False)
            except Exception as e:
                print(f"Error reading CSV for context: {e}")
                context_data = "Error: Could not load CSV data for context."
        elif df_path.endswith(".pdf"):
            context_data = extract_text_from_pdf(df_path)

    answer = vertex_chat(question, context_data)
    return jsonify({"response": answer})


# -------------------- PDF GENERATION (UPDATED to use plots_buffers) --------------------
@app.route("/generate-pdf", methods=["POST"])
def generate_pdf():
    """Generates a PDF report containing the summary and embedded charts from session/analysis."""
    summary = request.form.get("summary", "No summary available.")
    df_path = session.get("data_path") 

    if not df_path or not os.path.exists(df_path):
        return "Data not found or session expired. Please re-upload the file.", 400

    tmp_paths_to_clean = set() 
    
    # Re-run analysis to get the plots_buffers from the stored file
    try:
        analysis_for_pdf = analyze_document(df_path)
        plots_buffers = analysis_for_pdf.get("plots_buffers", [])
    except Exception as e:
        print(f"DEBUG: Failed to re-analyze document for PDF buffers: {e}")
        plots_buffers = []
        summary += "\n\n--- NOTE ---\nFailed to retrieve charts for the PDF report."


    # --- Build the PDF ---
    pdf = FPDF()
    pdf.add_page()
    
    try:
        pdf.set_font("Arial", "B", 16)
    except Exception:
        pdf.set_font("Helvetica", "B", 16) 

    pdf.cell(0, 10, "Financial Summary Report", ln=True, align="C")
    pdf.ln(10)

    # Prepare summary for FPDF
    if isinstance(summary, (bytes, bytearray)):
        summary = summary.decode("utf-8", errors="replace")
    summary = summary.encode("latin-1", "replace").decode("latin-1") 

    try:
        try:
            pdf.set_font("Arial", "", 12)
        except Exception:
            pdf.set_font("Helvetica", "", 12) 
        pdf.multi_cell(0, 10, summary)
    except Exception as e:
        print("DEBUG: pdf.multi_cell failed:", e)
        pdf.multi_cell(0, 10, summary.encode("latin-1", "replace").decode("latin-1"))

    # Add ALL charts from the buffers list
    for i, buf in enumerate(plots_buffers):
        # The buffer contains the PNG image data
        tmp_path = f"static/tmp_plot_{i}_{os.getpid()}.png" 
        os.makedirs("static", exist_ok=True) 
        tmp_paths_to_clean.add(tmp_path)
        
        try:
            with open(tmp_path, "wb") as f:
                f.write(buf.getvalue())
            
            pdf.add_page()
            try:
                # Add the temporary PNG file to the PDF
                pdf.image(tmp_path, x=10, w=180)
            except Exception as e:
                print(f"DEBUG: failed to add image {tmp_path} to PDF:", e)

        except Exception as e:
            print("DEBUG: failed handling plot buffer:", e)

    # Final cleanup of all temporary files
    for path in tmp_paths_to_clean:
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception as e:
                print(f"DEBUG: failed to remove temporary file {path}:", e)

    # Convert PDF object to bytes for sending
    out = pdf.output(dest='S')
    pdf_bytes = bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode('latin-1', errors='replace')

    pdf_output = io.BytesIO(pdf_bytes)
    pdf_output.seek(0)

    return send_file(pdf_output, as_attachment=True, download_name="summary_report.pdf")


# -------------------- MAIN --------------------
if __name__ == "__main__":
    app.run(debug=True)