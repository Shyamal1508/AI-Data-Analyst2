# --------------------------------------------------------------
# app.py   (single file – no utils.py needed)
# --------------------------------------------------------------
from flask import Flask, render_template, request, session
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io
from werkzeug.utils import secure_filename
from groq import Groq
from datetime import datetime

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-in-prod")

# -------------------------- Folders --------------------------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)

# ------------------------------------------------------------
def preprocess_and_save(filepath: str):
    """
    Reads a file **from disk** (string path) into a DataFrame.
    Returns (df, cols, df_html, error_message)
    """
    if not os.path.exists(filepath):
        return None, [], "", "File not found on disk."

    try:
        ext = os.path.splitext(filepath)[1].lower()
        print(f"[preprocess] Reading {filepath} (ext={ext})")

        # ----- read -----
        if ext == ".csv":
            df = pd.read_csv(filepath)
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(filepath)
        elif ext == ".json":
            df = pd.read_json(filepath)
        else:
            return None, [], "", "Unsupported file type."

        # ----- sanity checks -----
        if df.empty:
            return None, [], "", "File is empty."
        if df.columns.empty:
            return None, [], "", "No columns to parse from file."

        df.dropna(how="all", inplace=True)          # drop completely empty rows
        cols = df.columns.tolist()
        df_html = df.to_html(classes="table table-auto w-full", index=False)

        return df, cols, df_html, None

    except Exception as e:
        return None, [], "", f"Read error: {str(e)}"


# ------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    # ----- template defaults -----
    message = ""
    df = None
    df_html = ""
    df_preview_html = ""
    result_html = ""
    code_generated = ""
    cols = []

    if "chat_history" not in session:
        session["chat_history"] = []

    # --------------------------------------------------------
    if request.method == "POST":
        uploaded_file = request.files.get("file")
        query = request.form.get("query", "").strip()
        groq_key = os.getenv("GROQ_API_KEY")

        # ------------------- validation -------------------
        if not groq_key:
            message = "GROQ_API_KEY not set in environment."
        elif not uploaded_file or not uploaded_file.filename:
            message = "Please upload a file."
        elif uploaded_file.filename.split(".")[-1].lower() not in ["csv", "xlsx", "xls", "json"]:
            message = "Only CSV / XLSX / JSON allowed."
        else:
            # ------------------- save file -------------------
            filename = secure_filename(uploaded_file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)

            try:
                uploaded_file.save(filepath)
                print(f"[DEBUG] Saved → {filepath}")
            except Exception as e:
                message = f"Save failed: {e}"
                uploaded_file = None

        # ------------------- preprocess -------------------
        if not message and os.path.exists(filepath):
            df, cols, df_html, err = preprocess_and_save(filepath)
            if err:
                message = err
            else:
                df_preview_html = df.head(10).to_html(classes="table", index=False)
                print(f"[DEBUG] Columns: {cols}")

        # ------------------- run query -------------------
        if not message and df is not None and query:
            try:
                prompt = f"""
DataFrame `df` has columns: {cols}
Question: {query}

Return ONLY Python code. Use pandas, numpy, matplotlib, seaborn.
Store final answer in `result`. DO NOT save plots.
"""

                client = Groq(api_key=groq_key)
                resp = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=1024,
                )
                code_generated = resp.choices[0].message.content.strip()

                # ---- clean code block ----
                for prefix in ("```python", "```"):
                    if code_generated.startswith(prefix):
                        code_generated = code_generated[len(prefix):]
                if code_generated.endswith("```"):
                    code_generated = code_generated[:-3]
                code_generated = code_generated.strip()

                # ---- session ----
                session["chat_history"].append({"role": "user", "content": query})
                session["chat_history"].append({"role": "assistant", "content": code_generated})
                session.modified = True

                # ---- exec ----
                local_vars = {
                    "df": df.copy(),
                    "pd": pd,
                    "np": np,
                    "plt": plt,
                    "sns": sns,
                    "io": io,
                }
                plt.clf()
                exec(code_generated, {}, local_vars)

                # ---- result & plot ----
                result = local_vars.get("result")
                plot_path = "static/plot.png"
                plot_url = f"/{plot_path}?v={int(datetime.now().timestamp())}"

                if os.path.exists(plot_path):
                    os.remove(plot_path)

                if result is not None:
                    if isinstance(result, pd.DataFrame):
                        result_html = result.to_html(classes="table", index=False)
                    else:
                        result_html = f"<pre>{result}</pre>"

                if plt.gcf().get_axes():
                    plt.tight_layout()
                    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
                    plt.close()
                    result_html += f'<br><img src="{plot_url}" class="plot-img" alt="plot">'

            except Exception as e:
                import traceback
                message = f"Execution error: {e}"
                print(traceback.format_exc())

        # ----- no query but file uploaded -----
        elif not message and uploaded_file and not query:
            message = "File uploaded – ask a question!"

    # --------------------------------------------------------
    return render_template(
        "index.html",
        message=message,
        df_html=df_html,
        df_preview_html=df_preview_html,
        code_generated=code_generated,
        result_html=result_html,
        chat_history=session.get("chat_history", []),
    )


# ------------------------------------------------------------
@app.route("/search", methods=["GET", "POST"])
def search_route():
    if request.method == "POST":
        q = request.form.get("question")
        key = request.form.get("api_key")
        if not key or not q:
            return render_template("search.html", message="Missing input")
        try:
            from searche import search
            resp = search(q, key)
            return render_template("search.html", response=resp)
        except Exception as e:
            return render_template("search.html", message=str(e))
    return render_template("search.html")


# ------------------------------------------------------------
if __name__ == "__main__":
 
    app.run(debug=True)