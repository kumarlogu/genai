from flask import Flask, render_template, request
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)

genai.configure(api_key=os.getenv("GOOGLE_AP_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

df = pd.read_csv("qa_data.csv")

context_text = ""
for _, row in df.iterrows():
    context_text += f"Q: {row['question']}\nA: {row['answer']}\n\n"

def ask_gemini(query):
    prompt = f"""
You are a Q&A assistant.

Answer only using the context below.
If the answer is not present, say: NO relevant Q&A found.

Context:
{context_text}

Question: {query}
"""
    return model.generate_content(prompt).text.strip()

@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    if request.method == "POST":
        query = request.form.get("query")
        answer = ask_gemini(query)

    return render_template("index.html", answer=answer)

if __name__ == "__main__":
    app.run(debug=True)
