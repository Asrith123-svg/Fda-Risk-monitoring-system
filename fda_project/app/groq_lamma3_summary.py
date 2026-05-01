
import os
import requests
import tempfile
import pdfplumber
import pickle
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq

# --- Load environment key (safe fallback)
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "your_fallback_key")
client = Groq(api_key=os.environ["GROQ_API_KEY"])

# --- File paths (adjust to your structure)
index_path = "../data/faiss_index.idx"
texts_path = "../data/texts.pkl"
meta_path = "../data/metadata.pkl"

# --- Load model and components
def load_components():
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"❌ FAISS index not found at: {index_path}")
    if not os.path.exists(texts_path) or not os.path.exists(meta_path):
        raise FileNotFoundError("❌ Required pickle files missing.")

    index = faiss.read_index(index_path)
    with open(texts_path, "rb") as f:
        texts = pickle.load(f)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, texts, metadata, model

index, texts, metadata, model = load_components()

# --- Query the FAISS index
def query_fda_guidance(query, top_k=5):
    query_embedding = model.encode([query])
    scores, indices = index.search(query_embedding, top_k)

    results = []
    for idx in indices[0]:
        if idx < len(texts):
            results.append({
                "chunk": texts[idx],
                "source_title": metadata[idx]["source_title"],
                "source_link": metadata[idx]["source_link"]
            })
    return results

# --- Extract text from PDF URL
def extract_text_from_pdf_url(url, max_pages=15):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.fda.gov"
        }
        response = requests.get(url, headers=headers, stream=True, timeout=15)

        if response.status_code != 200:
            print(f"❌ Failed to fetch URL: {url} (status code: {response.status_code})")
            return None

        content_type = response.headers.get("Content-Type", "").lower()
        if "pdf" not in content_type and "octet-stream" not in content_type:
            print(f"⚠️ Suspicious content-type ({content_type}) — proceeding anyway.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            for chunk in response.iter_content(chunk_size=8192):
                tmp.write(chunk)
            tmp.flush()

        full_text = ""
        with pdfplumber.open(tmp.name) as pdf:
            for i, page in enumerate(pdf.pages):
                if i >= max_pages:
                    break
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"

        return full_text.strip()

    except Exception as e:
        print(f"❌ Error reading PDF: {e}")
        return None

# --- Summarize with Groq
def summarize_single_pdf_text(pdf_text, title="FDA guidance document"):
    prompt = f"""
You are an FDA regulatory analyst. Summarize the following guidance document titled '{title}'.

Focus on:
- Trial design and approval expectations
- Safety requirements and clinical endpoints
- Special considerations (e.g., fast-track, UDI, labeling)
- Real-world impact

Respond in bullet points only.

Document content:
{pdf_text[:12000]}
"""
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {"role": "system", "content": "You are a helpful regulatory expert."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.4
    )
    return response.choices[0].message.content.strip()

# --- Example queries
queries = [
    "FDA guidance for oncology drugs",
    # Add more queries if needed
]

for query in queries:
    print(f"\n\n🧠 Query: {query}")
    results = query_fda_guidance(query, top_k=2)

    for i, r in enumerate(results, 1):
        print(f"\n🔹 Result #{i}")
        print(f"📘 Title: {r['source_title']}")
        print(f"🔗 Link: {r['source_link']}")

        # Step 1: Download + extract PDF
        pdf_text = extract_text_from_pdf_url(r['source_link'], max_pages=10)
        if not pdf_text:
            print("❌ Failed to read PDF.\n")
            continue

        # Step 2: Summarize using Groq
        summary = summarize_single_pdf_text(pdf_text, title=r['source_title'])

        # Step 3: Display
        print("\n📄 Detailed Summary")
        print("──────────────────────────")
        print(summary)
        print("—" * 80)
