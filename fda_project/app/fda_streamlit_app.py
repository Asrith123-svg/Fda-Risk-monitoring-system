import streamlit as st
import os
import pickle
import faiss
import re
import json
from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# --- Streamlit Setup ---
st.set_page_config(page_title="FDA Explorer", layout="wide")

# --- Load environment variables ---
load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")

# --- Paths ---
index_path = "C:/Users/chavv/fda_project/data/faiss_index.idx"
texts_path ="C:/Users/chavv/fda_project/data/texts.pkl"
meta_path = "C:/Users/chavv/fda_project/data/metadata.pkl"

# --- Load model and data ---
@st.cache_resource
def load_components():
    index = faiss.read_index(index_path)
    with open(texts_path, "rb") as f:
        texts = pickle.load(f)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, texts, metadata, model

index, texts, metadata, model = load_components()

# --- FAISS Query Function ---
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

# --- Extract JSON from LLM Output ---
def extract_json_from_text(text):
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group(0).replace("\n", " "))
    except:
        return None

# --- Groq: Regulatory Outlook ---
def fda_regulatory_outlook(indication, moa, top_k=10):
    query = f"FDA regulatory updates for {indication} involving {moa}"
    retrieved = query_fda_guidance(query, top_k)

    chunks_text = "\n\n".join([
        f"Title: {r['source_title']}\nChunk: {r['chunk'][:700]}"
        for r in retrieved
    ])

    prompt = f"""
You are an expert in FDA regulatory strategy.

Based on the following texts:
{chunks_text}

Output JSON like this:
{{
  "summary": "...",
  "regulatory_risk_score": 0.2,
  "sources_considered": ["source1", "source2"]
}}
"""
    client = Groq(api_key=groq_key)
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )
    raw = response.choices[0].message.content
    parsed = extract_json_from_text(raw)
    if parsed:
        parsed["sources_considered"] = list({r['source_title'] for r in retrieved})
        return parsed
    return {"summary": "⚠️ Could not parse response", "regulatory_risk_score": 0.5, "sources_considered": []}

# ---------------------- Streamlit UI ----------------------

st.title("🧬 FDA Regulatory Guidance Explorer")

# --- Sidebar Metrics ---
with st.sidebar:
    st.header("📊 FAISS Index Info")
    st.markdown(f"**🔢 Chunks:** {len(texts)}")
    st.markdown(f"**📐 Dim:** {index.d}")
    st.markdown(f"**📚 Documents:** {len(set(m['source_title'] for m in metadata))}")
    vocab = len(set(w for t in texts for w in re.findall(r'\w+', t.lower())))
    st.markdown(f"**🔤 Vocabulary Size:** {vocab:,}")

# --- Section 1: Vector Search ---
st.subheader("1️⃣ Ask Anything from FDA Vector Index")
query = st.text_input("💬 Enter your query (e.g., oncology guidance):")

if query:
    with st.spinner("Searching..."):
        results = query_fda_guidance(query, top_k=5)
    for i, r in enumerate(results, 1):
        st.markdown(f"### 🔹 Result {i}")
        st.markdown(f"**📘 {r['source_title']}**")
        st.markdown(f"[🔗 View PDF]({r['source_link']})")
        st.code(r['chunk'][:1000] + "...", language="text")

# --- Section 2: Groq Regulatory Risk ---
st.markdown("---")
st.subheader("2️⃣ Use Groq for Regulatory Risk Summary")
use_groq = st.checkbox("🔮 Enable Groq Analysis")

if use_groq and groq_key:
    col1, col2 = st.columns(2)
    with col1:
        indication = st.text_input("🎯 Indication (e.g., ovarian cancer)")
    with col2:
        moa = st.text_input("💊 Mechanism of Action (e.g., ADCs)")

    if indication and moa:
        with st.spinner("Querying Groq..."):
            result = fda_regulatory_outlook(indication, moa, top_k=7)

        st.markdown("### 📝 Summary")
        st.write(result.get("summary", "⚠️ Could not parse summary."))

        st.markdown("### 📊 Regulatory Risk Score")
        score = result.get("regulatory_risk_score", 0.5)
        if score <= 0.3:
            st.success(f"✅ Low Risk: {score}")
        elif score <= 0.6:
            st.warning(f"⚠️ Moderate Risk: {score}")
        else:
            st.error(f"🚨 High Risk: {score}")

        st.markdown("### 📚 Sources Considered")
        sources = result.get("sources_considered", [])
        if sources:
            for s in sources:
                st.markdown(f"- {s}")
        else:
            st.info("No sources returned.")
