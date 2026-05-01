# migrate_faiss_to_astra.py

import pickle
import faiss
import numpy as np
from astrapy import DataAPIClient
from astrapy.db import VectorIndexingType
from sentence_transformers import SentenceTransformer

# --- Astra DB setup ---
ASTRA_DB_API_ENDPOINT = "https://727b3ed4-ec62-464d-b05c-dd101b15541c-us-east-2.apps.astra.datastax.com"
ASTRA_DB_API_TOKEN = "AstraCS:pRQShcEEIACKMeOGbXpcrWBR:647fe5496b2a5d9c10fc0226df5be9f237e130581200225b85dd3e7d34df5fc2"
COLLECTION_NAME = "fda_guidance_chunks"

# --- Load FAISS index and metadata ---
index = faiss.read_index("../data/faiss_index.idx")
with open("../data/texts.pkl", "rb") as f:
    texts = pickle.load(f)
with open("../data/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

# --- Load embedding model ---
model = SentenceTransformer("all-MiniLM-L6-v2")
EMBED_DIM = 384  # For all-MiniLM-L6-v2

# --- Connect to Astra DB ---
client = DataAPIClient(ASTRA_DB_API_TOKEN)
db = client.get_database_by_api_endpoint(ASTRA_DB_API_ENDPOINT)

# --- Create collection if not exists ---
existing_collections = db.list_collection_names()

if COLLECTION_NAME not in existing_collections:
    print(f"📁 Creating collection: {COLLECTION_NAME}")
    db.create_collection(
        name=COLLECTION_NAME,
        dimension=EMBED_DIM,
        metric=VectorIndexingType.COSINE
    )
else:
    print(f"✅ Collection already exists: {COLLECTION_NAME}")

# --- Access the collection ---
collection = db[COLLECTION_NAME]

# --- Insert documents ---
print(f"\n🔼 Uploading {len(texts)} chunks to Astra DB...\n")

for i in range(len(texts)):
    doc = {
        "_id": f"chunk_{i}",
        "text": texts[i],
        "metadata": metadata[i],
        "$vector": model.encode(texts[i]).tolist()
    }
    try:
        collection.insert_one(doc)
    except Exception as e:
        print(f"❌ Failed to insert chunk {i}: {e}")

print("\n✅ Migration to Astra DB completed.")
