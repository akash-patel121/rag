from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os

# === Load PDF ===
pdf_path = "data/Node.pdf" 
loader = PyMuPDFLoader(pdf_path)
docs = loader.load()

# === Split into Chunks ===
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# === Generate Embeddings ===
model = SentenceTransformer("all-MiniLM-L6-v2")  
texts = [chunk.page_content for chunk in chunks]  
embeddings = model.encode(texts) 

# === Store in FAISS Index ===
dimension = embeddings[0].shape[0] 
index = faiss.IndexFlatL2(dimension) 
index.add(embeddings) 

# === Save index and corresponding chunks ===
os.makedirs("vector_store", exist_ok=True)
with open("vector_store/vector_index.pkl", "wb") as f:
    pickle.dump((index, chunks), f)

print(f"✅ Stored {len(embeddings)} vectors in 'vector_store/vector_index.pkl'")
