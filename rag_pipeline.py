import os
import requests
import pickle
import faiss
from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from app.vector_utils import get_embedding_model

def process_uploaded_pdf(pdf_path: str):
    """Process uploaded PDF and create/update vector store"""
    try:
        # Load PDF
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        
        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        
        # Generate embeddings
        model = get_embedding_model()
        texts = [chunk.page_content for chunk in chunks]
        embeddings = model.encode(texts)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)
        
        # Save index and chunks
        os.makedirs("vector_store", exist_ok=True)
        with open("vector_store/vector_index.pkl", "wb") as f:
            pickle.dump((index, chunks), f)
        
        return len(chunks)
    except Exception as e:
        raise Exception(f"Error processing PDF: {str(e)}")

def query_rag(user_question: str):
    """Query the RAG system"""
    try:
        # Load index and chunks
        with open("vector_store/vector_index.pkl", "rb") as f:
            index, chunks = pickle.load(f)
        
        # Embed query
        model = get_embedding_model()
        query_embedding = model.encode([user_question])
        D, I = index.search(query_embedding, k=3)

        # Retrieve chunks
        retrieved_text = "\n\n".join([chunks[i].page_content for i in I[0]])

        # Prepare prompt
        prompt = f"""
You are a question-answering assistant.
You must answer ONLY using the information provided in the CONTEXT below.
If the answer is not found in the CONTEXT, reply exactly with:
"I cannot find that information in the provided document."
Do NOT use prior knowledge, only the given CONTEXT

{retrieved_text}

Question: {user_question}
Answer:
        """

        # Call OpenRouter
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY not found.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "meta-llama/llama-3.3-70b-instruct",
            "messages": [{"role": "user", "content": prompt.strip()}]
        }

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers, 
            json=payload
        )

        if response.status_code != 200:
            raise Exception(f"API request failed: {response.text}")

        return response.json()["choices"][0]["message"]["content"]
        
    except FileNotFoundError:
        raise Exception("No document has been uploaded yet. Please upload a PDF first.")
    except Exception as e:
        raise Exception(f"Error querying RAG: {str(e)}")