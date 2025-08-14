import os
import pickle
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

#ignore warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Load environment variables
load_dotenv()

# Load the sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def ask_question(query: str):
    # === Load FAISS index and chunks ===
    with open("vector_store/vector_index.pkl", "rb") as f:
        index, chunks = pickle.load(f)

    # === Embed the query ===
    query_embedding = model.encode([query])
    D, I = index.search(query_embedding, k=3)  # Get top 3 similar chunks

    # === Retrieve the top chunks ===
    retrieved_chunks = "\n\n".join([chunks[i].page_content for i in I[0]])

    # === Construct the final prompt ===
    final_prompt = f"""
Use the following context to answer the question:

{retrieved_chunks}

Question: {query}
Answer:
    """

    # === Call OpenRouter API ===
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in environment variables.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "mistralai/mistral-7b-instruct",
        "messages": [
            {"role": "user", "content": final_prompt.strip()}
        ]
    }

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload
    )

    # === Extract and print the answer ===
    try:
        answer = response.json()["choices"][0]["message"]["content"]
        print("Answer:\n", answer)
    except Exception as e:
        print("❌ Error while fetching answer:")
        print(response.json())

# Example usage
if __name__ == "__main__":
    user_question = input("Ask a question: ")
    ask_question(user_question)
