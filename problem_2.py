"""Embedding mismatch problem in semantic chunnking """
from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
from dotenv import load_dotenv
load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

def basic_embeddings():
    text = "what is machine learning ?"
    single_embedding = embeddings.embed_query(text)
    print(f"Vector dimeentionss: {len(single_embedding)}")
    print(f"Frist 5 values: {single_embedding[:5]}")
    print(f" vector norm:{np.linalg.norm(single_embedding):.4f} ")

#creating batchinngs
def batch_embeddings():
    text = ["what is your name ?",
            "what is name of pm ?",
            "who is responsibal for paper leaks ? "]
    batch_embeddings = embeddings.embed_documents(texts=text)
    for i ,emb in enumerate (batch_embeddings):
        print(f"Text{i+1} - Vector Dimentions :{len(emb)}")
        print(f"Text{i+1} - Frist 5 values :{emb[:5]}")
        print(f"Text{i+1} - Vector norm :{np.linalg.norm(emb):.4f}")

def similarity_searcch():
    # Documents
    docs = [
    "Machine learning enables computers to learn patterns from data.",
    "Deep learning uses neural networks with multiple hidden layers.",
    "Artificial intelligence is the broader field that includes machine learning.",
    "Python is one of the most popular programming languages for AI development.",
    "LangChain helps developers build applications powered by large language models.",
    "Retrieval-Augmented Generation combines vector search with language models.",
    "Vector databases store embeddings for efficient similarity search.",
    "Embeddings convert text into numerical vectors that capture semantic meaning.",
    "Transformers are the foundation of modern large language models like GPT and Gemini.",
    "Chunking divides large documents into smaller pieces before generating embeddings."
     ]
    
    query = "what programming language exist?"
    doc_vector = embeddings.embed_documents(docs)

    query_vector = embeddings.embed_documents(query)

    def cosine_similarity(vec1,vec2):
        return np.dot(vec1,vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))
    
    similarities = [cosine_similarity(query_vector,doc_vec) for doc_vec in doc_vector]
    #rank documents
    ranked_docs = sorted(zip(docs,similarities),key = lambda x:x[1], reverse = True)

    print(f"Query:{query}\n")
    print("ranked by similarity")
    for doc ,score in ranked_docs:
        print(f"{score:.4f}:{doc}")
   
                                  

if __name__ == "__main__":
    basic_embeddings()
    print("_____________________")
    batch_embeddings()
    print("_______________________________________")
    similarity_searcch()