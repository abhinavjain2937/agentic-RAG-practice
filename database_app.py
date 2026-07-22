import chromadb
'''
chroma_client = chromadb.Client()

collection_name = 'test_collection'

collection = chroma_client.get_or_create_collection(collection_name)

documents = [
    {'id': 'doc1','text': 'hellow world!'},
    {'id':'doc2', 'text': 'how are you today?'},
    {'id':'doc3',"text":"Goodbye , see you again"},
]

for doc in documents:
    collection.upsert(ids = [doc['id']],documents = [doc['text']])

# define query
query = "hellow world!"

results= collection.query(
    query_texts=[query],
    n_results= 1,
)
print(results)'''

# similarity  score
import tempfile
import chromadb

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

sample_docs = [
    Document(
        page_content="LangChain is an open-source framework for building LLM applications.",
        metadata={"source": "doc1"}
    ),
    Document(
        page_content="ChromaDB is a vector database used for storing embeddings.",
        metadata={"source": "doc2"}
    ),
    Document(
        page_content="RAG stands for Retrieval Augmented Generation.",
        metadata={"source": "doc3"}
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors.",
        metadata={"source": "doc4"}
    ),
]


# basic of chromadb setup
def chroma_basic():
    with tempfile.TemporaryDirectory()as tempdir:
        vector_store = Chroma.from_documents(
            documents = sample_docs ,embedding = embeddings,persist_directory = "./chroma_db"
        )
        print(f"vector store created{vector_store._collection.count()} documents and {vector_store._collection.count()} embeddings  ")

        # perform similarity search 
        query = 'what is Langchain?'
        results = vector_store.similarity_search(query, k= 2)
        print("-"*75)

        print("___________________________________________________________________________")
        print(f"\n\n Top 2 results for query '{query}' : ")
        for i , doc in enumerate(results):
            print(f"Result {i+1}:{doc.page_content} (source:{doc.metadata['source']})")
        

# process of similarity search
def Similarity_search_with_score():
      vector_store = Chroma.from_documents(
           documents = sample_docs, 
           embedding = embeddings, 
           persist_directory = "./chroma_db"
      )

      query = "explain me RAG?"
      results_with_scores = vector_store.similarity_search_with_score(query,k=2)
      
      print(f"\n\n Top 2 results for query '{query}' with similarity scores: ")
      for i  , (doc,score) in enumerate(results_with_scores):
          print(f"result{i+1}: {doc.page_content} (source:{doc.metadata['source']} , Score: {score:.4f})")

# metadata filtering
def metadata_filtering():
    vector_store = Chroma.from_documents(
        documents = sample_docs,
        embedding = embeddings,
        persist_directory = "./chroma_db"
    )
    query = "what is embedings?"
    # without metadata filterring 
    results_wiyhout_metadata_filtering = vector_store.similarity_search(query,k=3)

    for i , doc in enumerate (results_wiyhout_metadata_filtering):
        print(f" Result {i+1}: {doc.page_content} (source: {doc.metadata['source']})")

    # filtering with metaadata
    filter_criteria = {"topic":"database"}
    filtered_results = vector_store.similarity_search(query,k = 3,filter=filter_criteria)

    print(f"\n TOP 3 results for query '{query}' with metadata filtering: ")
    for i,doc in enumerate (filtered_results):
        print(f"Result {i+1}: {doc.page_content} (source: {doc.metadata['source']})")





if __name__ == "__main__":
    #chroma_basic()
    #Similarity_search_with_score()
    metadata_filtering()