import os
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings 
#=------------------------------------------------------------------------------------------------------------------------------------------------
# for chat models

client = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

# response =client.invoke("what is cern?")
# or 
from langchain_core.messages import SystemMessage, HumanMessage

response = client.invoke([
    SystemMessage(content="You are a friendly and helpful assistant."),
    HumanMessage(content="What is the capital of France?")
])

print("_---------------------------------------------------")
print(response.content)
print("_---------------------------------------------------")
#-------------------------------------------------------------------------------------------------------------------------------------------------------------
# for Embedding models
embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
vector = embeddings.embed_query("what is artificial intelligence?")
print(len(vector))
print(vector[:10])
