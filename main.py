from dotenv import load_dotenv
from importlib.metadata import version
load_dotenv()

import chromadb

from langchain_google_genai import ChatGoogleGenerativeAI
import langchain_groq
from langchain_groq import ChatGroq

print(dir(langchain_groq))

def main():
    print("Hello from ai-agents!")
    print(f"langchain-core version: {version('langchain_core')}")
    print(f"langgraph version: {version('langgraph')}")

    # llm = ChatGoogleGenerativeAI(
    #     model="gemini-2.5-flash-lite",
    #     temperature=0.7
    # )
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.7
    )
    response = llm.invoke("say 'setup complete!!' in one word")
    print(response)

    print("setup complete")


if __name__ == "__main__":
    main()
