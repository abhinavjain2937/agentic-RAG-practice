import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import ( 
    TextLoader,
    WebBaseLoader,
    UnstructuredFileLoader,
    DirectoryLoader,
    PyPDFLoader,
)

# to learn text loader 
def load_text_file():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
                temp_file.write(b"This is a sample text file.\nIt has multiple lines.\n '''models/gemini-2.5-flash-lite''' \n")
                temp_file_path = temp_file.name
    try:
            loader = TextLoader(temp_file_path)
            documents = loader.load()
            for doc in documents:
                    print("Document content : ")
                    print(doc)
                    print(doc.page_content)
    finally:
            os.remove(temp_file_path)  # Clean up the temporary file

def pdf_loader(pdf_path):
        loader = PyPDFLoader(pdf_path)
        doc = loader.load()

        print(f"Loaded {len(doc)} documents of pdf")
        for i ,doc in enumerate(doc):
                print(f"Document {i+1} content preview : {doc.page_content[:10]}")
                print(f'Metadata : {doc.metadata}')




if __name__ == "__main__":
        # load_text_file()
        pdf_loader(r"C:\Users\jain2\OneDrive\Desktop\python github repo\ai agents\documents\cern nots.pdf")