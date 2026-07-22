""" problem 1 : Bad chaunking 
now solve this issue using document loader"""
# for loading document from  files
from langchain_community.document_loaders import TextLoader


from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    Language

)
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

SAMPLE_TEXT = """
# Artificial Intelligence

Artificial Intelligence (AI) is the field of computer science that focuses on building systems capable of performing tasks that normally require human intelligence. These tasks include reasoning, learning, perception, planning, and language understanding.

AI has become one of the fastest-growing areas of technology due to advances in computing power, large datasets, and deep learning algorithms.

---

# Machine Learning

Machine Learning (ML) is a subset of AI where systems learn patterns from data instead of being explicitly programmed.

## Types of Machine Learning

### Supervised Learning

Supervised learning uses labeled datasets.

Examples:
- House price prediction
- Spam email detection
- Image classification

Popular algorithms:
- Linear Regression
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

---

### Unsupervised Learning

Unsupervised learning works with unlabeled data.

Applications include:

- Customer Segmentation
- Clustering
- Anomaly Detection
- Dimensionality Reduction

Algorithms:

- K-Means
- DBSCAN
- PCA
- Autoencoders

---

### Reinforcement Learning

Reinforcement Learning trains an agent using rewards and penalties.

Applications:

- Robotics
- Self-driving Cars
- Game AI
- Recommendation Systems

Popular Algorithms:

- DQN
- PPO
- A3C
- SAC

---

# Deep Learning

Deep Learning uses neural networks with multiple hidden layers.

Popular architectures include:

| Model | Purpose |
|--------|----------|
| CNN | Image Classification |
| RNN | Sequence Modeling |
| LSTM | Time Series |
| Transformer | NLP |
| ViT | Computer Vision |

---

## Activation Functions

Common activation functions include:

- ReLU
- Sigmoid
- Tanh
- GELU
- Softmax

Each function introduces non-linearity into the network.

---

## Loss Functions

Popular loss functions:

- Mean Squared Error
- Cross Entropy Loss
- Hinge Loss
- Binary Cross Entropy

Loss functions measure how far predictions are from the target values.

---

# Large Language Models

Large Language Models (LLMs) are transformer-based neural networks trained on massive text corpora.

Examples include:

- GPT
- Llama
- Gemini
- Claude
- Mistral

These models are capable of:

- Text Generation
- Translation
- Summarization
- Question Answering
- Code Generation

---

## Prompt Engineering

Prompt engineering involves designing effective prompts to improve model outputs.

Example prompt:

> Explain gradient descent in simple language.

Good prompts are:

- Specific
- Context-rich
- Clear
- Structured

---

# Retrieval Augmented Generation (RAG)

RAG combines information retrieval with language generation.

Pipeline:

1. Load Documents
2. Split into Chunks
3. Generate Embeddings
4. Store in Vector Database
5. Retrieve Relevant Chunks
6. Generate Response

---

## Chunking Strategies

### Fixed Size Chunking

Example:

Chunk Size = 500 characters

Overlap = 50 characters

Advantages:

- Simple
- Fast

Disadvantages:

- May split sentences
- Loses semantic meaning

---

### Recursive Chunking

Recursive chunking first splits by:

1. Heading
2. Paragraph
3. Sentence
4. Word

Advantages:

- Better semantic preservation
- Cleaner chunks

---

### Markdown Chunking

Markdown-aware chunking keeps sections together.

Example:

# Heading

Entire heading becomes one logical section.

Subheadings are grouped when appropriate.

This strategy works well for documentation.

---

### Semantic Chunking

Semantic chunking groups sentences with similar meanings.

Instead of splitting every 500 characters, embeddings determine where the topic changes.

Advantages:

- Higher retrieval quality
- Better context preservation

Disadvantages:

- Slower
- Requires embeddings

---

# Vector Databases

Popular vector databases include:

- ChromaDB
- Pinecone
- Weaviate
- FAISS
- Milvus

Each stores embeddings for efficient similarity search.

---

## Similarity Metrics

Different metrics include:

- Cosine Similarity
- Euclidean Distance
- Dot Product

Cosine similarity is the most common for text embeddings.

---

# LangChain

LangChain provides tools for building LLM applications.

Components include:

- Document Loaders
- Text Splitters
- Embedding Models
- Vector Stores
- Retrievers
- Chains

---

## Example Code

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_text(document)
print(len(chunks))
```

---

# Best Practices

- Keep chunks between 300–800 tokens.
- Add overlap between 30–100 tokens.
- Preserve headings when possible.
- Avoid cutting tables.
- Keep code blocks intact.
- Store metadata such as source, page number, and section title.

---

# References

- https://python.langchain.com
- https://docs.trychroma.com
- https://huggingface.co/docs
- https://arxiv.org

---

# Conclusion

Choosing the right chunking strategy directly impacts retrieval quality in RAG systems. Markdown-aware and recursive chunking usually produce better retrieval results than fixed-size chunking because they preserve document structure and context.
"""

SAMPLE_CODE = """

def quicksort(arr):
    if len(arr) <= 1:
        return arr

    pivot = arr[len(arr) // 2]

    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]

    return quicksort(left) + middle + quicksort(right)
    
    def mergesort(arr):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2

    left = mergesort(arr[:mid])
    right = mergesort(arr[mid:])

    merged = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i] < right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])

    return merged


"""

loader = TextLoader( r"documents\Resume_Evaluation_Report.md", encoding="utf-8")
docs = loader.load()

# print(docs[0].page_content)

def recursive_splitter():
    """RecursiveCharecterTextSplitter can able to save the semantic meaning by using seprators
     istead if jest chanking on no of words like split every 500 word irrespective of meaning """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50,
        separators = ['\n\n', "\n" , " ", ""]
    )
    chunks = splitter.split_text(SAMPLE_TEXT)
    print(f"Orignal doc length :{len(SAMPLE_TEXT)}")
    print(f" Number of chunks: {len(chunks)}")
    print(f"chunk_size: {[len(c) for c in chunks]}")
    print(f" Frisst chaunk preview : {chunks[0][:100]}")

def  charecter_splitter():
    "only use one splitter"
    splitter = CharacterTextSplitter(chunk_size = 500,
                                    chunk_overlap = 50,
                                    separator="\n")
    
    chunks = splitter.split_text(SAMPLE_TEXT)
    print(f"Orignal doc length :{len(SAMPLE_TEXT)}")
    print(f" Number of chunks: {len(chunks)}")
    print(f"chunk_size: {[len(c) for c in chunks]}")
    print(f" Frisst chaunk preview : {chunks[0][:100]}")
def overlap_importance():
    without_overlap = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 0)
    with_overlap = RecursiveCharacterTextSplitter(chunk_size = 500,
                                                  chunk_overlap = 50)
    chunk_no_overlap = without_overlap.split_text(SAMPLE_TEXT)
    chunk_with_overlap = with_overlap.split_text(SAMPLE_TEXT)
    
    print("With no overlap")
    print(f" Cunk 1 end : {chunk_no_overlap[0][-50:]}")
    print(f" start of chunk 2 : {chunk_no_overlap[0][:50]}")

    print("\n with overlap")
    print(f" Cunk 1 end : {chunk_with_overlap[0][-50:]}")
    print(f" start of chunk 2 : {chunk_with_overlap[0][:50]}")




if __name__ == "__main__":
    print('==Recursive text splitter==')
    #recursive_splitter()
    #charecter_splitter()
    overlap_importance()