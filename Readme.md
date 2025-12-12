Teaching Retrieval-Augmented Generation (RAG) Systems in Generative AI
INFO 7390 — Final Project
## Overview
This project teaches students how Retrieval-Augmented Generation (RAG) works by walking through a complete implementation from scratch. It includes code, tutorial materials, debugging guides, exercises, and a working demo.
## Learning Objectives
After completing this module, students will be able to:
Understand embeddings, vector search, chunking, and augmented prompting
Build a small RAG pipeline end-to-end
Debug retrieval and chunking issues
Evaluate RAG vs. non-RAG outputs
Extend the system with new data or models
## Project Structure
rag-teaching-project/
│
├── datasets/               # knowledge base documents
│   └── knowledge_base.txt
│
├── docs/                   # tutorial and exported notebook
│   ├── Teaching Retrieval-Augmented Generation.pdf
│   └── rag_main.pdf
│
├── src/                    # source code
│   ├── embedder.py
│   ├── retriever.py
│   ├── rag_pipeline.py
│   ├── rag_main.ipynb
│
└── starter/                # template folder for students
## Installation
pip install -r src/requirements.txt
No OpenAI API key required — the implementation runs locally using sentence-transformers.
## Running the Demo
Inside the src/ folder:
jupyter notebook rag_main.ipynb
Run all cells — it will:
Build chunks
Generate embeddings
Perform similarity search
Produce a RAG answer
## Show-and-Tell Video
📌  YouTube link here
https://youtu.be/Y7_Z8Dt6pI0 

## Starter Template for Students
The starter/ folder contains empty templates with function signatures for students to implement:
chunking
embedding
retrieval
prompting
## Acknowledgments
This project used:
sentence-transformers library
FAISS-like similarity search
GPT assistance for structure and debugging (as allowed)