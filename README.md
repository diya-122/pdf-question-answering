PDF-Based Question Answering System
Overview
This project implements a retrieval-based question answering system over PDF
documents using transformer-based semantic embeddings. The system allows users
to ask natural language questions and retrieves the most contextually relevant
passage from the document.

Unlike generative QA systems, this approach focuses on explainability by
returning source text directly from the document rather than synthesizing new
answers.

System Architecture
1. PDF text extraction
2. Text chunking
3. Embedding generation using transformer models
4. Semantic similarity matching
5. Context retrieval as the answer

Technologies Used
- Python
- PyPDF2 (PDF text extraction)
- Sentence Transformers (`all-MiniLM-L6-v2`)
- scikit-learn (cosine similarity)
- PyTorch

Methodology
1. PDF Text Extraction
Text is extracted page-wise from the input PDF using `PyPDF2`.
2. Text Chunking
The extracted text is divided into fixed-size chunks to balance contextual
coverage and retrieval precision.
3. Embedding Generation
Each text chunk and the user question are converted into dense vector
representations using a pretrained sentence-transformer model.
4. Semantic Retrieval
Cosine similarity is computed between the question embedding and document chunk
embeddings. The chunk with the highest similarity score is returned as the
answer.

Setup
```bash
pip install -r requirements.txt
python pdf_qa.py
