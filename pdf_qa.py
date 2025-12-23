from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + " "
    return text


def chunk_text(text, chunk_size=200):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


def answer_question(pdf_path, question):
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunk_embeddings = model.encode(chunks)
    question_embedding = model.encode([question])

    similarities = cosine_similarity(question_embedding, chunk_embeddings)
    best_chunk = chunks[similarities.argmax()]

    return best_chunk


if __name__ == "__main__":
    pdf_path = "sample.pdf"  # put any PDF here
    question = input("Ask a question: ")

    answer = answer_question(pdf_path, question)
    print("\nAnswer:\n", answer)
