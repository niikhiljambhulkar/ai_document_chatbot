import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import tempfile
import torch
import os

st.set_page_config(page_title="AI Document Chatbot - Pro Version")
st.title("AI Document Chatbot - Pro Version (Flan-T5 & OpenAI)")

# --- Session state for chat memory ---
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# --- Custom Embeddings class ---
class MyEmbeddings:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, docs):
        return [self.model.encode(doc, convert_to_numpy=True) for doc in docs]

    def embed_query(self, query):
        return self.model.encode(query, convert_to_numpy=True)

    def __call__(self, text):
        return self.embed_query(text)

# --- Select LLM ---
llm_choice = st.selectbox("Choose LLM", ["Local Flan-T5", "OpenAI GPT-3.5"])

device = "cuda" if torch.cuda.is_available() else "cpu"

if llm_choice == "Local Flan-T5":
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    def generate_answer(prompt, max_new_tokens=150):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.95,
            temperature=0.7
        )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

else:
    import openai
    if "OPENAI_API_KEY" in st.secrets:
        openai.api_key = st.secrets["OPENAI_API_KEY"]
    else:
        openai.api_key = os.getenv("OPENAI_API_KEY")

    def generate_answer(prompt, max_new_tokens=150):
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_new_tokens
        )
        return response.choices[0].message.content

# --- Upload multiple PDFs ---
uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if uploaded_files:
    all_docs = []

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
            tmp_file.write(uploaded_file.read())
            file_path = tmp_file.name

        loader = PyPDFLoader(file_path)
        documents = loader.load()
        all_docs.extend(documents)

    # --- Split into chunks ---
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = text_splitter.split_documents(all_docs)
    doc_texts = [doc.page_content for doc in docs]

    # --- Create embeddings and FAISS vectorstore ---
    embeddings_model = MyEmbeddings()
    vectorstore = FAISS.from_texts(doc_texts, embeddings_model)

# --- Ask user question ---
query = st.text_input("Ask a question about the document(s)")

if query and uploaded_files:
    # Get top 3 relevant chunks from FAISS
    relevant_docs = vectorstore.similarity_search(query, k=3)

    # Generate answer for each chunk and combine
    answers = []
    for i, doc in enumerate(relevant_docs):
        prompt = f"Context:\n{doc.page_content}\n\nQuestion: {query}\nAnswer:"
        ans = generate_answer(prompt)
        answers.append(ans)

    final_answer = " ".join(answers)
    st.write("**Answer:**", final_answer)

    # --- Save to conversation memory ---
    st.session_state.chat_history.append({"query": query, "answer": final_answer})

# --- Show top chunks used ---
if uploaded_files and query:
    st.subheader("Top Chunks Used for Answering")
    for i, doc in enumerate(relevant_docs):
        st.markdown(f"**Chunk {i+1}:** {doc.page_content[:300]}...")