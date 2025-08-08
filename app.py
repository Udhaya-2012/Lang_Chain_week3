import os
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Validate API key
if not openai_api_key:
    st.error("OPENAI_API_KEY not found. Please set it in your .env file.")
    st.stop()

# Set API key for OpenAI
os.environ["OPENAI_API_KEY"] = openai_api_key

# Streamlit UI setup
st.set_page_config(page_title="Ask anything in PDF", layout="wide")
st.title("📄 Ask Questions from Your PDF")

# File uploader
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

# Function: Extract text from PDF
def extract_pdf_text(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text

# Function: Create vector store
def create_vectorstore(text):
    splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
    return vectorstore

# Function: Answer question using RetrievalQA
def answer_question(vectorstore, query):
    llm = ChatOpenAI(temperature=0)
    retriever = vectorstore.as_retriever()
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa.run(query)

# Main logic
if uploaded_file:
    with st.spinner("Reading PDF..."):
        raw_text = extract_pdf_text(uploaded_file)

    if not raw_text.strip():
        st.warning("No readable text found in the uploaded PDF.")
    else:
        with st.spinner("Indexing document..."):
            vectorstore = create_vectorstore(raw_text)

        question = st.text_input("Ask a question based on the PDF:")

        if question:
            with st.spinner("Searching for the answer..."):
                answer = answer_question(vectorstore, question)
                st.markdown("### 🧠 Answer")
                st.write(answer)
