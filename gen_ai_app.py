
from dotenv import load_dotenv
import os
from langchain_community.utilities import SerpAPIWrapper
import streamlit as st
from PyPDF2 import PdfReader
from langchain_openai import OpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.chains.question_answering import load_qa_chain
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.agents import Tool, initialize_agent, AgentType
from langchain.docstore.document import Document

# Load environment variables from .env file
load_dotenv()

# Set API keys from env vars
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

if not OPENAI_API_KEY or not SERPAPI_API_KEY:
    st.error("Please set OPENAI_API_KEY and SERPAPI_API_KEY in your .env file")
    st.stop()

# Setup LLM with OpenAI key
llm = OpenAI(temperature=0, openai_api_key=OPENAI_API_KEY)

# Setup SerpAPI wrapper with key
search = SerpAPIWrapper(serpapi_api_key=SERPAPI_API_KEY)

# Fallback QA prompt
fallback_prompt = PromptTemplate(
    input_variables=["question"],
    template="Answer the following question using your knowledge and the web if necessary:\n\nQuestion: {question}\n\nAnswer:"
)

# Streamlit UI
st.set_page_config(page_title="PDF + Web QA Agent", layout="wide")
st.title("📄💡 GenAI PDF + Web Agent")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])
user_question = st.text_input("Ask a question about the PDF")

if uploaded_file and user_question:
    with st.spinner("Processing..."):

        # Read PDF and extract text
        pdf_reader = PdfReader(uploaded_file)
        raw_text = ""
        for page in pdf_reader.pages:
            raw_text += page.extract_text() or ""

        # Split and embed
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = text_splitter.split_text(raw_text)

        # Create documents
        docs = [Document(page_content=t) for t in texts]

        # Build FAISS index
        embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        db = FAISS.from_documents(docs, embeddings)

        # Retrieval QA chain
        chain = load_qa_chain(llm, chain_type="stuff")
        relevant_docs = db.similarity_search(user_question)
        pdf_answer = chain.run(input_documents=relevant_docs, question=user_question)

        st.subheader("📄 Answer from PDF")
        st.write(pdf_answer)

        # Fallback check: is answer sufficient?
        def is_insufficient(answer):
            return answer.strip() == "" or "I don't know" in answer.lower() or len(answer.split()) < 10

        if is_insufficient(pdf_answer):
            st.warning("⚠️ Answer may be insufficient. Using web search...")

            # Setup web search tool
            tools = [
                Tool(
                    name="Web Search",
                    func=search.run,
                    description="Useful for answering general knowledge or current event questions"
                )
            ]

            agent = initialize_agent(
                tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=False
            )

            web_answer = agent.run(user_question)

            st.subheader("🌐 Answer from Web Search")
            st.write(web_answer)
