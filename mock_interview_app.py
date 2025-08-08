import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Load environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Check if key exists
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY not found. Please set it in the .env file.")

# Initialize Chat LLM
llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0.7, model_name="gpt-3.5-turbo")

# Define prompt template
mock_prompt = """
You are a technical interviewer. Based on the job role and job description below, generate 5 technical mock interview questions.

Be specific to the domain and include a variety of question types: conceptual, coding, system design, etc.

Job Role: {job_role}

Job Description:
{job_description}

Mock Interview Questions:
"""

prompt = PromptTemplate(
    input_variables=["job_role", "job_description"],
    template=mock_prompt
)

# Chain
mock_chain = LLMChain(llm=llm, prompt=prompt)

# Streamlit UI
def main():
    st.set_page_config(page_title="🎙️ Mock Interview Question Generator", layout="centered")
    st.title("🎯 AI Mock Interview Question Generator")
    st.markdown("Enter the job role and description, and get 5 AI-generated technical mock interview questions.")

    with st.form("mock_form"):
        job_role = st.text_input("💼 Job Role", placeholder="e.g. Backend Developer")
        job_description = st.text_area("📄 Job Description", height=200, placeholder="Paste the job description here...")
        submitted = st.form_submit_button("Generate Questions")

    if submitted:
        if not job_role or not job_description:
            st.warning("Please fill in both the job role and job description.")
            return

        with st.spinner("Generating mock interview questions..."):
            response = mock_chain.run(job_role=job_role, job_description=job_description)

        st.markdown("### 🧠 AI-Generated Mock Interview Questions:")
        st.write(response)

if __name__ == "__main__":
    main()
