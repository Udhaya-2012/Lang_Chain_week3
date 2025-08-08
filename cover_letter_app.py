import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import PyPDF2

# Load environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Validate key
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY not found. Please add it to the .env file.")

# Initialize LangChain LLM
llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0.7, model_name="gpt-3.5-turbo")

# Prompt template
cover_letter_prompt = """
You are an expert in writing professional, personalized cover letters.

Using the resume below, and the job role and company information, generate a tailored, friendly, and professional cover letter.

Make sure the letter:
- Has a polite greeting
- Is enthusiastic and customized to the job and company
- Highlights relevant experience from the resume
- Ends with a professional closing

Resume:
{resume}

Job Role: {job_role}
Company: {company}

Now write the cover letter:
"""

prompt = PromptTemplate(input_variables=["resume", "job_role", "company"], template=cover_letter_prompt)
cover_letter_chain = LLMChain(llm=llm, prompt=prompt)

# Extract text from uploaded resume
def extract_text_from_resume(uploaded_file):
    if uploaded_file.name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    elif uploaded_file.name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8")
    else:
        return ""

# Streamlit UI
def main():
    st.set_page_config(page_title="📄 AI Cover Letter Generator", layout="centered")
    st.title("📄 AI-Powered Cover Letter Generator")
    st.write("Upload your resume and fill in the job details to generate a professional cover letter.")

    uploaded_file = st.file_uploader("Upload your resume (.pdf or .txt)", type=["pdf", "txt"])
    company = st.text_input("🏢 Company Name")
    job_role = st.text_input("💼 Job Role")

    if st.button("Generate Cover Letter"):
        if not uploaded_file:
            st.warning("Please upload a resume.")
            return
        if not company or not job_role:
            st.warning("Please enter both company name and job role.")
            return

        with st.spinner("Extracting resume and generating cover letter..."):
            resume_text = extract_text_from_resume(uploaded_file)
            if not resume_text.strip():
                st.error("Could not extract text from resume. Please upload a readable .pdf or .txt file.")
                return

            response = cover_letter_chain.run(resume=resume_text, job_role=job_role, company=company)

        st.markdown("### 📝 Generated Cover Letter:")
        st.write(response)

if __name__ == "__main__":
    main()
