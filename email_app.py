import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Load API key from .env
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Initialize LangChain's LLM
llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0.7, model_name="gpt-3.5-turbo")

# Define the prompt
email_prompt_template = """
You are a professional and friendly email assistant.

Given the bullet points below, write a well-structured, polite, and warm email. Ensure the email includes:
- A greeting (e.g., "Hi [Name],")
- A clear, concise body based on the points
- A professional and friendly closing (e.g., "Best regards," or "Thanks again,")

Bullet points:
{points}

Now write the full email:
"""

prompt = PromptTemplate(
    input_variables=["points"],
    template=email_prompt_template
)

# Set up the LangChain chain
email_chain = LLMChain(llm=llm, prompt=prompt)

# Streamlit UI
def main():
    st.set_page_config(page_title="📧 AI Email Writer", layout="centered")
    st.title("📧 AI-Powered Email Generator")
    st.markdown("Write a professional and friendly email from your bullet points.")

    with st.form("email_form"):
        bullet_points = st.text_area(
            "📝 Enter bullet points:",
            height=200,
            placeholder="- Update on project timeline\n- Mention successful client meeting\n- Request input by Friday"
        )
        submitted = st.form_submit_button("Generate Email")

    if submitted:
        if not bullet_points.strip():
            st.warning("Please enter some bullet points.")
            return

        with st.spinner("Writing your email..."):
            email_output = email_chain.run(points=bullet_points.strip())

        st.markdown("### ✉️ Generated Email:")
        st.write(email_output)

if __name__ == "__main__":
    main()
