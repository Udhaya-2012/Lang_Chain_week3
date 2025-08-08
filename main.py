import os
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# Load API Key from .env
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Step 1: Define the prompt template
template = """You are a helpful AI assistant. Answer the following question:

Question: {question}
Answer:"""
prompt = PromptTemplate(input_variables=["question"], template=template)

# Step 2: Create the LLM model
llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0.7)

# Step 3: Create the chain
chain = LLMChain(llm=llm, prompt=prompt)

# Step 4: Get user input and run the chain
def main():
    print("Welcome to the GenAI App! Ask anything or type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        response = chain.run(question=user_input)
        print("AI:", response)

if __name__ == "__main__":
    main()
