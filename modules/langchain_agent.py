# modules/langchain_agent.py

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()

def get_langchain_llm(model_name: str):
    api_key = os.getenv("OPENROUTER_API_KEY")
    os.environ["OPENAI_API_KEY"] = api_key  # required for langchain

    return ChatOpenAI(
        model_name=model_name,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )

def summarize_text(transcript_text: str, llm, prompt_template: str):
    prompt = PromptTemplate.from_template(prompt_template)
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run(transcript_text)

def answer_question(context: str, question: str, llm, prompt_template: str):
    prompt = PromptTemplate.from_template(prompt_template)
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run({"context": context, "question": question})
