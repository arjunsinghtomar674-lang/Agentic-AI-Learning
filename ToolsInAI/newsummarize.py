# ----- Built-in tools -----

from dotenv import load_dotenv
load_dotenv()

from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

search_tool = TavilySearch(max_result = 5)

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.8
)

prompt = ChatPromptTemplate.from_template(
    """
You are a helpful assistant
summarize the following news into clear bullet points
{news}
"""
)

chain = prompt | llm | StrOutputParser()

news_result = search_tool.run("Latest AI news of 2026")

result = chain.invoke({"news":news_result})

print(result)
print()
print()
print(search_tool.name)
print(search_tool.description)
print(search_tool.args)