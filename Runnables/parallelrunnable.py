from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda


model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.8
)

parser = StrOutputParser()

short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 lines"
)

detailed_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in details"
)

chain = RunnableParallel({
    "short":RunnableLambda(lambda x:x['short']) | short_prompt | model | parser,
    "detailed":RunnableLambda(lambda x:x['detailed']) | detailed_prompt | model | parser
})

result = chain.invoke({
    "short":{"topic":"machine learning"},
    "detailed":{"topic":"deep learning"}
})

print(result['short'])
print(result['detailed'])