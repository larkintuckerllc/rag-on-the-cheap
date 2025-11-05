import asyncio
from langchain.agents.middleware import dynamic_prompt
from langchain.agents import create_agent
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres import PGEngine, PGVectorStore


POSTGRES_USER = "langchain"
POSTGRES_PASSWORD = "langchain"
POSTGRES_HOST = "localhost"
POSTGRES_PORT = "6024"
POSTGRES_DB = "langchain"
CONNECTION_STRING = (
    f"postgresql+asyncpg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}"
    f":{POSTGRES_PORT}/{POSTGRES_DB}"
)
TABLE_NAME = "vectorstore"

async def main():
    pg_engine = PGEngine.from_connection_string(url=CONNECTION_STRING)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = await PGVectorStore.create(
        engine=pg_engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
        metadata_columns=["location", "topic"],
    )

    @dynamic_prompt
    def prompt_with_context(request):
        last_query = request.state["messages"][-1].text
        retrieved_docs = vector_store.similarity_search(last_query)
        docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
        system_message = (
            "You are a helpful assistant. Use the following context in your response:"
            f"\n\n{docs_content}"
        )
        return system_message

    llm = ChatOpenAI(
        model="gpt-5-nano",
        max_tokens=1000,
    )
    agent = create_agent(
        model=llm,
        middleware=[prompt_with_context]
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "How does water temperature affect clam growth?"}]}
    )
    final_message = result["messages"][-1]
    print(final_message.content)

if __name__ == "__main__":
    asyncio.run(main())
