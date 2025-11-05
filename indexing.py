import asyncio
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, Column, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
VECTOR_SIZE = 1536

async def main():
    pg_engine = PGEngine.from_connection_string(url=CONNECTION_STRING)
    try:
        await pg_engine.ainit_vectorstore_table(
            table_name=TABLE_NAME,
            vector_size=VECTOR_SIZE,
            metadata_columns=[
                Column("likes", "INTEGER"),
                Column("location", "TEXT"),
                Column("topic", "TEXT"),
            ],
        )
    except Exception:
        print("Table already exists. Skipping creation.")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = await PGVectorStore.create(
        engine=pg_engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
        metadata_columns=["location", "topic"],
    )
    loader = DirectoryLoader("./data/", glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    all_splits = text_splitter.split_documents(documents)
    await vectorstore.aadd_documents(documents=all_splits)

if __name__ == "__main__":
    asyncio.run(main())
