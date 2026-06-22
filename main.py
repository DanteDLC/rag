import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaEmbeddings, ChatOllama

# --- Config ---
PERSIST_PATH = "./qdrant_db"
COLLECTION_NAME = "bg3-wiki"
OLLAMA_MODEL = "llama3"
OLLAMA_EMBED_MODEL = "nomic-embed-text"

embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

# --- Wiki pages to ingest ---
# Add more bg3.wiki pages here later e.g. Spells, Races, Companions
bg3_wiki_pages = [
    {
        "title": "Classes",
        "url": "https://bg3.wiki/wiki/Classes",
    },
    {"title": "Spells", "url": "https://bg3.wiki/wiki/Spells"},
    {"title": "BerserkerSubclass, BerserkerSubclass", "url": "https://bg3.wiki/wiki/Berserker"},
]


def load_wiki_page(url: str, title: str) -> Document:
    """Fetch a bg3.wiki page and return clean text as a Document."""
    response = requests.get(url, headers={"User-Agent": "bg3-rag-bot/1.0"})
    soup = BeautifulSoup(response.content, "html.parser")

    # Remove nav, footer, sidebar, edit buttons — keep only article content
    for tag in soup.select(
        "nav, footer, .mw-editsection, #mw-navigation, "
        "#p-navigation, .noprint, #toc, .catlinks"
    ):
        tag.decompose()

    # Target the main article body
    content = soup.find("div", {"id": "mw-content-text"})
    if not content:
        # Fallback: grab all visible text
        content = soup

    text = content.get_text(separator="\n", strip=True)

    # Clean up excessive blank lines
    lines = [line for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)

    print(f"  Fetched '{title}' — {len(cleaned)} characters")
    return Document(page_content=cleaned, metadata={"title": title, "url": url})


def main():
    client = QdrantClient(path=PERSIST_PATH)

    # Check if collection already exists — skip ingestion if so
    try:
        client.get_collection(collection_name=COLLECTION_NAME)
        print(f"Found existing collection '{COLLECTION_NAME}', skipping ingestion.")
        vectorstore = QdrantVectorStore(
            collection_name=COLLECTION_NAME,
            embeddings=embeddings,
            client=client,
        )
    except Exception:
        client.close()

        print("No existing collection found. Fetching and indexing wiki pages...\n")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            add_start_index=True,
        )

        all_chunks = []
        for page in bg3_wiki_pages:
            print(f"Loading: {page['title']}")
            doc = load_wiki_page(page["url"], page["title"])
            chunks = splitter.split_documents([doc])
            all_chunks.extend(chunks)
            print(f"  Split into {len(chunks)} chunks.\n")

        print(f"Embedding and storing {len(all_chunks)} total chunks...")
        vectorstore = QdrantVectorStore.from_documents(
            all_chunks,
            embedding=embeddings,
            path=PERSIST_PATH,
            collection_name=COLLECTION_NAME,
        )
        print("Done indexing!\n")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    template = """
You are a Baldur's Gate 3 Expert. Use ONLY the following wiki excerpts to answer the question.
If the answer isn't in the context, say "I don't have enough information from the BG3 wiki to answer that."
Do not make up information or use outside knowledge.

Context:
{context}

Question:
{question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("--- BG3 Wiki Expert is ready. Ask me anything about Baldur's Gate 3! ---")
    print("(Type 'exit' or 'quit' to stop)\n")

    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in ["exit", "quit"]:
            print("Goodbye, adventurer!")
            break

        print("\nBG3 Expert: ", end="", flush=True)
        response = rag_chain.invoke(query)
        print(response)
        print()


if __name__ == "__main__":
    main()
