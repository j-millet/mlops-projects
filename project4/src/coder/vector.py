import os
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS_PATH = Path(os.path.join(os.getcwd(), "documents"))
PERSIST_DIRECTORY = Path(os.path.join(os.getcwd(), "chroma_db"))
MAX_CHUNK_SIZE = 4000
CHUNK_OVERLAP = 400
os.makedirs(PERSIST_DIRECTORY, exist_ok=True)

TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

CHROMA_CLIENT = Chroma(
    persist_directory=str(PERSIST_DIRECTORY),
    collection_name="documents",
    embedding_function=HuggingFaceEmbeddings(model_name="microsoft/harrier-oss-v1-270m"),
)

# load unloaded markdown files into the database

print(DOCUMENTS_PATH)
print(list(DOCUMENTS_PATH.glob("**/*.md")))
for file in DOCUMENTS_PATH.glob("*.md"):
    with open(file, "r", encoding="utf-8") as f:
        content = f.read()

        file_id = str(file)
        existing_documents = CHROMA_CLIENT.get(ids=[file_id]).get("documents")
        if existing_documents:
            if len(existing_documents[0]) <= MAX_CHUNK_SIZE:
                print("Skipping file already in database:", file)
                continue  # Skip if the file is already in the database
            CHROMA_CLIENT.delete(ids=[file_id])

        yml_front_matter = ""
        if content.startswith("---"):
            end_index = content.find("---", 3)
            if end_index != -1:
                yml_front_matter = content[3:end_index].strip()
                content = content[end_index + 3 :].strip()

        front_matter_metadata = {}
        if yml_front_matter:
            for line in yml_front_matter.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    front_matter_metadata[key.strip()] = value.strip()

        chunks = TEXT_SPLITTER.split_text(content)
        CHROMA_CLIENT.add_texts(
            texts=chunks,
            metadatas=[{"source": str(file)} | front_matter_metadata] * len(chunks),
            ids=[file_id if index == 0 else f"{file_id}#chunk-{index}" for index in range(len(chunks))],
        )
        print(f"Added {file} to the database with ID {file_id}, metadata: {front_matter_metadata}")
