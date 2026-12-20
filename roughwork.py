from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

result = embedding_model.embed_query(
    "Deep learning is a part of machine learning"
)

print("Embedding created successfully!")
print("Embedding dimensions:", len(result))
print(result[:5])