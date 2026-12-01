# RAG Study Notes

## What is RAG?
Retrieval-Augmented Generation (RAG) combines an external knowledge base with a Large Language Model (LLM). Instead of relying only on the LLM's training data, the system retrieves relevant passages from your documents and injects them into the prompt as context.

## Why Chunking Matters
Embedding models convert text into fixed-size numerical vectors. If you embed an entire 50-page book into a single vector, specific facts get diluted. Splitting documents into smaller overlapping chunks preserves local detail while overlap prevents cutting sentences or ideas awkwardly across chunk boundaries.

## Embeddings and Similarity
An embedding model maps semantically similar texts to nearby points in vector space. At query time, we embed the user's question with the exact same embedding model and search for the closest chunk vectors using a similarity metric such as cosine similarity.

## Grounding and Citations
To reduce hallucinations, we instruct the LLM to answer strictly using the retrieved chunks and to cite the source file and page number from each chunk's metadata. If the retrieved context does not contain the answer, the assistant should say it does not know rather than guessing.
