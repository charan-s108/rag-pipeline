// ============================================================
// sampleDocuments.js — Pre-loaded sample documents for the demo
// ============================================================

const SAMPLE_DOCUMENTS = {
  "machine_learning_basics.txt": {
    name: "machine_learning_basics.txt",
    content: `Machine Learning Fundamentals

Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing computer programs that can access data and use it to learn for themselves.

Types of Machine Learning:

1. Supervised Learning
Supervised learning algorithms learn from labeled training data. The algorithm learns a function that maps inputs to outputs based on example input-output pairs. Common applications include:
- Classification: Categorizing emails as spam or not spam
- Regression: Predicting house prices based on features

2. Unsupervised Learning
Unsupervised learning works with unlabeled data. The algorithm tries to find hidden patterns in the input data. Common applications include:
- Clustering: Grouping customers by purchasing behavior
- Dimensionality reduction: Compressing data while preserving important information

3. Reinforcement Learning
Reinforcement learning is about taking suitable actions to maximize reward in a particular situation. The agent learns from the consequences of its actions, rather than from being explicitly taught.

Deep Learning
Deep learning is a subset of machine learning that uses neural networks with many layers (deep neural networks) to model complex patterns in data. Key architectures include:
- Neural Networks: Neural networks consist of layers of interconnected nodes
- Convolutional Neural Networks (CNNs): Specialized for image processing
- Recurrent Neural Networks (RNNs): Designed for sequential data`,
    size: 1569,
    lines: 23,
  },
  "rag_architecture.txt": {
    name: "rag_architecture.txt",
    content: `RAG Architecture Overview

Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation to produce more accurate and grounded responses.

Core Components of RAG:

1. Document Ingestion
The first step involves collecting and preprocessing documents from various sources. Documents can be in multiple formats including PDF, text, HTML and more. The ingestion pipeline handles format conversion, text extraction and metadata preservation.

2. Chunking Strategy
Documents are split into smaller, semantically meaningful chunks. The chunk size and overlap are important hyperparameters. Common strategies include:
- Fixed-size chunking: Split by character or token count
- Semantic chunking: Split by meaning or topic boundaries
- Recursive chunking: Hierarchical splitting with fallback strategies

3. Embedding Generation
Each chunk is converted into a dense vector representation using an embedding model. Popular models include:
- all-MiniLM-L6-v2: Lightweight, 384 dimensions
- text-embedding-ada-002: OpenAI's model, 1536 dimensions
- BGE models: Open-source alternatives with strong performance

4. Vector Storage
Embeddings are stored in a vector database for efficient similarity search. Key algorithms include:
- HNSW (Hierarchical Navigable Small World): Graph-based approximate nearest neighbor
- IVF (Inverted File Index): Partition-based search
- Product Quantization: Compression technique for large-scale search

5. Retrieval
When a query arrives, it is embedded using the same model and the most similar chunks are retrieved using cosine similarity or other distance metrics.

6. Generation
Retrieved chunks are passed as context to a large language model along with the user query. The LLM generates a grounded response with citations to the source material.

Benefits of RAG:
- Reduces hallucination by grounding responses in retrieved documents
- Enables access to private or up-to-date information
- Provides traceable citations for generated answers
- More cost-effective than fine-tuning for many use cases`,
    size: 1761,
    lines: 41,
  },
  "vector_databases.txt": {
    name: "vector_databases.txt",
    content: `Vector Databases: A Comprehensive Guide

Vector databases are specialized database systems designed to store, index and query high-dimensional vector embeddings efficiently. They are fundamental to modern AI applications.

Why Vector Databases?
Traditional databases use exact matching for queries. Vector databases enable similarity search - finding items that are semantically similar rather than exactly matching. This is crucial for:
- Semantic search applications
- Recommendation systems
- Image and audio similarity search
- RAG (Retrieval-Augmented Generation) systems

Popular Vector Databases:

1. Pinecone
A fully managed vector database service. Features include:
- Serverless and pod-based architectures
- Built-in filtering and metadata support
- Automatic scaling and high availability

2. Weaviate
An open-source vector database with:
- GraphQL API interface
- Multi-modal support (text, images)
- Built-in vectorization modules

3. ChromaDB
A lightweight, open-source embedding database:
- Simple Python API
- In-memory and persistent storage options
- Great for prototyping and development

4. Qdrant
High-performance vector similarity search:
- Written in Rust for performance
- Rich filtering capabilities
- Supports multiple distance metrics

Indexing Algorithms:
- HNSW: Best balance of speed and recall
- FAISS: Facebook's efficient similarity search library
- Annoy: Spotify's approximate nearest neighbors
- ScaNN: Google's scalable nearest neighbors

Best Practices:
- Choose embedding dimensions based on your use case
- Use appropriate distance metrics (cosine, euclidean, dot product)
- Implement proper chunking strategies for documents
- Monitor index quality and search latency
- Consider hybrid search combining vector and keyword approaches`,
    size: 1494,
    lines: 55,
  },
};

export default SAMPLE_DOCUMENTS;
