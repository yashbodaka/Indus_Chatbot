import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from pinecone import Pinecone
import time

class RAGPipeline:
    def __init__(self):
        """Initialize the RAG pipeline with Groq, local embeddings, and direct Pinecone"""
        print("🚀 Initializing RAG Pipeline...")
        
        # Step 1: Initialize Groq LLM
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            groq_api_key=os.getenv('GROQ_API_KEY')
        )
        print("✓ Step 1/3: Groq LLM initialized")
        
        # Step 2: Initialize local HuggingFace embeddings (no API needed!)
        # Using BAAI/bge-base-en-v1.5: 768 dimensions, runs offline after first download
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("✓ Step 2/3: Local embeddings loaded (BAAI/bge-base-en-v1.5)")
        
        # Step 3: Initialize Pinecone with direct client (no LangChain wrapper)
        self.pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        self.index_name = "indus-chat-bot"
        
        try:
            self.index = self.pc.Index(self.index_name)
            stats = self.index.describe_index_stats()
            print(f"✓ Step 3/3: Connected to Pinecone index '{self.index_name}'")
            print(f"  - Total vectors: {stats['total_vector_count']}")
            print(f"  - Dimension: {stats['dimension']}")
        except Exception as e:
            print(f"✗ Failed to connect to Pinecone index '{self.index_name}'")
            print(f"  Error: {e}")
            raise
        
        # Text splitter for processing documents
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        
        # Custom prompt for Indus College context
        self.prompt_template = """You are a helpful AI assistant for Indus College students. Provide CONCISE, point-based answers.

Context:
{context}

Question: {question}

Instructions:
- Keep your answer brief and to the point
- Use bullet points (•) or numbered lists when explaining multiple concepts
- Limit explanations to 3-5 key points maximum
- Avoid long paragraphs
- If you don't know based on the context, say so briefly

Answer:"""

        print("✅ RAG Pipeline ready!\n")
    

    
    def add_document(self, text, metadata=None):
        """Add a document to the vector store (for dynamic uploads)"""
        if metadata is None:
            metadata = {}
        
        # Split text into chunks
        texts = self.text_splitter.split_text(text)
        
        # Generate embeddings and prepare vectors
        import uuid
        vectors = []
        for i, chunk in enumerate(texts):
            embedding = self.embeddings.embed_query(chunk)
            vector_id = str(uuid.uuid4())
            
            # Add text to metadata so we can retrieve it later
            chunk_metadata = {**metadata, 'text': chunk}
            
            vectors.append({
                'id': vector_id,
                'values': embedding,
                'metadata': chunk_metadata
            })
        
        # Upload to Pinecone
        if vectors:
            self.index.upsert(vectors=vectors)
        
        return len(vectors)
    
    def query(self, question, top_k=4):
        """Query the RAG pipeline using direct Pinecone retrieval"""
        try:
            # Step 1: Generate embedding for the question
            question_embedding = self.embeddings.embed_query(question)
            
            # Step 2: Search Pinecone for relevant chunks
            search_results = self.index.query(
                vector=question_embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            # Step 3: Extract context and sources
            context_chunks = []
            sources = []
            
            for match in search_results['matches']:
                # Get the text content and metadata
                text = match['metadata'].get('text', '')
                context_chunks.append(text)
                
                # Collect source information
                source_info = {
                    'content': text[:200] + '...' if len(text) > 200 else text,
                    'page': match['metadata'].get('page', 'N/A'),
                    'source': match['metadata'].get('source', 'Unknown'),
                    'score': round(match['score'], 3)
                }
                sources.append(source_info)
            
            # Step 4: Build context string
            context = "\n\n".join(context_chunks)
            
            # Step 5: Generate answer using LLM
            prompt = self.prompt_template.format(context=context, question=question)
            
            # Use Groq LLM to generate answer
            response = self.llm.invoke(prompt)
            answer = response.content if hasattr(response, 'content') else str(response)
            
            return {
                'answer': answer,
                'sources': sources
            }
            
        except Exception as e:
            print(f"✗ Error in query: {e}")
            return {
                'answer': f"I encountered an error while processing your question: {e}",
                'sources': []
            }
    
    def add_sample_documents(self):
        """Add sample documents for testing"""
        sample_docs = [
            {
                "text": """Machine Learning is a subset of artificial intelligence that focuses on teaching computers to learn from data. 
                It involves training algorithms on datasets to make predictions or decisions without being explicitly programmed.
                Common types include supervised learning, unsupervised learning, and reinforcement learning.""",
                "metadata": {"subject": "Computer Science", "topic": "Machine Learning Basics"}
            },
            {
                "text": """Data Structures are ways of organizing and storing data efficiently. Important data structures include:
                - Arrays: Sequential collection of elements
                - Linked Lists: Elements connected via pointers
                - Trees: Hierarchical structure with parent-child relationships
                - Graphs: Network of nodes connected by edges
                - Hash Tables: Key-value pairs for fast lookup""",
                "metadata": {"subject": "Computer Science", "topic": "Data Structures"}
            },
            {
                "text": """Object-Oriented Programming (OOP) is a programming paradigm based on objects containing data and code.
                Key concepts include:
                - Encapsulation: Bundling data with methods
                - Inheritance: Creating new classes from existing ones
                - Polymorphism: Objects taking multiple forms
                - Abstraction: Hiding complex implementation details""",
                "metadata": {"subject": "Computer Science", "topic": "OOP Concepts"}
            }
        ]
        
        for doc in sample_docs:
            self.add_document(doc["text"], doc["metadata"])
        
        return len(sample_docs)
