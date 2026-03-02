"""
Data Ingestion Pipeline for Indus College Chatbot
Processes all PDFs in the 'data' folder and stores them in Pinecone
"""
import os
import sys
import time
from pathlib import Path
import PyPDF2
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pinecone import Pinecone
import uuid

load_dotenv()

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file with page tracking"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            pages_data = []
            
            for page_num, page in enumerate(pdf_reader.pages, start=1):
                text = page.extract_text()
                if text.strip():
                    pages_data.append({
                        'text': text,
                        'page': page_num
                    })
            
            return pages_data
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return None

def ingest_pdfs():
    """Main ingestion pipeline"""
    print("=" * 60)
    print("INDUS COLLEGE CHATBOT - DATA INGESTION PIPELINE")
    print("=" * 60)
    print()
    
    # Check data folder
    data_folder = Path("data")
    if not data_folder.exists():
        print("✗ 'data' folder not found. Creating it...")
        data_folder.mkdir()
        print("✓ Created 'data' folder. Please add PDF files and run again.")
        return
    
    # Find all PDFs
    pdf_files = list(data_folder.glob("*.pdf"))
    
    if not pdf_files:
        print("✗ No PDF files found in 'data' folder.")
        print("  Please add PDF files to the 'data' folder and run again.")
        return
    
    print(f"Found {len(pdf_files)} PDF file(s):")
    for pdf in pdf_files:
        print(f"  - {pdf.name}")
    print()
    
    # Initialize components
    print("=" * 60)
    print("STEP 1: Initialize Components")
    print("=" * 60)
    print()
    
    print("[1/4] Loading HuggingFace embeddings model...")
    print("      Model: BAAI/bge-base-en-v1.5")
    print("      Dimensions: 768")
    print("      Note: First run downloads ~430MB, then runs offline!")
    
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("      ✓ Embeddings model loaded successfully")
    except Exception as e:
        print(f"      ✗ Failed to load embeddings model: {e}")
        return
    
    print()
    print("[2/4] Testing embedding generation...")
    try:
        test_vector = embeddings.embed_query("test")
        print(f"      ✓ Test embedding generated (dimension: {len(test_vector)})")
    except Exception as e:
        print(f"      ✗ Failed to generate test embedding: {e}")
        return
    
    print()
    print("[3/4] Connecting to Pinecone...")
    print("      Index: indus-chat-bot")
    try:
        pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        index = pc.Index('indus-chat-bot')
        
        # Get initial stats
        initial_stats = index.describe_index_stats()
        initial_count = initial_stats.get('total_vector_count', 0)
        print(f"      ✓ Connected to Pinecone")
        print(f"      Current vector count: {initial_count}")
    except Exception as e:
        print(f"      ✗ Failed to connect to Pinecone: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print()
    print("[4/4] Initializing text splitter...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    print("      ✓ Text splitter initialized")
    print()
    
    print("✓ All components initialized successfully!")
    print()
    
    # Process each PDF
    total_chunks = 0
    
    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        print("-" * 40)
        
        # Extract text with page numbers
        pages_data = extract_text_from_pdf(pdf_path)
        
        if not pages_data:
            print(f"✗ Failed to extract text from {pdf_path.name}")
            print()
            continue
        
        print(f"✓ Extracted text from {len(pages_data)} pages")
        
        # Create documents with page tracking
        all_documents = []
        
        for page_data in pages_data:
            page_num = page_data['page']
            text = page_data['text']
            
            # Split text into chunks
            chunks = text_splitter.split_text(text)
            
            # Create documents with metadata
            for chunk_idx, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_num,
                        "chunk": chunk_idx,
                        "file_type": "pdf"
                    }
                )
                all_documents.append(doc)
        
        print(f"✓ Created {len(all_documents)} chunks")
        print()
        
        # Upload to Pinecone with detailed logging
        print("=" * 60)
        print(f"STEP 2: Upload Chunks to Pinecone")
        print("=" * 60)
        print()
        
        BATCH_SIZE = 100  # Upload in batches of 100
        total_batches = (len(all_documents) + BATCH_SIZE - 1) // BATCH_SIZE
        uploaded_count = 0
        
        print(f"Total chunks to upload: {len(all_documents)}")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Total batches: {total_batches}")
        print()
        
        for batch_idx in range(0, len(all_documents), BATCH_SIZE):
            batch = all_documents[batch_idx:batch_idx + BATCH_SIZE]
            current_batch_num = (batch_idx // BATCH_SIZE) + 1
            
            print(f"[Batch {current_batch_num}/{total_batches}] Processing {len(batch)} chunks...")
            
            try:
                # Generate embeddings for batch
                print(f"  → Generating embeddings...")
                vectors_to_upload = []
                
                for doc_idx, doc in enumerate(batch):
                    try:
                        # Generate embedding
                        vector = embeddings.embed_query(doc.page_content)
                        
                        # Create vector with metadata
                        vector_id = str(uuid.uuid4())
                        vectors_to_upload.append({
                            "id": vector_id,
                            "values": vector,
                            "metadata": {
                                "text": doc.page_content[:1000],  # Store first 1000 chars
                                "source": doc.metadata.get("source", "unknown"),
                                "page": doc.metadata.get("page", 0),
                                "chunk": doc.metadata.get("chunk", 0),
                                "file_type": doc.metadata.get("file_type", "pdf")
                            }
                        })
                        
                        # Progress indicator
                        if (doc_idx + 1) % 25 == 0 or (doc_idx + 1) == len(batch):
                            print(f"     Generated {doc_idx + 1}/{len(batch)} embeddings...")
                            
                    except Exception as e:
                        print(f"     ✗ Error generating embedding for chunk {doc_idx}: {e}")
                        continue
                
                print(f"  ✓ Generated {len(vectors_to_upload)} embeddings")
                
                # Upload to Pinecone
                print(f"  → Uploading to Pinecone...")
                index.upsert(vectors=vectors_to_upload)
                uploaded_count += len(vectors_to_upload)
                print(f"  ✓ Uploaded successfully")
                print(f"  Progress: {uploaded_count}/{len(all_documents)} chunks uploaded")
                print()
                
            except Exception as e:
                print(f"  ✗ Error in batch {current_batch_num}: {e}")
                import traceback
                traceback.print_exc()
                print()
                continue
        
        total_chunks += uploaded_count
        print(f"✓ Completed upload for {pdf_path.name}")
        print(f"  Total uploaded: {uploaded_count}/{len(all_documents)} chunks")
        print()
    
    print("=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"Total files processed: {len(pdf_files)}")
    print(f"Total chunks uploaded: {total_chunks}")
    print()

    # Final verification
    print("Verifying upload...")
    try:
        final_stats = index.describe_index_stats()
        final_count = final_stats.get('total_vector_count', 0)
        new_vectors = final_count - initial_count
        print(f"  Initial vectors: {initial_count}")
        print(f"  Final vectors: {final_count}")
        print(f"  New vectors added: {new_vectors}")
    except Exception as e:
        print(f"  Could not verify: {e}")
    
    print()
    print("You can now start the chatbot and ask questions about your documents!")
    print()

if __name__ == "__main__":
    try:
        ingest_pdfs()
    except KeyboardInterrupt:
        print("\n\nIngestion cancelled by user.")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
