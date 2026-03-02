# Data Folder

Place your PDF files here for ingestion into the chatbot.

## How to Use

1. Copy your PDF files into this folder
2. Run the ingestion script: `python ingest_data.py`
3. The PDFs will be processed and stored in Pinecone
4. Start chatting with your documents!

## Example

```
data/
  ├── Computer_Architecture_Lecture_1.pdf
  ├── COA_Chapter_2.pdf
  └── Processor_Design_Notes.pdf
```

After adding files, run from the root directory:
```powershell
python ingest_data.py
```
