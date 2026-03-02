"""Flask API for Indus College RAG Chatbot."""

from flask import Flask, request, jsonify, render_template
from rag_pipeline import RAGPipeline
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, 
            template_folder="../templates",
            static_folder="../frontend")

# Lazy initialization
rag_pipeline = None

def get_rag_pipeline():
    """Initialize RAG pipeline on first use."""
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline


@app.route("/")
def index():
    """Serve the chatbot interface."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """Handle chat requests."""
    try:
        data = request.get_json()
        
        if not data or "query" not in data:
            return jsonify({"error": "Missing 'query' in request body"}), 400
        
        query = data["query"].strip()
        
        if not query:
            return jsonify({"error": "Query cannot be empty"}), 400
        
        # Get response from RAG pipeline
        pipeline = get_rag_pipeline()
        response = pipeline.query(query)
        
        return jsonify({
            "success": True,
            "response": response['answer'],
            "sources": response.get('sources', [])
        })
    
    except Exception as e:
        print(f"Error in /api/chat: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "service": "Indus College Chatbot"})


if __name__ == "__main__":
    print("🎓 Starting Indus College Chatbot...")
    print("📍 Open: http://localhost:5000")
    print("⚡ Press Ctrl+C to stop\n")
    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
