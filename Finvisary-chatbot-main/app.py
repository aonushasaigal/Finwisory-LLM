import os
import logging
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import FAISS
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Configure logging: output logs to the terminal with a timestamp.
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Reduce pymongo logger verbosity to WARN to suppress heartbeat debug messages.
logging.getLogger("pymongo").setLevel(logging.WARNING)

# Initialize Flask app.
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Load MongoDB-related environment variables.
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

if not MONGO_URI or not DB_NAME or not COLLECTION_NAME:
    logging.error("Missing required environment variables: MONGO_URI, DB_NAME, or COLLECTION_NAME.")
    exit(1)

# Setup MongoDB connection with timeouts to accommodate network variations.
try:
    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=10000,  # Wait up to 10 seconds for connection
        socketTimeoutMS=10000
    )
    client.admin.command('ping')
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]
    logging.info("MongoDB connection successful")
except Exception as e:
    logging.error(f"MongoDB connection failed: {e}")
    exit(1)

# Model setup: Load your tokenizer and fine-tuned model.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    logging.info("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("DeepSeek-R1")
    model = AutoModelForCausalLM.from_pretrained("DeepSeek-R1").to(device)
    logging.info("Model loaded successfully")
except Exception as e:
    logging.error(f"Model loading failed: {e}")
    exit(1)

def preprocess_transactions(transactions):
    """Convert a list of transaction documents into a formatted text block."""
    processed = []
    for txn in transactions:
        try:
            # Process the 'amount' field (it may be a dict from MongoDB)
            amt = txn.get('amount', '0.00')
            if isinstance(amt, dict):
                amount = amt.get('$numberDouble', '0.00')
            else:
                amount = str(amt)
            # Format the date
            date_str = txn.get('date', '1970-01-01')
            formatted_date = datetime.strptime(date_str, '%Y-%m-%d').strftime('%B %d, %Y')
            transaction_type = txn.get('transaction_type', 'transaction')
            currency = txn.get('currency', 'USD')
            category = txn.get('category', 'general')
            payment_method = txn.get('payment_method', 'unknown_method').replace('_', ' ')
            status = txn.get('status', 'unknown')
            processed.append(
                f"On {formatted_date}, {transaction_type} of {currency}{amount} for {category} via {payment_method}. Status: {status}."
            )
        except Exception as e:
            logging.warning(f"Skipping invalid transaction: {e}")
    return "\n".join(processed)

@app.route('/chat', methods=['POST'])
def chat():
    start_time = datetime.now()
    try:
        data = request.get_json()
        logging.debug(f"Request received: {data}")
        user_id = data.get('user_id')
        query = data.get('query')

        if not user_id or not query:
            logging.error("Missing parameters in request")
            return jsonify({"error": "Missing parameters"}), 400

        # Fetch transactions for the user.
        db_fetch_start = datetime.now()
        transactions = list(collection.find(
            {"user_id": user_id},
            {"_id": 0, "date": 1, "transaction_type": 1, "amount": 1,
             "currency": 1, "category": 1, "payment_method": 1, "status": 1}
        ).limit(10))
        db_fetch_end = datetime.now()
        logging.info(f"Fetched {len(transactions)} transactions in {(db_fetch_end - db_fetch_start).total_seconds()} seconds")

        # Preprocess the transactions to generate a financial context block.
        context = preprocess_transactions(transactions)

        # Build the prompt with clear, system-defined instructions.
        prompt = (
            "<|system|>You are a financial assistant. Answer the query using only the transaction data provided below. "
            "Do not invent any details not present in the data. If the requested information is missing, simply respond with "
            "'I don't have that information.'\n\n"
            f"Transaction Data:\n{context}\n\n"
            f"<|user|>{query}</s><|assistant|>"
        )
        logging.debug(f"Built prompt: {prompt}")

        # Tokenize the prompt.
        tokenization_start = datetime.now()
        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
        tokenization_end = datetime.now()
        logging.info(f"Tokenization completed in {(tokenization_end - tokenization_start).total_seconds()} seconds")
        attention_mask = inputs.get("attention_mask", None)

        # Generate model output using beam search (deterministic output).
        logging.info("Starting model generation with beam search...")
        generation_start = datetime.now()
        outputs = model.generate(
            inputs.input_ids,
            attention_mask=attention_mask,
            max_new_tokens=200,
            num_beams=5,
            repetition_penalty=1.3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        generation_end = datetime.now()
        logging.info(f"Model generation completed in {(generation_end - generation_start).total_seconds()} seconds")

        response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract assistant response.
        response_text = response_text.split("<|assistant|>")[-1].strip()
        response_text = response_text.replace("</think>", "").replace("</s>", "")
        total_time = (datetime.now() - start_time).total_seconds()
        logging.info(f"Total request processing time: {total_time} seconds")
        return jsonify({"response": response_text})
    except Exception as e:
        logging.error(f"Error processing request: {e}", exc_info=True)
        return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    logging.info("Starting Flask server on port 3009...")
    app.run(host='0.0.0.0', port=3009, debug=True)