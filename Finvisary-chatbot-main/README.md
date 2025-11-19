# Finvisary Chatbot

## Project Overview
Finvisary is a Flask-based financial advisory chatbot designed to help users query and analyze their transaction data stored in MongoDB. Leveraging a fine-tuned transformer-based language model (e.g., DeepSeek-R1), the chatbot interprets user requests and generates human-like responses, offering personalized insights.

## Key Features
- **Transaction Retrieval**: Fetches and formats the latest transactions for a given user.
- **Natural Language Interface**: Understands user queries in plain English and responds conversationally.
- **Model Integration**: Uses a causal language model (DeepSeek-R1 or similar) for response generation.
- **Extensible Architecture**: Easily swap in different models or data sources.
- **CORS Enabled**: Supports cross-origin HTTP requests for integration with web front-ends.

## Architecture
1. **Flask API** (`app.py`):  
   - Exposes a `/chat` endpoint that accepts POST requests.  
   - Orchestrates data fetch, preprocessing, and model inference.
2. **Database** (MongoDB):  
   - Stores transaction documents keyed by `user_id`.  
3. **Model Layer**:  
   - Preprocesses transaction data into a prompt.  
   - Feeds prompt to the transformer model for response.

## Prerequisites
- Python 3.8+
- MongoDB Atlas or local instance
- (Optional) GPU-enabled PyTorch & FAISS

## Installation
```bash
git clone https://github.com/<your-username>/finvisary-chatbot.git
cd finvisary-chatbot
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your MongoDB credentials
```

## Running the Service
```bash
python app.py
```
By default, the API listens on `http://127.0.0.1:5000`.


## Jupyter Notebook
The `Finvisary_Chatbot.ipynb` notebook demonstrates:
- Sample transactions ingestion.
- Example chatbot queries and outputs.
- Data exploration scripts.


## Future Improvements
- Add user authentication and session management.
- Integrate additional data sources (e.g., credit scores).
- Deploy on Docker and Kubernetes for scaling.
- Implement frontend interface (React/Vue).

