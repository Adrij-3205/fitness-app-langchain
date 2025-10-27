# db.py

from astrapy import DataAPIClient
from dotenv import load_dotenv
import streamlit as st
import os

load_dotenv()

ENDPOINT = os.getenv("ASTRA_ENDPOINT")
TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")


@st.cache_resource
def get_db():
    client = DataAPIClient(TOKEN)
    db = client.get_database_by_api_endpoint(ENDPOINT)
    return db

db = get_db()

# --- Create Collections with Configuration ---

# 1. Create personal_data (no vectorization)
try:
    db.create_collection("personal_data")
    print("Created 'personal_data' collection.")
except Exception as e:
    # It's okay to pass here, 'personal_data' is simple
    pass

# 2. Create notes (WITH vectorization)
try:
    db.create_collection(
        "notes",
        vectorize={
            "service": "openai",
            "model": "text-embedding-3-small",
            "options": {
                "source": "$vectorize"
            }
        }
    )
    print("Created 'notes' collection with OpenAI vectorization.")
except Exception as e:
    # --- THIS IS THE CHANGE ---
    # We now print the error instead of hiding it.
    print(f"Error creating 'notes' collection: {e}")
    # --- END OF CHANGE ---

    
personal_data_collection = db.get_collection("personal_data")
notes_collection = db.get_collection("notes")