# Personal Fitness Tool (LangChain & Streamlit)

A smart personal fitness assistant built with Streamlit and LangChain. It uses Astra DB for data and vector storage.

## Features

* **Save Personal Profile:** (age, weight, height, etc.)
* **AI Macro Calculator:** Get daily calories, protein, fat, and carbs.
* **Smart AI Chatbot:**
    * **Router:** Classifies questions to use the right tool.
    * **Math Capability:** Internally uses a math tool to answer calculation questions (e.g., "25 * 15?").
    * **RAG:** Uses your personal notes (e.g., "lactose intolerant") to give personalized advice.
* **Vectorized Notes:** Store personal notes in Astra DB.

## How to Run

### 1. Prerequisites

* Python 3.10+
* [Astra DB](https://astra.datastax.com/) (free) account
* [OpenAI API Key](https://platform.openai.com/api-keys)

### 2. Install & Configure

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/fitness-app-langchain.git](https://github.com/YOUR_USERNAME/fitness-app-langchain.git)
    cd fitness-app-langchain
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Create a `.env` file** from `sample.env` and add your keys:
    ```env
    # --- Astra DB Credentials ---
    ASTRA_ENDPOINT=YOUR_DATABASE_ENDPOINT_HERE
    ASTRA_DB_APPLICATION_TOKEN=YOUR_ASTRA_TOKEN_HERE
    
    # --- OpenAI Credentials ---
    OPENAI_API_KEY=YOUR_OPENAI_API_KEY_HERE
    ```

### 3. Run the App

```bash
streamlit run main.py