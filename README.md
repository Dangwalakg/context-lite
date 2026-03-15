# ContextLayer Lite + DecisionOS

A Streamlit prototype demonstrating how structured personal context improves AI responses compared to generic answers.

## Features

- **Profile Setup** – Enter sleep, commute, energy, work hours, and goals
- **Daily Logs** – Plain-text daily log entries stored in JSON
- **Context Engine** – Keyword-based rule engine that selects relevant context for each question
- **DecisionOS** – Rule-based bottleneck detection (sleep deficit, overcommitment, etc.)
- **Side-by-Side Comparison** – Generic vs. context-aware AI responses displayed together

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set your OpenAI API key
export OPENAI_API_KEY="your-key-here"

# Run the app
streamlit run app.py
```

## Tech Stack

- Python, Streamlit, OpenAI API
- JSON file storage (no database)
- Single-user prototype
