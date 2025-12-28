# Recommender Desktop – Field Example Generator (PyQt6 + Flask)

A lightweight desktop app to generate, review, and save valid/invalid input examples for form fields. It provides:
- A PyQt6 GUI (Persian-friendly UI) to configure LLM access and manage examples
- A background Flask API server for chat and test-case generation
- Local saving of generated examples as JSON under `generated_examples/run_<timestamp>`

## Features
- Generate 5 valid and 5 invalid examples for a given field using an LLM
- Review examples, accept/reject, and regenerate only rejected ones
- Save current examples to JSON with timestamped filenames
- Chat with the LLM using the current examples as context
- REST endpoints: `/chat` and `/generate_test_cases`

## Requirements
- Python 3.10+ (Windows recommended)
- Dependencies in `requirements.txt`:
  - `PyQt6` – GUI
  - `Flask`, `flask-cors` – API server
  - `openai` – OpenAI-compatible client (used for local/OpenRouter/Cerebras endpoints)

## Install
```powershell
# From the project root
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```powershell
python main.py
```
- The GUI launches and the Flask server starts in the background on `http://127.0.0.1:5050`.
- A new run folder is created under `generated_examples/run_<YYYYMMDD_HHMMSS>`.

## LLM Configuration (in the app)
In the top "LLM Settings" panel:
- Service: `local` (Ollama), `openrouter`, or `cerebras`
- Token: API key for the chosen service
- Click "Configure" to enable generation/chat

### Local (Ollama)
- Install and run Ollama, which provides an OpenAI-compatible API at `http://localhost:11434/v1`.
- In the app choose `local`. The app uses model `llama3.1` by default.

### OpenRouter
- Obtain an OpenRouter API key and set service to `openrouter`.

### Cerebras
- Use your Cerebras API key and set service to `cerebras`.

> Note: The app relies on the `openai` Python package to speak to OpenAI-compatible endpoints using `base_url`. Without a valid configuration, LLM features will be disabled.

## API Endpoints
The GUI starts the API on `http://127.0.0.1:5050`.

### POST /chat
Request:
```json
{ "message": "Hello" }
```
Response:
```json
{ "reply": "..." }
```
PowerShell example:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5050/chat -ContentType "application/json" -Body (@{ message = "Hello" } | ConvertTo-Json)
```

### POST /generate_test_cases
Generates a CSV of combinations using saved JSON bundles. If there are fewer combinations than requested and the LLM is configured, the app will generate additional examples to reach the target.

Body JSON:
```json
{
  "output_csv_path": "generated_examples/test_cases.csv",
  "source_dir": "generated_examples/run_20251226_133834",
  "num_test_cases": 50,
  "filter_fields": ["username", "email"]
}
```
Response:
```json
{
  "status": "success",
  "headers": ["username", "email"],
  "count": 50,
  "path": "generated_examples/test_cases.csv",
  "generated_extra": true
}
```
PowerShell example:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5050/generate_test_cases -ContentType "application/json" -Body (@{
  output_csv_path = "generated_examples/test_cases.csv";
  source_dir = "generated_examples/run_20251226_133834";
  num_test_cases = 50;
  filter_fields = @("username", "email");
} | ConvertTo-Json)
```

## Data Output
- Saved examples: `generated_examples/run_<timestamp>/<field_name>_<timestamp>.json`
- Generated CSV: path defined by `output_csv_path` in the API call

## Troubleshooting
- If "Configured" status does not appear after clicking Configure, verify your service selection and token.
- Ensure your local endpoint (e.g., Ollama) is running and reachable.
- If CSV generation reports no bundles, confirm `source_dir` contains JSON files produced by the app.

## Notes
- The GUI labels are in Persian; functionality works regardless of the language of examples.
- This project is intended for local, small-scale workflows.
