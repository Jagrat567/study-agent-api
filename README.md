# study-agent-api

An AI agent that studies a PDF, served as an API with FastAPI and packed with Docker. Built with the Gemini API and Chroma.

## What it can do
- Search the PDF
- Solve math
- Save notes

## Run with Docker
1. Create `.env` with `GEMINI_API_KEY=your-key` (no quotes or spaces)
2. Build:
   ```bash
   docker build -t study-agent .
   ```
3. Run:
   ```bash
   docker run -p 8000:8000 --env-file .env study-agent
   ```
4. Open `http://127.0.0.1:8000/docs`

## API
`POST /ask`

```json
{ "text": "What are the two stages of RAG?" }
```

Returns:

```json
{ "answer": "..." }
```

Errors: `400` for an empty question, `503` if the AI service is busy.