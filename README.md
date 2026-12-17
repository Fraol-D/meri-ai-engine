# Meri AI Engine

Interpretation service for [Meri](https://github.com/Fraol-D) (መሪ), a voice-first assistant for small businesses.

The Meri backend is the source of truth. This service only reads one utterance and returns a typed interpretation. It does **not** persist business data, call the Meri backend, call Voxide, calculate business metrics, or record events.

The client decides whether to ask a follow-up question, ask the user to confirm, call `/events`, or call `/query`.

## What it returns

`POST /interpret` returns one of four results.

### Event

Enough information for a backend event. The service does not confirm or record it.

```json
{
  "type": "create_event",
  "event_type": "sale",
  "data": {
    "item": "shirts",
    "quantity": 5,
    "amount": 4500,
    "currency": "ETB"
  }
}
```

`event_type` is `sale`, `expense`, `purchase`, `inventory_adjustment`, `customer_debt`, or `debt_payment`. `data` uses the fields the Meri `POST /api/v1/events` contract accepts:

- Credit and partial-payment sales (`on credit`, `on tab`, `will pay later`, `owes the rest`, `ዱቤ`/`በዱቤ`, `paid 600 and owes 400`) emit `event_type: "sale"` with optional `paid_amount` (`0 <= paid_amount <= amount`). When unpaid (`amount - paid_amount > 0`), `customer` is required; if omitted, the engine asks who owes the remaining balance with `missing_fields: ["customer"]`.
- Customer repayments (`paid me`, `paid back`, `settled`, `repaid`, `ከፈለኝ`/`መለሰ`) emit `event_type: "debt_payment"` with required `customer` and `amount`, default `currency: "ETB"`, and optional `date` and `note`.
- Plain debts without a sale (`Abebe owes me 300`) stay `customer_debt`.

### Update Event

Emitted only when `context.recent_event` is supplied and the user's message corrects that recent record (e.g. `"no, I meant 4"`, `"actually 600 each"`, `"the total was 2000"`, `"it was Abebe"`, `"አይ 4 ነው"`). Complete new events and queries still return `create_event` or `query`.

```json
{
  "type": "update_event",
  "event_id": "evt-1",
  "event_type": "sale",
  "data": {
    "item": "shirts",
    "quantity": 4,
    "amount": 2000,
    "currency": "ETB"
  },
  "changes": {
    "quantity": {"from": 3, "to": 4},
    "amount": {"from": 1500, "to": 2000}
  },
  "message": "Updated quantity from 3 to 4 and amount from 1500 to 2000 ETB."
}
```

### Query

The user's question is preserved. The answer is not calculated.

```json
{
  "type": "query",
  "query": "How much did I sell today?"
}
```

### Clarification

A required or ambiguous field is missing. The question says what to add. Vague words such as "some" or "a few" are never turned into numbers.

```json
{
  "type": "clarification",
  "question": "Is 900 birr the total for all five shirts, or 900 birr per shirt?",
  "missing_fields": ["amount_scope"]
}
```

Price scope is not guessed. "900 birr" with a quantity is a clarification. "900 birr total" is the transaction amount. "900 birr each" is a unit price, and the only multiplication this service does is `quantity × unit price`.

`birr`, `ETB`, and `Ethiopian birr` become `ETB`. A currency the user did not name is left out. A different currency the user did name is kept. `today` and `tonight` are omitted from `data.date` so the backend can apply its business date. A concrete calendar date is kept, including when the same sentence also says today. Relative dates such as "yesterday" are not converted to today.

## Local setup

Requires Python 3.11+.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

## Environment variables

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | No | empty | Gemini API key, used only on the server. Recognized English patterns work without it. |
| `GEMINI_MODEL` | No | `gemini-3.1-flash-lite` | Model id for unrecognized phrasing. This default supports structured JSON on the free tier. |
| `GEMINI_FALLBACK_MODEL` | No | `gemini-2.5-flash` | Fallback model id tried once if the primary model exhausts retries (or lacks budget for another primary retry) on transient errors. Defaults to `gemini-2.5-flash` when unset or blank; set to `none`, `off`, or `disabled` (case-insensitive) to disable. Ignored when equal to the primary model. |
| `GEMINI_VOICE_API_KEY` | No | falls back to `GEMINI_API_KEY` | Optional Gemini API key for `POST /transcribe`. Falls back to `GEMINI_API_KEY` when unset or blank. |
| `GEMINI_VOICE_MODEL` | No | `GEMINI_MODEL` | Optional model id override for `POST /transcribe`. Defaults to `GEMINI_MODEL` when unset or blank. |
| `GEMINI_TIMEOUT_SECONDS` | No | `30` | Per-attempt provider timeout cap in seconds (each attempt gets at least `10` seconds). |
| `GEMINI_TOTAL_BUDGET_SECONDS` | No | `25` | Optional total retry budget in seconds across primary attempts and fallback. |
| `CORS_ORIGINS` | No | `http://localhost:3000,https://voice-first-business-assistant.vercel.app` | Comma-separated browser origins for CORS. No credentials. |

The key is read from the environment or from a git-ignored `.env`. It is never returned to the client.

Without `GEMINI_API_KEY`, an utterance the English rules do not recognize returns a clarification. The service does not invent a model response.

## Run

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Render uses `render.yaml`. The service listens on `0.0.0.0` and `$PORT`. Set `GEMINI_API_KEY` in the Render dashboard if unrecognized phrasing should call Gemini. Leave it empty to run the English rules only. `CORS_ORIGINS` defaults to the local frontend and the production Vercel app.

Health check (this does not call the model):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

```json
{"status": "ok"}
```

Interpret:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/interpret -ContentType "application/json" -Body '{"text":"I sold five shirts for 900 birr total.","language":"en"}'
```

`language` defaults to `en`. `business_id` is not required. English is the supported MVP language.

A follow-up to a clarification can include the original utterance in `context`. The service does not store it.

```json
{
  "text": "1000 birr",
  "language": "en",
  "context": {
    "original_text": "I sold five shirts",
    "previous_result": {
      "type": "clarification",
      "missing_fields": ["amount"]
    }
  }
}
```

`text` remains the user's answer. Requests without `context` are unchanged. The text block the current frontend already sends (`Original user statement`, `Clarification question`, `Missing fields`, `User clarification answer`) is read the same way.

For follow-up corrections of the most recently saved event in a chat session, callers can pass `context.recent_event` (`id`, `event_type`, and optional event fields such as `item`, `quantity`, `amount`, `unit_price`, `currency`, `customer`, `paid_amount`, `date`). Invalid `recent_event` payloads are ignored without failing the request.

### Status codes

| Situation | Status |
| --- | --- |
| Health, or a valid interpret request | 200 |
| Missing or invalid JSON body | 422 |
| Provider cannot be reached | 503 |
| Provider returns an unusable payload after one retry | 502 |
| Unexpected server error | 500 |

Error bodies for `/interpret` are `{"detail": "..."}`. They do not include provider payloads or credentials.

### Voice transcription (`POST /transcribe`)

Fallback speech-to-text endpoint for short English audio clips when the frontend's primary voice widget is unavailable.

- Content type: `multipart/form-data`
- Required file field: `audio`
- Optional form field: `duration_ms` (must be `> 0` and `<= 60000` when provided)
- Allowed audio MIME types: `audio/webm`, `audio/ogg`, `audio/mp4`, `audio/mpeg`, `audio/wav`, `audio/x-wav` (codec parameters such as `audio/webm;codecs=opus` are stripped before validation)
- Maximum upload size: 5 MB

Example response (`200`):

```json
{"text": "I sold five shirts for 900 birr total."}
```

If there is no intelligible speech, returns `200` with `{"text": ""}`.

#### `/transcribe` status codes

| Situation | Status | Body |
| --- | --- | --- |
| Valid audio clip transcribed | 200 | `{"text": "..."}` |
| Empty file, unsupported content type, or invalid `duration_ms` | 400 | `{"error": "invalid_audio"}` |
| Audio clip larger than 5 MB | 413 | `{"error": "audio_too_large"}` |
| Missing Gemini API key or provider failure after retries | 503 | `{"error": "transcription_unavailable"}` |

## Provider

One provider is implemented: Gemini via the `google-genai` SDK, behind `LLMProvider`. The default model is `gemini-3.1-flash-lite`. The model is asked for the `LLMRaw` JSON schema. That JSON is validated with Pydantic, then checked against the source text.

The model is not the only safety check. After any model output, the service rejects unsupported event types, non-positive amounts, zero inventory changes, invented numbers, vague quantities, and an unresolved price scope.

Recognized English sales, purchases, expenses, debts, inventory notes, and questions are interpreted by deterministic rules so those cases do not depend on a live model call.

## Tests

```powershell
pytest
ruff check .
```

## Architecture

```text
utterance
  -> English rules, when the speech act is recognized
  -> otherwise Gemini structured output
  -> Pydantic validation
  -> semantic checks and normalization
  -> InterpretationResult
```

```text
app/
  main.py                  # app factory
  config.py                # environment
  api/routes.py            # GET /health, POST /interpret, POST /transcribe
  schemas/                 # public request and response models
  interpreter/             # rules, prompts, normalization, validation
  llm/                     # provider interface and Gemini client
tests/
```

This process has no database, queue, cache, ORM, MCP server, LangChain agent, or HTTP client for the Meri backend or Voxide.

## Limitations

This is an MVP interpreter, not a production service.

- There is no authentication, rate limit, or audit log.
- English rules cover the bookkeeping phrases in the test suite. Other wording is sent to Gemini only when `GEMINI_API_KEY` is set, and that live path is not part of the automated tests.
- Amharic and other languages are accepted in the `language` field but are not parsed by the rules. Without a provider key they return a clarification.
- Each request is stateless. There is no conversation store. After a clarification, send `context.original_text` with the user's answer in `text`, or send the original utterance and the answer in one string. `I sold five shirts for 900 birr. Each.` still works. `Each.` or `Total.` alone does not create an event. A price given for the first time ("I sold five shirts" then "1000 birr") is the transaction total. A price already next to a quantity ("five shirts for 1000 birr") stays ambiguous until the answer says total or each. A complete new utterance wrapped into a pending clarification, such as "I just sold 5 shirts for 1000 birr each", is interpreted on its own.
- `today` and `tonight` are not stored and do not ask for a date. The backend applies its business date when `data.date` is omitted. An explicit calendar date in the same utterance is kept.
- Relative dates such as yesterday, last week, last year, and two days ago are not calculated and are not dropped. The response asks for a concrete `YYYY-MM-DD` date instead of guessing or using today.
- An explicit correction replaces the value it states. "No, I sold 20 shoes, and they were 2000 birr each" overrides an earlier quantity and unit price. "quantity is 20" and "price is 2000 birr each" do the same for one field. A stated currency replaces the earlier one. A price correction that names no currency keeps the earlier currency. "No, that is wrong" asks for a replacement and does not keep the rejected sale. A later number without that language does not replace an earlier quantity or price.
- The service never says an event was recorded.
