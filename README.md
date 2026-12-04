# Fact2Track

Fact2Track transforms factual source material into original educational lyrics. It is designed to measure information preservation rather than assuming that fluent lyrics are accurate.

The project compares two approaches:

1. **Direct baseline:** generates lyrics from the source text.
2. **Fact-guided generation:** extracts traceable facts first, then gives those facts and the source text to the lyric generator.

Both approaches are evaluated using the same source facts and transparent diagnostic scores.

## How It Works

The pipeline is:

1. Validate the source text, style, length, and generation mode.
2. Normalize whitespace and split the source into sentences with IDs such as `S1` and `S2`.
3. Extract a compact list of facts. Each fact stores its text and the source sentence IDs that support it.
4. Generate original lyrics in pop, rap, or folk style.
5. Evaluate fact coverage and possible unsupported claims.
6. Display the lyrics, reference facts, source sentences, and evaluation estimates.

When no LLM credentials are configured, fact extraction uses a deterministic sentence-based fallback and generation uses a local placeholder provider. This makes the core pipeline testable without network access, but the placeholder does not produce real lyrics.

## Project Structure

```text
fact2track_project/
├── app.py                         # Streamlit interface
├── modules/
│   ├── input_handler.py           # Input validation and PipelineInput
│   ├── text_preprocessor.py       # Conservative cleanup and sentence IDs
│   ├── fact_extractor.py          # Fact schema, validation, and fallback
│   ├── llm_provider.py            # Provider interface and HTTP adapter
│   ├── lyric_generator.py         # Direct and fact-guided prompts
│   ├── evaluator.py               # Coverage and unsupported-claim estimates
│   └── result_formatter.py         # Serializable result assembly
├── tests/test_core.py             # Core pytest tests
├── requirements.txt               # Optional runtime and test dependencies
└── .env.example                   # Provider configuration template
```

## Setup

Python 3.10 or newer is recommended. The core modules use only the Python standard library.

The web interface and automated tests use the packages listed in `requirements.txt`. They are not installed automatically by this project. Install them in a virtual environment when you are ready:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Google Gemini API

Because your key is from Google AI Studio, use Gemini's native API settings:

```text
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.8-flash
LLM_ENDPOINT=https://generativelanguage.googleapis.com/v1beta
```

Do not paste the key into this README or commit it. The key that was previously placed in `.env.example` is exposed and must be revoked or regenerated in Google AI Studio.

You can configure the values in a local `.env` file by copying `.env.example`, then adding only your new key:

```text
LLM_PROVIDER=gemini
LLM_API_KEY=your-new-gemini-api-key
LLM_MODEL=gemini-3.8-flash
LLM_ENDPOINT=https://generativelanguage.googleapis.com/v1beta
```

The application loads `.env` when `python-dotenv` is installed. Alternatively, set the same values in PowerShell:

```powershell
$env:LLM_PROVIDER = "gemini"
$env:LLM_API_KEY = "your-new-gemini-api-key"
$env:LLM_MODEL = "gemini-3.8-flash"
$env:LLM_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
```

The code also retains support for OpenAI-compatible services by setting `LLM_PROVIDER=openai`, an appropriate model, and a chat-completions endpoint.

### Groq API

Groq uses the OpenAI-compatible provider adapter in this project. Create a Groq API key, then use a local `.env` file with:

```text
LLM_PROVIDER=groq
LLM_API_KEY=your-new-groq-api-key
LLM_MODEL=llama-3.3-70b-versatile
LLM_ENDPOINT=https://api.groq.com/openai/v1/chat/completions
```

If that model is not available in your Groq account, choose a currently supported chat model from the Groq console and replace only `LLM_MODEL`. Do not reuse or commit a Gemini key.

## Run the Application

After installing the optional dependencies, start the Streamlit interface from the project directory:

```powershell
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`. Paste a short source passage, choose the style and target length, select `fact-guided`, and press **Generate**. The first request uses the configured provider and may consume quota.

Enter source text, choose a style and target length, select either `direct` or `fact-guided`, and press **Generate**. The interface shows the lyrics beside the extracted facts and then reports the evaluation estimates.

## Test the Project

### With pytest

After installing `pytest`:

```powershell
python -m pytest -q
```

The tests cover sentence identifiers, fact-to-source traceability, missing-fact scoring, unsupported-claim handling, and empty-input validation.

### Without installing anything

Compile the source files:

```powershell
python -m compileall -q modules app.py
```

Run a dependency-free smoke test:

```powershell
python -c "from modules.fact_extractor import extract_facts; facts = extract_facts('Mars is a planet. It has two moons.'); assert facts[1].source_sentence_ids == ['S2']; print('core smoke check passed')"
```

The Streamlit application itself cannot start until Streamlit is installed, but importing the core modules and running their fallback pipeline does not require third-party packages.

## Evaluation Notes

**Fact coverage** is the proportion of reference facts whose important words are found in the lyrics.

**Unsupported-claim rate** is the proportion of lyric lines with no meaningful word overlap with the source text.

These are lightweight lexical estimates. They can miss paraphrases, misunderstand negation, and confuse word overlap with actual entailment. They are not proof of correctness and should be reviewed manually for a serious evaluation.

The project should compare both modes on the same manually checked source set and report model settings, failures, missing facts, distorted facts, and unsupported claims.

## Limitations and Scope

- The MVP generates text, not singing or musical audio.
- The fallback provider is a placeholder, not a creative language model.
- Hosted providers may have changing quotas, costs, privacy policies, and terms.
- Source material should not contain confidential information when sent to a hosted API.
- A small evaluation set cannot establish that fact-guided generation is always better.
