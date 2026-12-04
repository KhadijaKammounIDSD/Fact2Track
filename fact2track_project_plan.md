# Fact2Track --- Turn Source Material into Songs You Can Learn From

## 1. Project concept

**Fact2Track** is an NLP and Generative AI application that transforms a
factual source text into an original song or rap while aiming to
preserve the source's key information.

A user provides a short article, lesson, science explanation, historical
passage, or other text. The system identifies the important facts,
generates lyrics guided by those facts, and checks how much of the
source information is preserved and whether the lyrics introduce
unsupported claims.

Unlike a purely creative song generator, Fact2Track is designed to make
factual preservation measurable. The project will compare two
approaches:

1.  **Direct generation baseline:** ask an LLM to turn the source text
    directly into lyrics.
2.  **Fact-guided generation:** extract key facts first, then generate
    lyrics from the source and the fact list.

The project evaluates whether the fact-guided approach improves factual
coverage and reduces unsupported claims. It does not assume that a
generated song is accurate just because it sounds fluent.

### Target users and use cases

-   Students who want to revise a topic in a memorable format.
-   Teachers who want an alternative way to present factual material.
-   Users who want a short song based on a news or science article.

### Minimum viable product (MVP)

The MVP should: - Accept pasted text, with an optional upload of a
plain-text file. - Let the user choose a style (for example, pop, rap,
or folk) and a target length. - Extract a compact list of key facts from
the source. - Generate original lyrics based on those facts. - Display
the source facts alongside the lyrics so users can inspect what was
intended to be preserved. - Evaluate the lyrics for fact coverage and
potential unsupported claims. - Provide a baseline mode for
comparison. - Run locally on a computer with 8 GB RAM, using either a
free API where available or an optional lightweight local model.

**Out of scope for the MVP:** actual singing or music composition,
album-art generation, lyric scraping, fine-tuning a model, and a complex
user account system. Text-to-speech may be added only if the core
pipeline is finished early; standard TTS speaks rather than truly sings.

## 2. System architecture

### High-level pipeline

``` text
                       ┌─────────────────────────┐
                       │ User: source text       │
                       │ style + target length   │
                       └────────────┬────────────┘
                                    ▼
                       ┌─────────────────────────┐
                       │ Streamlit interface     │
                       │ validation + controls   │
                       └────────────┬────────────┘
                                    ▼
                       ┌─────────────────────────┐
                       │ Text preprocessing      │
                       │ clean + split into      │
                       │ sentences/passages      │
                       └────────────┬────────────┘
                                    ▼
                       ┌─────────────────────────┐
                       │ Key-fact extraction     │
                       │ facts + source spans    │
                       └────────────┬────────────┘
                                    ▼
                       ┌─────────────────────────┐
                       │ Generation strategy     │
                       │                          │
                       │ A. Direct baseline       │
                       │ B. Fact-guided lyrics    │
                       └────────────┬────────────┘
                                    ▼
                       ┌─────────────────────────┐
                       │ Factuality evaluation   │
                       │ fact coverage + claim   │
                       │ support checks          │
                       └────────────┬────────────┘
                                    ▼
                       ┌─────────────────────────┐
                       │ Results                 │
                       │ lyrics + facts + scores │
                       │ caveats + source text   │
                       └─────────────────────────┘
```

### Component responsibilities

1.  **Interface:** collects the source text, style, length, and
    generation mode; displays the lyrics, extracted facts, and
    evaluation results.
2.  **Preprocessing:** normalizes whitespace, removes empty lines,
    segments the text, and enforces a reasonable input-length limit.
3.  **Fact extraction:** produces a concise list of atomic, checkable
    facts. Each fact should retain a link to its supporting sentence or
    passage in the source.
4.  **Lyric generation:** calls an LLM with a clear prompt, requested
    style and length, and either the source alone or the extracted facts
    plus source text.
5.  **Evaluation:** checks whether each reference fact is expressed in
    the lyrics and flags generated claims that do not appear to be
    supported by the source.
6.  **Results assembly:** presents the lyrics and diagnostic
    information. Scores must be described as estimates, not proof of
    correctness.

### Recommended technology stack

  -------------------------------------------------------------------------
  Need                    Recommended option        Notes
  ----------------------- ------------------------- -----------------------
  Language                Python 3.10 or newer      Use one consistent
                                                    Python version across
                                                    both teammates.

  UI                      Streamlit                 Quick local web
                                                    interface.

  Text processing         Python standard library;  Start with simple
                          optionally spaCy          sentence splitting; add
                                                    spaCy only if useful.

  LLM access              Provider adapter          Choose a currently
                                                    available free API or a
                                                    local model; do not
                                                    hard-code the
                                                    application to one
                                                    provider.

  Optional local LLM      Ollama or llama.cpp       Use a small quantized
  runtime                                           instruction model
                                                    suitable for available
                                                    RAM. Performance and
                                                    memory use depend on
                                                    the model and context
                                                    size.

  Semantic similarity     `sentence-transformers`   Useful for matching
  (optional)              with a small model        paraphrased facts, but
                                                    adds a model download
                                                    and RAM use.

  Evaluation data         JSON or CSV               Store source texts,
                                                    manually checked facts,
                                                    and expected answers.

  Tests                   `pytest`                  Test preprocessing,
                                                    output structure, and
                                                    scoring.

  Configuration           `python-dotenv`           Store API keys in
                                                    `.env`, never in source
                                                    code.

  Version control         Git + GitHub/GitLab       Separate feature
                                                    branches and review
                                                    changes before merging.
  -------------------------------------------------------------------------

The application should support at least one route that works on an 8 GB
RAM computer. For that reason, use an API-backed LLM as the easiest
initial route when a suitable free tier is available, and keep the
local-model route optional. Free API quotas, model availability, rate
limits, and provider terms can change; verify these before committing to
a provider. Never assume that a free tier is unlimited.

## 3. Modules and proposed project structure

``` text
fact2track/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── modules/
│   ├── input_handler.py
│   ├── text_preprocessor.py
│   ├── fact_extractor.py
│   ├── llm_provider.py
│   ├── lyric_generator.py
│   ├── evaluator.py
│   └── result_formatter.py
├── data/
│   ├── sample_sources.json
│   └── evaluation_set.json
├── tests/
│   ├── test_preprocessing.py
│   ├── test_fact_schema.py
│   └── test_evaluator.py
└── outputs/                 # optional; generated files should be ignored by Git
```

### Module specifications

#### `input_handler.py`

-   Validate that the source text is not empty.
-   Check the input length and show a helpful error if it exceeds the
    configured limit.
-   Validate the selected style and length options.
-   Return a consistent input object to the pipeline.

#### `text_preprocessor.py`

-   Normalize whitespace and line breaks.
-   Split the source into sentences or short passages.
-   Preserve sentence identifiers so extracted facts can be traced back
    to source text.
-   Avoid aggressive cleaning that could remove dates, numbers, names,
    or negations.

#### `fact_extractor.py`

-   Ask the configured LLM to extract a manageable number of atomic
    facts from the source.
-   Require structured output, such as JSON objects with `fact_id`,
    `fact`, and `source_sentence_ids`.
-   Validate the JSON schema and reject or retry malformed output.
-   Check that each cited sentence identifier exists.
-   Keep the source text available for later checking; do not treat
    model-generated facts as verified ground truth.

Example fact record:

``` json
{
  "fact_id": "F1",
  "fact": "Photovoltaic cells convert light into electrical energy.",
  "source_sentence_ids": ["S2"]
}
```

#### `llm_provider.py`

-   Provide one consistent interface for making model calls.
-   Keep provider-specific API code separate from prompts and
    application logic.
-   Read API keys from environment variables.
-   Handle timeouts, rate limits, empty responses, and provider errors.
-   Offer a local-model adapter if time and hardware permit.
-   Never silently fabricate a result when a provider fails; show a
    clear error or retry option.

#### `lyric_generator.py`

Implement two modes:

-   **Direct baseline:** generate lyrics from the original source text.
-   **Fact-guided mode:** generate lyrics using the original source and
    the extracted fact list.

Both modes should use the same model, style, and approximate length
settings so the comparison is reasonably fair. The prompt should ask for
original lyrics, preserve factual meaning, avoid adding specific facts
not supported by the source, and use a requested format such as verse
and chorus. The model may still make mistakes, so evaluation remains
necessary.

#### `evaluator.py`

Use a transparent, testable evaluation procedure.

Minimum metrics: - **Fact coverage:** proportion of the reference facts
judged to be preserved in the lyrics. - **Unsupported-claim rate:**
proportion of checkable claims in the lyrics judged unsupported by the
source. - **Constraint adherence:** whether the output follows requested
style labels, approximate length, and output structure.

For the first version, manually review each fact in a small test set and
record whether it is preserved. An optional semantic-similarity model
can help identify candidate matches, but similarity alone does not prove
entailment or factual correctness. If an LLM judge is used, label its
output as an automated estimate and validate a sample manually.

Suggested formulas:

``` text
Fact coverage =
  number of reference facts preserved / total reference facts

Unsupported-claim rate =
  number of checkable lyric claims unsupported by source
  / total checkable claims identified in lyrics
```

If the denominator is zero, report the metric as not applicable rather
than dividing by zero. Document the annotation rules and report results
for both generation modes on the same test set.

#### `result_formatter.py`

-   Present the generated lyrics, extracted facts, and evaluation
    summary.
-   Show the source sentence associated with each extracted fact.
-   Display warnings for missing facts or potentially unsupported
    claims.
-   Clearly explain that automatic scores are estimates and should be
    checked.

#### `app.py`

-   Provide the Streamlit page and connect the modules.
-   Let users select the generation mode, style, and approximate length.
-   Show progress and friendly error messages.
-   Display the baseline and fact-guided outputs side by side when both
    are requested.

## 4. Requirements and setup

### Hardware and runtime

-   Computer with 8 GB RAM.
-   Python 3.10+.
-   Internet connection if using a hosted API.
-   No dedicated GPU required for the API-backed route.
-   For local inference, use a small quantized instruction model and
    conservative context/output limits. An 8 GB machine may need to
    close other applications; exact feasibility depends on the operating
    system, model size, quantization, and runtime.

### Suggested dependencies

Start with a small `requirements.txt`:

``` text
streamlit
python-dotenv
requests
pytest
```

Add a provider SDK only after choosing and testing the provider. Add
`sentence-transformers` only if semantic matching is needed; it may pull
in PyTorch and increase installation size and RAM usage. A local runtime
such as Ollama is installed separately and is not itself a Python
package dependency.

### Configuration

Create `.env.example`:

``` text
LLM_PROVIDER=your_provider
LLM_API_KEY=
LLM_MODEL=
```

Copy it to `.env` and fill in the values for the selected provider. Keep
`.env` in `.gitignore`. For local inference, configure the adapter to
use the local runtime and do not require an API key.

### Privacy and reliability

-   Do not upload sensitive or confidential source material to a hosted
    API.
-   Review the selected provider's data handling, rate limits, and
    terms.
-   Provide a clear error if the service is unavailable.
-   Cache only when appropriate and make cached content easy to clear.
-   Use public-domain, openly licensed, or otherwise permitted source
    texts for examples and evaluation.
-   Generate original lyrics rather than copying lyrics from existing
    songs.

## 5. Evaluation plan

Prepare a small evaluation set before tuning prompts. A realistic
student project can begin with approximately 20--30 short source texts
from a few subject areas, with a manually reviewed list of key facts for
each. The exact dataset size should fit the available time and be
reported honestly.

For every source: 1. Select and verify the key facts from the original
text. 2. Generate lyrics with the direct baseline. 3. Generate lyrics
with the fact-guided pipeline. 4. Score both outputs using the same
criteria. 5. Manually inspect a sample of the automated decisions. 6.
Compare aggregate results and discuss failure cases.

Report: - Mean fact coverage. - Mean unsupported-claim rate. -
Constraint adherence. - A few examples of missing, distorted, or
correctly preserved facts. - API/model settings and any failures or
retries.

Do not claim that the fact-guided method is better before running the
experiment. The experiment is designed to test that hypothesis.

## 6. Four-week roadmap

The schedule below is the maximum project plan. Keep the MVP small and
reserve the final week for evaluation and integration rather than adding
new features.

### Week 1 --- Scope, data, setup, and baseline

**Goal:** a reproducible project skeleton and one successful generation
call.

-   **Both:** agree on supported languages, source length, styles, fact
    definition, and evaluation rules.
-   **Person A (NLP/data):** gather sample source texts; design the fact
    record and sentence-ID format; build preprocessing.
-   **Person B (GenAI/app):** test one available free API or local
    model; implement the provider adapter and a basic direct-generation
    prompt.
-   **Both:** create the repository, virtual environment, README,
    `.env.example`, and basic tests.
-   **Milestone:** enter a source text and obtain a basic set of lyrics.

### Week 2 --- Fact extraction and fact-guided generation

**Goal:** both generation strategies work.

-   **Person A:** implement structured fact extraction, validate source
    references, and prepare the first manually checked evaluation
    examples.
-   **Person B:** implement fact-guided lyric generation with style and
    length controls; keep prompts separate from application code.
-   **Both:** connect the modules and test on varied source texts.
-   **Milestone:** the application can produce both direct and
    fact-guided lyrics from the same input.

### Week 3 --- Evaluation and interface

**Goal:** measurable outputs and a usable local application.

-   **Person A:** implement fact-coverage scoring and support for manual
    annotations; test edge cases.
-   **Person B:** build the Streamlit interface and show lyrics, facts,
    warnings, and scores.
-   **Both:** implement or refine unsupported-claim review, run the same
    evaluation set against both methods, and record results.
-   **Milestone:** an end-to-end demo with preliminary comparison
    results.

### Week 4 --- Validation, analysis, and presentation

**Goal:** stable demo and defensible conclusions.

-   **Person A:** audit the evaluation labels, check a sample of scoring
    decisions, and summarize NLP results.
-   **Person B:** fix interface and provider errors, improve output
    handling, and prepare the demo.
-   **Both:** rerun tests, compare the two approaches, analyze failures,
    document limitations, and prepare the report and presentation.
-   **Milestone:** a reproducible project, final evaluation table, and
    live demonstration.

### Optional extras --- only if the MVP is finished

Choose at most one: - Download lyrics as a text file. - Add
text-to-speech for spoken performance. - Add a second musical style or
language. - Add semantic matching with a small embedding model.

Do not make audio, album art, or a second model a dependency for project
completion.

## 7. Definition of done

The project is ready to present when:

-   A user can submit source text through the local interface.
-   Both direct and fact-guided generation work with the same configured
    provider.
-   Extracted facts can be traced to source sentences.
-   The system reports fact coverage and potential unsupported claims
    using documented rules.
-   Both approaches are evaluated on the same manually checked examples.
-   Tests pass and provider errors are handled.
-   The README explains setup, configuration, evaluation, limitations,
    and how to reproduce the results.
-   No API secret is committed to the repository.

## 8. Main limitations to acknowledge

-   LLMs may omit or distort facts even when given a fact list.
-   Automated fact matching can confuse semantic similarity with actual
    support.
-   Human judgments may vary; use clear annotation rules and inspect
    disagreements.
-   A small evaluation set limits how broadly results can be
    generalized.
-   A free API's quotas and availability can change.
-   Text-to-speech is not the same as singing, so actual music
    generation is outside the core scope.

**Core project contribution:** compare direct creative generation with a
fact-guided generation pipeline and evaluate how well each preserves
information from a source. The song format makes the application
creative; the controlled comparison and factual evaluation make the
project academically assessable.
