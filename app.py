"""Streamlit entry point for Fact2Track.

Run with: streamlit run app.py
"""

from modules.evaluator import evaluate_lyrics
from modules.fact_extractor import extract_facts
from modules.input_handler import InputValidationError, validate_input
from modules.llm_provider import provider_from_environment
from modules.lyric_generator import generate_lyrics
from modules.result_formatter import assemble_result

try:
    import streamlit as st
except ImportError:  # Keep core modules importable without installing requirements.
    st = None


def main() -> None:
    if st is None:
        raise SystemExit("Streamlit is not installed. Install requirements.txt to run the web app.")
    st.set_page_config(page_title="Fact2Track", page_icon="🎵", layout="wide")
    st.title("Fact2Track")
    st.caption("Turn source material into lyrics while checking what was preserved.")
    source_text = st.text_area("Source text", height=220)
    style = st.selectbox("Style", ["pop", "rap", "folk"])
    target_length = st.selectbox("Target length", ["short", "medium", "long"])
    mode = st.radio("Generation mode", ["fact-guided", "direct"], horizontal=True)
    if not st.button("Generate", type="primary"):
        return
    try:
        user_input = validate_input(source_text, style, target_length, mode)
        provider = provider_from_environment()
        facts = extract_facts(user_input.source_text, provider if mode == "fact-guided" else None)
        lyrics = generate_lyrics(provider, user_input.source_text, user_input.style, user_input.target_length, facts if mode == "fact-guided" else None)
        evaluation = evaluate_lyrics(facts, lyrics, user_input.source_text)
        result = assemble_result(user_input.source_text, facts, lyrics, evaluation)
    except (InputValidationError, RuntimeError) as exc:
        st.error(str(exc))
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Lyrics")
        st.write(result["lyrics"])
    with right:
        st.subheader("Reference facts")
        for fact in result["facts"]:
            st.markdown(f"**{fact['fact_id']}** {fact['fact']}")
            st.caption("Source: " + " ".join(fact["source_sentences"]))
    st.subheader("Evaluation estimate")
    coverage = result["evaluation"]["fact_coverage"]
    unsupported = result["evaluation"]["unsupported_claim_rate"]
    st.write(f"Fact coverage: {coverage:.0%}" if coverage is not None else "Fact coverage: N/A")
    st.write(f"Unsupported-claim rate: {unsupported:.0%}" if unsupported is not None else "Unsupported-claim rate: N/A")
    st.caption(result["evaluation"]["note"])


if __name__ == "__main__":
    main()
