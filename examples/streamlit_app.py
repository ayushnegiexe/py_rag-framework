"""Interactive Streamlit demo for local document search."""

import importlib
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from rag import RAG, AnthropicLLM, GeminiLLM, OpenAILLM
from rag.exceptions import RAGError


def _create_llm(
    provider: str,
    model: str,
    api_key: str,
) -> OpenAILLM | AnthropicLLM | GeminiLLM:
    if provider == "OpenAI":
        provider_module = importlib.import_module("openai")
        client_factory = getattr(provider_module, provider)
        return OpenAILLM(model=model, client=client_factory(api_key=api_key))
    if provider == "Anthropic":
        provider_module = importlib.import_module("anthropic")
        client_factory = getattr(provider_module, provider)
        return AnthropicLLM(model=model, client=client_factory(api_key=api_key))
    if provider == "Gemini":
        provider_module = importlib.import_module("google.genai")
        return GeminiLLM(
            model=model,
            client=provider_module.Client(api_key=api_key),
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


def _rag_with_llm(
    rag: RAG,
    llm: OpenAILLM | AnthropicLLM | GeminiLLM,
) -> RAG:
    configured_rag = RAG(llm=llm)
    for document in rag.documents:
        configured_rag.add_text(document.text, metadata=document.metadata)
    return configured_rag


def _add_document(rag: RAG, text: str, source: str) -> None:
    if not text.strip():
        st.warning("Add some text before indexing the document.")
        return

    chunks = rag.add_text(text, source=source)
    st.success(f"Added {source} to the index ({len(chunks)} chunks).")


st.set_page_config(page_title="Python RAG Framework", layout="wide")
st.title("Python RAG Framework")
st.caption(
    "Search locally without an API key, or configure an LLM below to generate "
    "answers. Documents and the index stay in this browser session."
)

if "rag" not in st.session_state:
    st.session_state["rag"] = RAG()
rag = st.session_state["rag"]

with st.expander("Configure answer generation"):
    st.caption(
        "The API key is entered as a password and is not written to a file. "
        "Only run this demo locally or on a trusted network."
    )
    provider = st.selectbox(
        "Provider",
        ["OpenAI", "Anthropic", "Gemini"],
        key="llm_provider_choice",
    )
    extra = provider.lower()
    st.caption(
        f"Install provider support with "
        f"`uv sync --extra dev --extra demo --extra {extra}`."
    )
    with st.form("configure_llm"):
        model = st.text_input(
            "Model name",
            placeholder="Enter a model ID supported by the selected provider",
            key=f"model_{extra}",
        )
        api_key = st.text_input(
            "API key",
            type="password",
            key=f"api_key_{extra}",
        )
        llm_submitted = st.form_submit_button("Configure LLM")

    if llm_submitted:
        if not model.strip() or not api_key.strip():
            st.warning("Enter both a model name and API key.")
        else:
            try:
                llm = _create_llm(provider, model.strip(), api_key.strip())
            except ImportError:
                extra = provider.lower()
                st.error(
                    f"{provider} support is not installed. Run "
                    f"`uv sync --extra dev --extra demo --extra {extra}`."
                )
            else:
                rag = _rag_with_llm(rag, llm)
                st.session_state["rag"] = rag
                st.session_state["llm_provider"] = provider
                st.session_state["llm_model"] = model.strip()
                st.success(f"Configured {provider} ({model.strip()}).")

if st.session_state.get("llm_provider"):
    st.caption(
        f"Answer generation: {st.session_state['llm_provider']} "
        f"({st.session_state['llm_model']})"
    )
else:
    st.caption("Answer generation is not configured.")

upload_tab, paste_tab, ocr_tab = st.tabs(
    ["Upload a file", "Paste text", "OCR an image"]
)

with upload_tab:
    with st.form("upload_document"):
        uploaded_file = st.file_uploader(
            "Choose a TXT or Markdown file",
            type=["txt", "md", "markdown"],
        )
        source_label = st.text_input("Source label (optional)")
        upload_submitted = st.form_submit_button("Add uploaded document")

    if upload_submitted:
        if uploaded_file is None:
            st.warning("Choose a file first.")
        else:
            try:
                uploaded_text = uploaded_file.getvalue().decode("utf-8-sig")
            except UnicodeDecodeError:
                st.error("The file must be encoded as UTF-8.")
            else:
                _add_document(
                    rag,
                    uploaded_text,
                    source_label.strip() or uploaded_file.name,
                )

with paste_tab:
    st.caption(
        "After pasting, click **Add pasted text** to index it before searching "
        "or generating an answer."
    )
    with st.form("paste_document"):
        pasted_text = st.text_area("Document text", height=180)
        pasted_source = st.text_input("Source label", value="Pasted text")
        paste_submitted = st.form_submit_button("Add pasted text")

    if paste_submitted:
        _add_document(rag, pasted_text, pasted_source.strip() or "Pasted text")

with ocr_tab:
    st.caption(
        "Upload a clear image with printed text. OCR needs the `ocr` extra and "
        "the Tesseract executable installed and available on PATH."
    )
    with st.form("upload_ocr_image"):
        uploaded_image = st.file_uploader(
            "Choose an image",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        )
        ocr_submitted = st.form_submit_button("Extract text and add to index")

    if ocr_submitted:
        if uploaded_image is None:
            st.warning("Choose an image first.")
        else:
            image_name = Path(uploaded_image.name).name
            try:
                with TemporaryDirectory(prefix="rag-ocr-") as temporary_directory:
                    image_path = Path(temporary_directory) / image_name
                    image_path.write_bytes(uploaded_image.getvalue())
                    chunks = rag.add_image(image_path)
            except (OSError, RAGError) as exc:
                st.error(f"Could not OCR and index the image: {exc}")
            else:
                st.success(
                    f"Extracted and indexed {image_name} ({len(chunks)} chunks)."
                )
                with st.expander("Preview extracted text"):
                    st.text("\n".join(chunk.text for chunk in chunks))

st.divider()
document_column, chunk_column, clear_column = st.columns([1, 1, 2])
document_column.metric("Documents indexed", len(rag.documents))
chunk_column.metric("Searchable chunks", len(rag.chunks))
if clear_column.button("Clear index"):
    rag.clear()
    st.success("The index was cleared.")

st.subheader("Search your documents")
with st.form("search_documents"):
    query = st.text_input("Question or search phrase")
    result_limit = st.slider("Maximum results", min_value=1, max_value=10, value=4)
    search_submitted = st.form_submit_button("Search", type="primary")

if search_submitted:
    if not query.strip():
        st.warning("Enter a question or search phrase.")
    elif not rag.documents:
        st.info(
            "Nothing is indexed yet. Paste text and click **Add pasted text**, "
            "or upload a file and click **Add uploaded document**."
        )
    else:
        results = rag.retrieve(query, limit=result_limit)
        if not results:
            st.info("No matching chunks were found.")
        for index, result in enumerate(results, start=1):
            source = str(result.chunk.metadata.get("source", "Unknown source"))
            source = Path(source).name
            with st.expander(f"{index}. {source} — score {result.score:.3f}"):
                st.text(result.chunk.text)

st.subheader("Generate an answer")
with st.form("generate_answer"):
    question = st.text_input("Question for the LLM")
    answer_limit = st.slider(
        "Context chunks",
        min_value=1,
        max_value=10,
        value=4,
        key="answer_context_limit",
    )
    answer_submitted = st.form_submit_button("Generate answer", type="primary")

if answer_submitted:
    if not question.strip():
        st.warning("Enter a question.")
    elif not rag.documents:
        st.info(
            "Nothing is indexed yet. Paste text and click **Add pasted text**, "
            "or upload a file and click **Add uploaded document**."
        )
    elif not st.session_state.get("llm_provider"):
        st.info("Configure an LLM above to generate answers.")
    else:
        answer = rag.ask(question, limit=answer_limit)
        st.markdown(answer.text)
        if answer.citations:
            with st.expander("Sources"):
                for citation in answer.citations:
                    st.write(
                        f"{Path(citation.source).name} — "
                        f"chunk {citation.chunk_index + 1} "
                        f"(score {citation.score:.3f})"
                    )
