
import streamlit as st
from transformers import pipeline
from pypdf import PdfReader

st.set_page_config(
    page_title="Text Summarization",
    page_icon="📝"
)

st.title("📝 AI Text Summarization")
st.write("Summarize long text or PDF documents using AI.")

@st.cache_resource
def load_summarizer():
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6"
    )

summarizer = load_summarizer()

option = st.radio(
    "Choose Input Type",
    ["Enter Text", "Upload PDF"]
)

text = ""

if option == "Enter Text":
    text = st.text_area(
        "Enter your text here:",
        height=250
    )

else:
    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:
        reader = PdfReader(uploaded_file)
        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )
        st.success("PDF uploaded successfully!")

if st.button("Generate Summary"):
    if not text.strip():
        st.warning("Please enter text or upload a PDF.")

    elif len(text.split()) < 40:
        st.warning("Please enter at least 40 words.")

    else:
        try:
            with st.spinner("Generating summary..."):
                words = text.split()
                chunks = [
                    " ".join(words[i:i + 450])
                    for i in range(0, len(words), 450)
                ]

                summaries = []

                for chunk in chunks:
                    result = summarizer(
                        chunk,
                        max_length=120,
                        min_length=30,
                        do_sample=False
                    )
                    summaries.append(result[0]["summary_text"])

                final_summary = " ".join(summaries)

            st.subheader("Generated Summary")
            st.write(final_summary)

        except Exception as e:
            st.error(f"Error: {e}")
