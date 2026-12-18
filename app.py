
import streamlit as st
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from PIL import Image
import os
import io

load_dotenv()

st.set_page_config(
    page_title="Text to Image Generator",
    page_icon="🎨"
)

st.title("🎨 AI Text to Image Generator")
st.write("Describe your imagination and generate an image using AI!")

api_key = os.getenv("HF_TOKEN")

if not api_key:
    api_key = st.text_input(
        "Enter your Hugging Face API Token",
        type="password"
    )

prompt = st.text_area(
    "Enter your image description",
    placeholder="Example: A beautiful futuristic city at sunset"
)

if st.button("Generate Image"):
    if not api_key:
        st.error("Please enter your Hugging Face API token.")

    elif not prompt.strip():
        st.warning("Please enter an image description.")

    else:
        try:
            with st.spinner("Generating your image... Please wait!"):
                client = InferenceClient(
                    provider="auto",
                    api_key=api_key
                )

                image = client.text_to_image(
                    prompt,
                    model="black-forest-labs/FLUX.1-schnell"
                )

            st.success("Image generated successfully!")
            st.image(image, caption="Your AI Generated Image",
                     use_container_width=True)

        except Exception as e:
            st.error(f"Generation failed: {e}")

