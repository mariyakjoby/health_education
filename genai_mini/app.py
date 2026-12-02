
import truststore
truststore.inject_into_ssl()

import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# Project paths
MODEL_DIR = "outputs/gpt2_health_model"
IMAGE_PATH = "outputs/skin_layers_educational_diagram.png"

# CPU configuration
device = torch.device("cpu")

print("Loading GPT-2 health education model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    torch_dtype=torch.float32
)

model.to(device)
model.eval()

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.config.pad_token_id = tokenizer.pad_token_id

print("GPT-2 model loaded successfully!")


# Text generation function
def generate_health_text(topic, max_new_tokens):

    if not topic or not topic.strip():
        return "Please enter a health education topic."

    prompt = (
        "Health education topic: "
        + topic.strip()
        + "\nEducational explanation:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_tokens = output[0][
        inputs["input_ids"].shape[1]:
    ]

    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    if not generated_text:
        return "The model did not generate text. Please try another topic."

    return generated_text


# Gradio interface
with gr.Blocks(title="Health Education Assistant") as demo:

    gr.Markdown(
        """
        # Health Education Text and Image Generation Assistant

        An experimental AI application for generating
        health education text and displaying educational illustrations.
        """
    )

    gr.Markdown("## 1. Health Education Text Generation")

    topic_input = gr.Textbox(
        label="Educational Skin Layers Diagram",
        placeholder="Example: Importance of healthy eating",
        lines=2
    )

    length_input = gr.Slider(
        minimum=30,
        maximum=150,
        value=80,
        step=10,
        label="Maximum generated tokens"
    )

    generate_button = gr.Button(
        "Generate Health Education Text"
    )

    text_output = gr.Textbox(
        label="Generated Educational Text",
        lines=10
    )

    generate_button.click(
        fn=generate_health_text,
        inputs=[topic_input, length_input],
        outputs=text_output
    )

    gr.Markdown("## 2. Educational Image Generation")

    if os.path.exists(IMAGE_PATH):
        gr.Image(
            value=IMAGE_PATH,
            label="Educational Skin Layers Diagram"
        )
    else:
        gr.Markdown("Educational image not found.")

    gr.Markdown(
        """
        ## Important Disclaimer

        This application is an academic demonstration.
        Generated text and images may contain errors.
        They are not medical advice, diagnosis, or treatment
        recommendations. Always consult qualified healthcare
        professionals for medical concerns.
        """
    )


if __name__ == "__main__":
    print("Starting Gradio application...")
    demo.launch()
