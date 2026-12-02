import truststore
truststore.inject_into_ssl()

from diffusers import StableDiffusionPipeline
import torch
import os

MODEL_ID = "optimum-intel-internal-testing/tiny-stable-diffusion-torch"

os.makedirs("outputs", exist_ok=True)

print("Loading tiny Stable Diffusion model...")
print("Device: CPU")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
)

pipe = pipe.to("cpu")
pipe.enable_attention_slicing()

print("\nModel loaded successfully!")

prompt = (
    "A simple educational illustration showing "
    "the layers of human skin, epidermis, dermis "
    "and subcutaneous tissue, white background"
)

print("\nGenerating image...")

image = pipe(
    prompt,
    num_inference_steps=5,
    height=256,
    width=256
).images[0]

image.save("outputs/stable_diffusion_skin.png")

print("\nImage generated successfully!")
print("Saved: outputs/stable_diffusion_skin.png")