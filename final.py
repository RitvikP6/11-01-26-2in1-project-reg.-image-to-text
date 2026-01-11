import os
import io
from getpass import getpass
from PIL import Image
from colorama import Fore, Style, init
from huggingface_hub import InferenceClient
from transformers import pipeline

# Initialize Colorama
init(autoreset=True)

# Configuration
IMAGE_FILE = "experiment.jpg"
T2I_MODEL = "stabilityai/stable-diffusion-3-medium-diffusers"

# Global variable for the local captioner (loaded only once)
captioner = None

def get_t2i_client(token):
    """Initializes the API client for image generation."""
    return InferenceClient(model=T2I_MODEL, api_key=token)

def text_to_image_mode(client):
    """Generates an image using the working API logic."""
    prompt = input(Fore.BLUE + "\nEnter description: " + Style.RESET_ALL)
    print(Fore.YELLOW + f"⏳ Generating image via SD3 API...")
    
    try:
        # Using the direct text_to_image method from your working code
        img = client.text_to_image(prompt)
        img.show()
        
        save = input(Fore.CYAN + "Save image? (yes/no): ").lower().strip()
        if save == "yes":
            img.save("generated.png")
            print(Fore.GREEN + "✅ Saved as generated.png")
    except Exception as e:
        print(Fore.RED + f"❌ API Error: {e}")

def image_to_text_mode():
    """Uses the local Transformers pipeline as requested."""
    global captioner
    if not os.path.exists(IMAGE_FILE):
        print(Fore.RED + f"❌ Error: {IMAGE_FILE} not found!")
        return

    if captioner is None:
        print(Fore.YELLOW + "⏳ Loading local captioning model (vit-gpt2)...")
        # This runs on your MacBook/Computer locally
        captioner = pipeline("image-to-text", model="nlpconnect/vit-gpt2-image-captioning")

    print(Fore.BLUE + f"📷 Analyzing image: {IMAGE_FILE}")
    try:
        image = Image.open(IMAGE_FILE).convert("RGB")
        result = captioner(image)
        
        caption = result[0]["generated_text"]
        print(Fore.GREEN + "📝 Caption: " + Style.BRIGHT + caption)
    except Exception as e:
        print(Fore.RED + f"❌ Local Model Error: {e}")

def main():
    print(Fore.MAGENTA + Style.BRIGHT + "\n======================================")
    print(Fore.MAGENTA + Style.BRIGHT + "    HYBRID AI TOOLKIT (API + LOCAL)")
    print(Fore.MAGENTA + Style.BRIGHT + "======================================")

    # 🔐 Get Token for the Text-to-Image API
    hf_token = getpass(Fore.CYAN + "Enter Hugging Face Token: ")
    t2i_client = get_t2i_client(hf_token)

    while True:
        print(Fore.WHITE + "\n--- Options ---")
        print(Fore.CYAN + "1) Text → Image " + Fore.WHITE + "(via SD3 API)")
        print(Fore.CYAN + "2) Image → Text " + Fore.WHITE + f"(Local - {IMAGE_FILE})")
        print(Fore.CYAN + "3) Exit")

        choice = input(Fore.YELLOW + "\nEnter choice: ").strip()

        if choice == "1":
            text_to_image_mode(t2i_client)
        elif choice == "2":
            image_to_text_mode()
        elif choice == "3":
            print(Fore.GREEN + "👋 Goodbye!")
            break
        else:
            print(Fore.RED + "❌ Invalid choice.")

if __name__ == "__main__":
    main()