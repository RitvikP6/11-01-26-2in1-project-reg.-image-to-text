import os
from getpass import getpass
from transformers import pipeline
from PIL import Image
from colorama import Fore, Style, init

# initialize colorama
init(autoreset=True)

captioner = None
text2img = None

IMAGE_FILE = "experiment.jpg"   # your fixed image

def image_to_text():
    global captioner
    if captioner is None:
        print(Fore.YELLOW + "⏳ Loading image captioning model...")
        captioner = pipeline("image-to-text", model="nlpconnect/vit-gpt2-image-captioning")

    print(Fore.BLUE + f"📷 Using image: {IMAGE_FILE}")
    image = Image.open(IMAGE_FILE).convert("RGB")
    result = captioner(image)

    print(Fore.GREEN + "📝 Caption: " + Style.BRIGHT + result[0]["generated_text"])

def text_to_image(prompt, api_key):
    global text2img
    if text2img is None:
        print(Fore.YELLOW + "⏳ Loading Stable Diffusion 3 Medium...")

        # pass API key through environment variable
        os.environ["STABILITY_API_KEY"] = api_key

        text2img = pipeline(
            "text-to-image",
            model="stabilityai/stable-diffusion-3-medium-diffusers",
            torch_dtype="auto"
        )

    images = text2img(prompt)

    for i, img in enumerate(images):
        file = f"generated_{i+1}.png"
        img.save(file)
        print(Fore.GREEN + "🖼️ Saved: " + Style.BRIGHT + file)

def main():
    # 🔐 Ask for API key every run
    api_key = getpass(Fore.CYAN + "Enter Stability AI API Key: ")

    while True:
        print(Style.BRIGHT + Fore.MAGENTA + "\n=== Select Mode ===")
        print(Fore.CYAN + "1) Image → Text  (uses experiment.jpg)")
        print(Fore.CYAN + "2) Text → Image  (SD3 Medium)")
        print(Fore.CYAN + "3) Exit")

        choice = input(Fore.YELLOW + "Enter choice: ")

        if choice == "1":
            image_to_text()

        elif choice == "2":
            prompt = input(Fore.BLUE + "Enter text prompt: ")
            text_to_image(prompt, api_key)

        elif choice == "3":
            print(Fore.GREEN + "👋 Goodbye!")
            break

        else:
            print(Fore.RED + "❌ Invalid option")

if __name__ == "__main__":
    main()
