from typing import List

import ollama


class OllamaVisionLLM:
    # ollama >= 0.33 hard-rejects (HTTP 400) any request whose prompt exceeds
    # num_ctx instead of silently truncating like older versions did, so the
    # context window must be sized explicitly for the number of images we send.
    DEFAULT_NUM_CTX = 16384

    def __init__(self, model: str, num_ctx: int = DEFAULT_NUM_CTX, timeout: int = 600):
        self.model = model
        self.num_ctx = num_ctx
        self.timeout = timeout

    def inference(self, prompt: str, image_paths: List[str], max_words: int) -> str:
        messages = [{"role": "user", "content": prompt, "images": image_paths}]
        client = ollama.Client(timeout=self.timeout)

        try:
            response = client.chat(
                model=self.model,
                messages=messages,
                options={"num_ctx": self.num_ctx},
            )
            response_raw = response["message"]["content"].strip().lower()

            words = response_raw.split()
            if not words:
                return ""
            trimmed = " ".join(words[:max_words])
        except Exception as e:
            # surface the real cause (context overflow, connection refused,
            # actual timeout, ...) instead of masking everything as "timeout"
            print(f"[OllamaVisionLLM] inference failed ({type(e).__name__}): {e}")
            return "llm-error"

        return trimmed


if __name__ == "__main__":
    prompt = (
        "Generate short description (max 10 words) of marked objects "
        "with red rectangles including information about colour, shape "
        "and characteristic patterns using following images: [IMAGES]. "
        "Remember to generate a single summary description, not separate descriptions for each object in each image."
        "Example of possible generated description: 'elongated dark brown shape with visible spots'."
    )

    model = OllamaVisionLLM("ministral-3:latest")
    path_to_images = "data/datasets/african-wildlife_zebra/images/test/"
    img_names = ["2 (290).jpg", "4 (102).jpg"]
    image_paths = [path_to_images + img_name for img_name in img_names]

    description = model.inference(prompt=prompt, image_paths=image_paths, max_words=10)
    print(f"description={description}")
