import os
from typing import Tuple
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


class PatramClient:
    def __init__(self, model_id: str = "bharatgenai/Patram1.5-7B"):
        token = os.getenv("HF_TOKEN")
        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True, token=token
        )
        # device_map="auto" splits the 7B model across Kaggle's 2x T4 GPUs (30 GB total)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            trust_remote_code=True,
            token=token,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()

    def ask(self, image: Image.Image, prompt: str, max_tokens: int = 512) -> Tuple[str, float]:
        """Returns (response_text, avg_token_confidence)."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        gen_ids = out.sequences[0][inputs["input_ids"].shape[1]:]
        text = self.processor.decode(gen_ids, skip_special_tokens=True).strip()

        # Average top-token probability as confidence score
        conf = 1.0
        if out.scores:
            probs = [torch.softmax(step[0], dim=-1).max().item() for step in out.scores]
            conf = sum(probs) / max(len(probs), 1)
        return text, round(conf, 4)