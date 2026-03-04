import sys
import os
import json
import tempfile
import types

import torch
from cog import BasePredictor, Input, Path as CogPath
from PIL import Image
from transformers import AutoProcessor

# Stub out modules not needed for inference to avoid import errors
# from the cloned OmniLottie repo (inference.py imports these at top level)
for _mod in ("datasets", "gradio"):
    if _mod not in sys.modules:
        sys.modules[_mod] = types.ModuleType(_mod)

# Add cloned OmniLottie repo to path
sys.path.insert(0, "/src/OmniLottie")

from decoder import LottieDecoder
from inference import (
    prepare_inference_input,
    generate_lottie,
    clean_generated_tokens,
    tokens_to_lottie_json,
    fix_lottie_json,
    check_lottie_validity,
    load_frames_from_video,
    add_random_background,
)

SYSTEM_PROMPT = "You are a Lottie animation expert."


class Predictor(BasePredictor):
    def setup(self):
        """Load model and processor into GPU memory."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = AutoProcessor.from_pretrained("/src/weights/qwen_processor")

        self.model = LottieDecoder(
            pix_len=6072,
            text_len=1500,
            model_path="/src/weights/qwen_processor",
        )

        weights_path = "/src/weights/OmniLottie/pytorch_model.bin"
        state_dict = torch.load(weights_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device).eval()

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def predict(
        self,
        prompt: str = Input(description="Text description of desired animation"),
        image: CogPath = Input(
            description="Optional input image (PNG/JPG)", default=None
        ),
        video: CogPath = Input(
            description="Optional input video/GIF", default=None
        ),
        max_tokens: int = Input(
            description="Max generation length", default=4096, ge=256, le=6072
        ),
        temperature: float = Input(
            description="Sampling temperature", default=0.9, ge=0.1, le=2.0
        ),
        top_p: float = Input(
            description="Nucleus sampling threshold", default=0.25, ge=0.1, le=1.0
        ),
        top_k: int = Input(
            description="Top-k sampling", default=5, ge=1, le=100
        ),
        repetition_penalty: float = Input(
            description="Repetition penalty", default=1.01
        ),
        use_sampling: bool = Input(
            description="Use sampling (True) or greedy decoding (False)", default=True
        ),
        num_candidates: int = Input(
            description="Generate N candidates and pick the best valid one",
            default=1,
            ge=1,
            le=5,
        ),
    ) -> CogPath:
        """Generate a Lottie JSON animation from text, image, or video input."""

        # Determine mode: video > image > text (priority order)
        if video is not None:
            frames = load_frames_from_video(str(video))
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": frames, "fps": 8.0},
                        {"type": "text", "text": "Turn this video into Lottie code."},
                    ],
                },
            ]
        elif image is not None:
            img = Image.open(str(image))
            img = add_random_background(img)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": f"Animate this image: {prompt}"},
                    ],
                },
            ]
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Generate Lottie code: {prompt}"},
                    ],
                },
            ]

        # Tokenize and prepare inputs (left-padding to 1500 tokens)
        inputs = prepare_inference_input(
            processor=self.processor,
            messages=messages,
            device=self.device,
            text_len=1500,
            apply_left_padding=True,
            target_context_len=1500,
        )

        # Generate token candidates
        candidates = generate_lottie(
            model=self.model,
            inputs=inputs,
            max_new_tokens=max_tokens,
            device=self.device,
            use_sampling=use_sampling,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            num_candidates=num_candidates,
        )

        # Select best valid candidate
        best_json = None

        for token_ids, info in candidates:
            try:
                cleaned = clean_generated_tokens(token_ids)
                lottie_json = tokens_to_lottie_json(cleaned)
                lottie_json = fix_lottie_json(lottie_json)
                is_valid, issues = check_lottie_validity(lottie_json)

                if is_valid:
                    best_json = lottie_json
                    break
                elif best_json is None:
                    best_json = lottie_json
            except Exception as e:
                print(f"Candidate failed: {e}")
                continue

        if best_json is None:
            raise RuntimeError("Failed to generate a valid Lottie animation")

        # Write output JSON to temp file
        output_dir = tempfile.mkdtemp()
        output_path = os.path.join(output_dir, "animation.json")
        with open(output_path, "w") as f:
            json.dump(best_json, f)

        return CogPath(output_path)
