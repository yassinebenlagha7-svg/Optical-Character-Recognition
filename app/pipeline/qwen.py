
import io
import json
import re
import time

import torch
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)


class QwenPipeline:

    def __init__(self):

        print("=" * 60)
        print("INITIALIZING OPTIMIZED QWEN")
        print("=" * 60)

        # ======================================================
        # MODEL
        # ======================================================

        self.model_name = "Qwen/Qwen2.5-VL-3B-Instruct"

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Device: {self.device}")

        # ======================================================
        # GPU CONFIGURATION
        # ======================================================

        if self.device == "cuda":

            gpu_name = torch.cuda.get_device_name(0)

            vram = (
                torch.cuda
                .get_device_properties(0)
                .total_memory
                / 1024**3
            )

            print(f"GPU: {gpu_name}")
            print(f"VRAM: {vram:.2f} GB")

            # TensorFloat32
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            # Better float32 matmul
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        # ======================================================
        # PROCESSOR
        # ======================================================

        print("Loading processor...")

        try:

            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                backend="torchvision",
            )

        except Exception:

            # Compatibility with older transformers
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                use_fast=True,
            )

        # ======================================================
        # MODEL
        # ======================================================

        print("Loading Qwen model...")

        if self.device == "cuda":

            # ==================================================
            # 4-BIT QUANTIZATION
            # ==================================================

            quantization_config = BitsAndBytesConfig(

                load_in_4bit=True,

                bnb_4bit_quant_type="nf4",

                bnb_4bit_compute_dtype=torch.float16,

                bnb_4bit_use_double_quant=True,
            )

            self.model = (
                Qwen2_5_VLForConditionalGeneration
                .from_pretrained(

                    self.model_name,

                    quantization_config=(
                        quantization_config
                    ),

                    device_map="auto",

                    low_cpu_mem_usage=True,

                    max_memory={
                        0: "3.75GiB",
                        "cpu": "10GiB",
                    },

                    use_safetensors=True,
                )
            )

        else:

            self.model = (
                Qwen2_5_VLForConditionalGeneration
                .from_pretrained(

                    self.model_name,

                    torch_dtype=torch.float32,

                    low_cpu_mem_usage=True,
                )
            )

            self.model.to("cpu")

        # ======================================================
        # EVAL
        # ======================================================

        self.model.eval()

        # ======================================================
        # PROMPT
        # ======================================================

        self.prompt = """
Extract the visible information from this Tunisian National Identity Card.

Return ONLY one valid JSON object.

Use exactly:

{
  "document_type": null,
  "cin_number": null,
  "first_name": null,
  "last_name": null,
  "date_of_birth": null,
  "place_of_birth": null,
  "nationality": null,
  "gender": null,
  "expiry_date": null
}

Rules:
- Only use visible information.
- Never guess.
- Unknown fields must be null.
- CIN number must contain digits only.
- Preserve Arabic names exactly.
- Do not translate names.
- Return JSON only.
"""

        # ======================================================
        # WARMUP
        # ======================================================

        self._warmed_up = False

        print("Qwen initialized")

        self._print_gpu_memory()

        print("=" * 60)

    # ==========================================================
    # GPU MEMORY
    # ==========================================================

    def _print_gpu_memory(self):

        if self.device != "cuda":
            return

        allocated = (
            torch.cuda.memory_allocated(0)
            / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved(0)
            / 1024**3
        )

        print(
            f"GPU memory: "
            f"{allocated:.2f} GB allocated / "
            f"{reserved:.2f} GB reserved"
        )

    # ==========================================================
    # WARMUP
    # ==========================================================

    def warmup(self):

        if self.device != "cuda":
            return

        if self._warmed_up:
            return

        print("Warming up Qwen...")

        dummy_image = Image.new(
            "RGB",
            (320, 320),
            "white",
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": dummy_image,
                    },
                    {
                        "type": "text",
                        "text": (
                            "Return "
                            '{"document_type":null}'
                        ),
                    },
                ],
            }
        ]

        text = (
            self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

        inputs = self.processor(
            text=[text],
            images=[dummy_image],
            padding=True,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(
                "cuda",
                non_blocking=True,
            )
            if hasattr(value, "to")
            else value

            for key, value in inputs.items()
        }

        if self.device == "cuda":
            torch.cuda.synchronize()

        with torch.inference_mode():

            self.model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                use_cache=True,
            )

        if self.device == "cuda":
            torch.cuda.synchronize()

        del inputs

        self._warmed_up = True

        print("Qwen warmup complete")

        self._print_gpu_memory()

    # ==========================================================
    # EXTRACT
    # ==========================================================

    def extract(
        self,
        image_bytes: bytes,
        ocr_texts=None,
    ):

        total_start = time.perf_counter()

        # ======================================================
        # WARMUP
        # ======================================================

        if self.device == "cuda":
            self.warmup()

        # ======================================================
        # LOAD IMAGE
        # ======================================================

        try:

            image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

        except Exception as e:

            raise ValueError(
                f"Invalid image: {e}"
            )

        # ======================================================
        # RESIZE
        # ======================================================

        max_size = 320

        if max(image.size) > max_size:

            image.thumbnail(
                (max_size, max_size),
                Image.Resampling.LANCZOS,
            )

        print(
            f"Qwen image: "
            f"{image.width}x{image.height}"
        )

        # ======================================================
        # OCR TEXT
        # ======================================================

        ocr_text = ""

        if ocr_texts:

            parts = []

            for item in ocr_texts:

                if isinstance(item, dict):

                    text = item.get("text")

                    confidence = item.get(
                        "confidence",
                        0,
                    )

                    if (
                        text
                        and confidence >= 0.50
                    ):

                        clean_text = str(
                            text
                        ).strip()

                        if clean_text:

                            parts.append(
                                clean_text
                            )

                elif isinstance(item, str):

                    clean_text = item.strip()

                    if clean_text:

                        parts.append(
                            clean_text
                        )

            ocr_text = "\n".join(parts)

        # ======================================================
        # PROMPT
        # ======================================================

        final_prompt = self.prompt

        if ocr_text:

            final_prompt += f"""

OCR supporting text:

{ocr_text}

Use OCR only as supporting information.
Verify OCR against the image.
"""

        # ======================================================
        # MESSAGE
        # ======================================================

        messages = [
            {
                "role": "user",

                "content": [

                    {
                        "type": "image",
                        "image": image,
                    },

                    {
                        "type": "text",
                        "text": final_prompt,
                    },
                ],
            }
        ]

        # ======================================================
        # CHAT TEMPLATE
        # ======================================================

        text = (
            self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

        # ======================================================
        # PROCESS INPUT
        # ======================================================

        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )

        # ======================================================
        # MOVE TO GPU
        # ======================================================

        if self.device == "cuda":

            inputs = {
                key: value.to(
                    "cuda",
                    non_blocking=True,
                )
                if hasattr(value, "to")
                else value

                for key, value in inputs.items()
            }

        print("Running Qwen...")

        # ======================================================
        # GPU SYNC
        # ======================================================

        if self.device == "cuda":
            torch.cuda.synchronize()

        inference_start = time.perf_counter()

        # ======================================================
        # GENERATION
        # ======================================================

        with torch.inference_mode():

            generated_ids = self.model.generate(

                **inputs,

                # Reduced from 96
                max_new_tokens=64,

                # Deterministic
                do_sample=False,

                # KV cache
                use_cache=True,

                # Avoid unnecessary generation
                num_beams=1,

                # EOS
                eos_token_id=(
                    self.processor
                    .tokenizer
                    .eos_token_id
                ),

                pad_token_id=(
                    self.processor
                    .tokenizer
                    .eos_token_id
                ),
            )

        # ======================================================
        # GPU SYNC
        # ======================================================

        if self.device == "cuda":
            torch.cuda.synchronize()

        inference_time = (
            time.perf_counter()
            - inference_start
        )

        print(
            f"Qwen inference: "
            f"{inference_time:.2f}s"
        )

        # ======================================================
        # REMOVE INPUT TOKENS
        # ======================================================

        generated_ids_trimmed = [

            output_ids[len(input_ids):]

            for input_ids, output_ids

            in zip(
                inputs["input_ids"],
                generated_ids,
            )
        ]

        # ======================================================
        # DECODE
        # ======================================================

        output = (
            self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
        )

        print("\nRAW QWEN OUTPUT:")
        print(output)

        # ======================================================
        # PARSE JSON
        # ======================================================

        result = self._parse_json(output)

        print("\nQWEN RESULT:")

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )

        # ======================================================
        # MEMORY
        # ======================================================

        self._print_gpu_memory()

        # ======================================================
        # DELETE TEMPORARY TENSORS
        # ======================================================

        del inputs
        del generated_ids
        del generated_ids_trimmed

        # ======================================================
        # IMPORTANT
        # ======================================================
        #
        # DO NOT:
        #
        # torch.cuda.empty_cache()
        #
        # The model stays loaded in GPU.
        #
        # ======================================================

        total_time = (
            time.perf_counter()
            - total_start
        )

        print(
            f"Total Qwen time: "
            f"{total_time:.2f}s"
        )

        return result

    # ==========================================================
    # JSON PARSER
    # ==========================================================

    def _parse_json(
        self,
        output: str,
    ):

        if not output:

            return self._empty_result()

        output = output.strip()

        # ======================================================
        # REMOVE MARKDOWN
        # ======================================================

        output = re.sub(
            r"```json\s*",
            "",
            output,
            flags=re.IGNORECASE,
        )

        output = re.sub(
            r"```",
            "",
            output,
        )

        output = output.strip()

        # ======================================================
        # NORMAL JSON
        # ======================================================

        try:

            data = json.loads(output)

            return self._normalize_result(
                data
            )

        except json.JSONDecodeError:
            pass

        # ======================================================
        # JSON INSIDE TEXT
        # ======================================================

        start = output.find("{")
        end = output.rfind("}")

        if (
            start != -1
            and end != -1
            and end > start
        ):

            json_text = output[
                start:end + 1
            ]

            try:

                data = json.loads(
                    json_text
                )

                return self._normalize_result(
                    data
                )

            except json.JSONDecodeError:
                pass

        # ======================================================
        # PARTIAL JSON RECOVERY
        # ======================================================

        print(
            "WARNING: Incomplete JSON"
        )

        result = self._empty_result()

        patterns = {

            "document_type":
                r'"document_type"\s*:\s*"([^"]*)',

            "cin_number":
                r'"cin_number"\s*:\s*"([^"]*)',

            "first_name":
                r'"first_name"\s*:\s*"([^"]*)',

            "last_name":
                r'"last_name"\s*:\s*"([^"]*)',

            "date_of_birth":
                r'"date_of_birth"\s*:\s*"([^"]*)',

            "place_of_birth":
                r'"place_of_birth"\s*:\s*"([^"]*)',

            "nationality":
                r'"nationality"\s*:\s*"([^"]*)',

            "gender":
                r'"gender"\s*:\s*"([^"]*)',

            "expiry_date":
                r'"expiry_date"\s*:\s*"([^"]*)',
        }

        for field, pattern in patterns.items():

            match = re.search(
                pattern,
                output,
            )

            if match:

                value = (
                    match.group(1)
                    .strip()
                )

                if value:

                    result[field] = value

        # ======================================================
        # CIN CLEANING
        # ======================================================

        if result["cin_number"]:

            digits = re.sub(
                r"\D",
                "",
                result["cin_number"],
            )

            result["cin_number"] = (
                digits
                if digits
                else None
            )
        return result
    def _normalize_result(
        self,
        data,
    ):
        if not isinstance(
            data,
            dict,
        ):
            return self._empty_result()
        fields = [
            "document_type",
            "cin_number",
            "first_name",
            "last_name",
            "date_of_birth",
            "place_of_birth",
            "nationality",
            "gender",
            "expiry_date",
        ]
        result = {}
        for field in fields:
            value = data.get(field)
            if isinstance(
                value,
                str,
            ):
                value = value.strip()
                if not value:
                    value = None
            result[field] = value
        if result["cin_number"]:
            digits = re.sub(
                r"\D",
                "",
                str(
                    result["cin_number"]
                ),
            )
            result["cin_number"] = (
                digits
                if digits
                else None
            )
        return result
    @staticmethod
    def _empty_result():
        return {
            "document_type": None,
            "cin_number": None,
            "first_name": None,
            "last_name": None,
            "date_of_birth": None,
            "place_of_birth": None,
            "nationality": None,
            "gender": None,
            "expiry_date": None,
        }