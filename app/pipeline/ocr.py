import time

import cv2
import numpy as np
from paddleocr import PaddleOCR


class OCRPipeline:

    def __init__(self):

        print("=" * 60)
        print("INITIALIZING OCR")
        print("=" * 60)

        self.device = "gpu:0"

        print(f"OCR device: {self.device}")

        self.ocr = PaddleOCR(
            lang="en",
            device=self.device,

            # IMPORTANT
            # ultra-infer n'est pas nécessaire
            enable_hpi=False,

            # Désactiver les modules inutiles
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

        print("OCR initialized")

    def extract(self, image_bytes: bytes):

        total_start = time.perf_counter()

        # ------------------------------------------------------
        # IMAGE
        # ------------------------------------------------------

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8,
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise ValueError("Invalid image")

        print(
            f"Original image: "
            f"{image.shape[1]}x{image.shape[0]}"
        )

        # ------------------------------------------------------
        # RESIZE
        # ------------------------------------------------------

        max_size = 1280

        height, width = image.shape[:2]

        if max(height, width) > max_size:

            scale = max_size / max(height, width)

            new_width = max(
                1,
                int(width * scale),
            )

            new_height = max(
                1,
                int(height * scale),
            )

            image = cv2.resize(
                image,
                (
                    new_width,
                    new_height,
                ),
                interpolation=cv2.INTER_AREA,
            )

        print(
            f"OCR image: "
            f"{image.shape[1]}x{image.shape[0]}"
        )

        # ------------------------------------------------------
        # INFERENCE
        # ------------------------------------------------------

        print("Running OCR...")

        inference_start = time.perf_counter()

        result = self.ocr.predict(image)

        inference_time = (
            time.perf_counter()
            - inference_start
        )

        print(
            f"OCR inference time: "
            f"{inference_time:.3f}s"
        )

        # ------------------------------------------------------
        # PARSE
        # ------------------------------------------------------

        texts = []

        for res in result:

            try:
                data = res.json

                if callable(data):
                    data = data()

            except Exception as e:

                print(
                    f"OCR result error: {e}"
                )

                continue

            if not isinstance(data, dict):
                continue

            result_data = data.get(
                "res",
                {},
            )

            if not isinstance(
                result_data,
                dict,
            ):
                continue

            rec_texts = result_data.get(
                "rec_texts",
                [],
            )

            rec_scores = result_data.get(
                "rec_scores",
                [],
            )

            for i, text in enumerate(
                rec_texts
            ):

                if not text:
                    continue

                text = str(text).strip()

                if not text:
                    continue

                score = 0.0

                if i < len(rec_scores):

                    try:
                        score = float(
                            rec_scores[i]
                        )

                    except (
                        ValueError,
                        TypeError,
                    ):
                        score = 0.0

                print(
                    f"OCR: {text} | "
                    f"score={score:.3f}"
                )

                if score >= 0.60:

                    texts.append(
                        {
                            "text": text,
                            "confidence": score,
                        }
                    )

        # ------------------------------------------------------
        # SCORE
        # ------------------------------------------------------

        if texts:

            average_score = (
                sum(
                    item["confidence"]
                    for item in texts
                )
                / len(texts)
            )

        else:

            average_score = 0.0

        total_time = (
            time.perf_counter()
            - total_start
        )

        print(
            f"OCR detected: "
            f"{len(texts)} reliable text(s)"
        )

        print(
            f"OCR average score: "
            f"{average_score:.3f}"
        )

        print(
            f"OCR total time: "
            f"{total_time:.3f}s"
        )

        return texts