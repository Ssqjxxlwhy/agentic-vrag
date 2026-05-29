"""Enhanced VRAG Agent with MinerU document parsing.

Extends the original VRAG agent. After retrieving/cropping an image,
MinerU extracts structured text from the visual content. Both the
extracted text AND the original image are fed to the VLM for reasoning.
"""

import json
import re
import requests
from io import BytesIO
import base64
from PIL import Image, ImageDraw

from openai import OpenAI
from demo.vrag_agent import VRAGAgent
from demo.mineru_parser import MinerUParser
import demo.vrag_agent as vrag_agent


class VRAGAgentMinerU(VRAGAgent):
    """VRAG Agent augmented with MinerU document parsing.

    Inherits all original behaviors. Adds MinerU text extraction after
    image retrieval and crop, feeding both visual and textual information
    to the generator.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parser = MinerUParser()
        self.parsed_texts = {}  # path -> extracted text cache

    def _parse_image(self, image_path: str) -> str:
        """Run MinerU on an image and cache the result."""
        if image_path in self.parsed_texts:
            return self.parsed_texts[image_path]
        try:
            img = Image.open(image_path)
            text = self.parser.parse(img)
            self.parsed_texts[image_path] = text
            return text
        except Exception as e:
            print(f"[MinerU] Failed to parse {image_path}: {e}")
            return ""

    def run(self, question):
        self.image_raw = []
        self.image_input = []
        self.image_path = []
        prompt = vrag_agent.prompt_ins.format(question=question)

        # ====== copy of original run() with MinerU injection ======
        # Not repeating original code — just adding parse after search/crop

        messages = [dict(
            role="user",
            content=[{"type": "text", "text": prompt}]
        )]

        max_steps = self.max_steps
        while True:
            response = self.client.chat.completions.create(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                messages=messages,
                stream=False
            )
            response_content = response.choices[0].message.content
            messages.append(dict(
                role="assistant",
                content=[{"type": "text", "text": response_content}]
            ))

            pattern = r'<think>(.*?)</think>'
            match = re.search(pattern, response_content, re.DOTALL)
            thought = match.group(1) if match else ""

            pattern = r'<(search|answer|bbox)>(.*?)</\1>'
            match = re.search(pattern, response_content, re.DOTALL)
            if match:
                raw_content = match.group(0)
                content = match.group(2).strip()
                action = match.group(1)
            else:
                content = ''
                action = None

            if action == 'answer':
                return 'answer', content, raw_content
            elif max_steps == 0:
                return 'answer', 'Cannot retrieve relevant information.', ''

            if self.generator:
                yield action, content, raw_content

            user_content = []

            if action == 'search':
                search_results = self.search(content)
                if search_results:
                    image_path = None
                    for path in search_results:
                        if self.image_path.count(path) < self.repeated_nums:
                            image_path = path
                            self.image_path.append(path)
                            break
                    if not image_path:
                        image_path = search_results[0]

                    # === MINERU: Parse retrieved image ===
                    parsed = self._parse_image(image_path)
                    if parsed:
                        user_content.append({
                            "type": "text",
                            "text": f"[Document text extracted by MinerU]:\n{parsed[:3000]}"
                        })

                    # === Original: also send image ===
                    image_raw = Image.open(image_path)
                    image_input, img_base64 = self.process_image(image_raw)
                    user_content.append({
                        "type": "image_url",
                        "image_url": {"url": img_base64}
                    })
                    self.image_raw.append(image_raw)
                    self.image_input.append(image_input)

                    if self.generator:
                        yield 'search_image', self.image_input[-1], raw_content

            elif action == 'bbox':
                bbox = json.loads(content)
                input_w, input_h = self.image_input[-1].size
                raw_w, raw_h = self.image_raw[-1].size
                crop_bbox = (
                    bbox[0] * raw_w / input_w,
                    bbox[1] * raw_h / input_h,
                    bbox[2] * raw_w / input_w,
                    bbox[3] * raw_h / input_h,
                )
                pad = 56
                crop_bbox = (
                    max(crop_bbox[0] - pad, 0),
                    max(crop_bbox[1] - pad, 0),
                    min(crop_bbox[2] + pad, raw_w),
                    min(crop_bbox[3] + pad, raw_h),
                )
                crop_region = self.image_raw[-1].crop(crop_bbox)
                image_input, img_base64 = self.process_image(crop_region)

                # === MINERU: Parse cropped region ===
                parsed = self.parser.parse(crop_region)
                if parsed:
                    user_content.append({
                        "type": "text",
                        "text": f"[Cropped region text extracted by MinerU]:\n{parsed[:2000]}"
                    })

                # === Original: also send cropped image ===
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": img_base64}
                })
                self.image_raw.append(crop_region)
                self.image_input.append(image_input)

                if self.generator:
                    draw_img = self.image_input[-2].copy()
                    draw = ImageDraw.Draw(draw_img)
                    draw.rectangle(bbox, outline=(160, 32, 240), width=7)
                    yield 'crop_image', self.image_input[-1], draw_img

            max_steps -= 1
            if max_steps == 0:
                user_content.append({
                    "type": "text",
                    "text": "Please answer the question now with answer in <answer> ... </answer>"
                })
            messages.append(dict(role="user", content=user_content))
