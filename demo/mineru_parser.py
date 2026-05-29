"""MinerU Parser: Extract structured text from document images.

Integrates into the VRAG pipeline after image retrieval/crop.
Takes an image → parses with MinerU (magic-pdf) → returns extracted text.
"""

import tempfile, os, shutil
from PIL import Image


class MinerUParser:
    """Parse document images to extract text content using MinerU."""

    def __init__(self, method: str = "auto", lang: str = "en"):
        self.method = method  # "auto", "txt", "ocr"
        self.lang = lang

    def parse(self, image: Image.Image) -> str:
        """Parse a single PIL Image and return extracted text.

        Args:
            image: PIL Image of a document page/region

        Returns:
            Extracted text string, or empty string on failure
        """
        tmpdir = tempfile.mkdtemp(prefix="mineru_")
        try:
            img_path = os.path.join(tmpdir, "input.png")
            image.save(img_path)

            from magic_pdf.pipe.UNIPipe import UNIPipe
            from magic_pdf.rw.DiskReaderWriter import DiskReaderWriter

            jso = {"bucket_name": "", "key": img_path}
            local_rw = DiskReaderWriter(tmpdir)

            pipe = UNIPipe(
                pdf_bytes=None,
                jso=jso,
                image_writer=local_rw,
                is_debug=False,
                start_page_id=0,
                end_page_id=0,
            )
            pipe.pipe_classify()
            pipe.pipe_parse()

            content_list = pipe.pipe_mk_uni_markdown(None, drop_mode="none")
            text = "\n".join(
                c.get("text", "") for c in content_list if isinstance(c, dict)
            )
            return text.strip()

        except Exception as e:
            print(f"[MinerU] Parse error: {e}")
            return ""
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


def parse_images_to_context(images: list[Image.Image]) -> str:
    """Parse multiple images with MinerU and return combined context.

    Args:
        images: List of PIL Images

    Returns:
        Combined extracted text from all images
    """
    parser = MinerUParser()
    texts = []
    for i, img in enumerate(images):
        text = parser.parse(img)
        if text:
            texts.append(f"[Document {i+1}]:\n{text}")
    return "\n\n".join(texts) if texts else ""
