import base64
import io
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - only used if the runtime lacks pypdf.
    PdfReader = None  # type: ignore[assignment,misc]

try:
    from docx import Document as DocxDocument
except ImportError:  # pragma: no cover - only used if the runtime lacks python-docx.
    DocxDocument = None  # type: ignore[assignment]

try:
    import fitz
except ImportError:  # pragma: no cover - OCR fallback is optional.
    fitz = None


IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/bmp",
}

AUDIO_MIME_TYPES = {
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/wav",
    "audio/x-wav",
    "audio/webm",
    "audio/ogg",
    "audio/flac",
    "audio/aac",
    "audio/m4a",
}


def document_text_from_payload(payload: dict, extraction_ai, extraction_workers: int, progress=None) -> str:
    file_type = str(payload.get("file_type") or "text").lower()
    if file_type == "audio":
        if progress:
            progress(0, 1, "Transcribing audio with Whisper")
        return extract_audio_text(payload)
    if file_type == "docx":
        if progress:
            progress(0, 1, "Extracting DOCX structure")
        return extract_docx_text(payload, extraction_ai)

    if file_type == "image":
        mime_type = str(payload.get("mime_type") or "").lower()
        if mime_type not in IMAGE_MIME_TYPES:
            raise ValueError("Unsupported image type.")
        encoded = str(payload.get("file_data") or "")
        image_bytes = validate_base64(encoded, "Image")
        if progress:
            progress(0, 1, "Extracting image text and structure")
        return extract_image_text(payload, extraction_ai, encoded, image_bytes, mime_type)

    if file_type != "pdf":
        return str(payload.get("text") or "")

    ocr_enabled = bool(payload.get("ocr_enabled", True))
    return extract_pdf_text(
        payload, extraction_workers, ocr_enabled=ocr_enabled, progress=progress,
        extraction_ai=extraction_ai,
    )


def extract_docx_text(payload: dict, extraction_ai=None) -> str:
    if DocxDocument is None:
        raise RuntimeError("DOCX support requires python-docx. Run `uv sync` or install python-docx.")
    docx_bytes = validate_base64(str(payload.get("file_data") or ""), "DOCX")
    document = DocxDocument(io.BytesIO(docx_bytes))
    parts = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            style = str(getattr(getattr(paragraph, "style", None), "name", "") or "").lower()
            heading = re.match(r"heading\s+(\d+)", style)
            parts.append(("#" * min(int(heading.group(1)), 6) + " " + text) if heading else text)
    for table in document.tables:
        for row in table.rows:
            cells = [" ".join(cell.text.split()) for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    drawings_enabled = payload.get("extract_embedded_drawings")
    if drawings_enabled is None:
        drawings_enabled = os.environ.get("EXTRACT_EMBEDDED_DRAWINGS", "1") not in {"0", "false", "False"}
    if bool(drawings_enabled):
        maximum = max(0, int(payload.get("max_embedded_drawings") or os.environ.get("MAX_EMBEDDED_DRAWINGS", "20")))
        count = 0
        for relation in document.part.rels.values():
            if count >= maximum or not str(getattr(relation, "reltype", "")).endswith("/image"):
                continue
            target = getattr(relation, "target_part", None)
            image_bytes = getattr(target, "blob", b"")
            if not image_bytes:
                continue
            count += 1
            mime_type = str(getattr(target, "content_type", "") or "image/png")
            title = f"DOCX drawing {count}"
            description = describe_embedded_image(image_bytes, mime_type, title, extraction_ai, payload)
            parts.append(f"[Drawing: {title}]\n{description}")
    extracted = "\n\n".join(parts).strip()
    if not extracted:
        raise ValueError("No extractable text was found in this DOCX file.")
    return extracted


def extract_image_text(payload: dict, rag, encoded: str, image_bytes: bytes, mime_type: str) -> str:
    document_name = str(payload.get("name") or "Uploaded image")
    try:
        return rag.extract_image_source_text(document_name, encoded, mime_type)
    except Exception as vision_error:
        ocr_text = ocr_image_bytes(image_bytes, document_name, payload.get("tesseract_language"))
        if ocr_text:
            return f"Image OCR text: {document_name}\n\n{ocr_text}"
        raise RuntimeError(f"Image extraction failed. Vision error: {vision_error}") from vision_error


def ocr_image_bytes(image_bytes: bytes, document_name: str, language: str | None = None) -> str:
    tesseract = os.environ.get("TESSERACT_COMMAND") or "tesseract"
    if not shutil.which(tesseract):
        return ""
    suffix = Path(document_name).suffix.lower() or ".png"
    with tempfile.TemporaryDirectory(prefix="nimbus-image-ocr-") as tmp:
        image_path = Path(tmp) / f"image{suffix}"
        output_base = Path(tmp) / "ocr"
        image_path.write_bytes(image_bytes)
        completed = subprocess.run(
            [tesseract, str(image_path), str(output_base), "-l", str(language or os.environ.get("TESSERACT_LANG", "eng"))],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if completed.returncode != 0:
            return ""
        return output_base.with_suffix(".txt").read_text(encoding="utf-8", errors="replace").strip()


def extract_pdf_text(
    payload: dict,
    extraction_workers: int,
    ocr_enabled: bool = True,
    progress=None,
    extraction_ai=None,
) -> str:
    if PdfReader is None:
        raise RuntimeError("PDF support requires pypdf, but it is not installed.")

    encoded = str(payload.get("file_data") or "")
    if not encoded:
        raise ValueError("PDF file data is required.")

    pdf_bytes = validate_base64(encoded, "PDF")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    page_count = len(reader.pages)
    pages_by_index: dict[int, str] = {}
    workers = max(1, min(extraction_workers, page_count or 1))
    tesseract_language = str(payload.get("tesseract_language") or os.environ.get("TESSERACT_LANG", "eng"))

    if workers == 1:
        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if ocr_enabled and should_ocr_page(text):
                text = ocr_pdf_page_with_text_fallback(pdf_bytes, index, text, tesseract_language)
            if text.strip():
                pages_by_index[index] = f"Page {index}\n{text}"
            if progress:
                progress(index, max(1, page_count), f"Extracted PDF page {index} of {page_count}")
    else:
        page_batches = partition_pages(list(range(1, page_count + 1)), workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(extract_pdf_page_batch, pdf_bytes, batch, ocr_enabled, tesseract_language): batch
                for batch in page_batches
                if batch
            }
            completed_pages = 0
            for future in as_completed(futures):
                batch_result = future.result()
                for index, text in batch_result:
                    if text.strip():
                        pages_by_index[index] = f"Page {index}\n{text}"
                completed_pages += len(batch_result)
                if progress:
                    progress(completed_pages, max(1, page_count), f"Extracted {completed_pages} of {page_count} PDF pages")

    drawings_enabled = payload.get("extract_embedded_drawings")
    if drawings_enabled is None:
        drawings_enabled = os.environ.get("EXTRACT_EMBEDDED_DRAWINGS", "1") not in {"0", "false", "False"}
    if bool(drawings_enabled):
        for page_number, drawings in extract_pdf_drawings(pdf_bytes, extraction_ai, payload).items():
            marker_text = "\n\n".join(drawings)
            pages_by_index[page_number] = "\n\n".join(
                part for part in (pages_by_index.get(page_number, f"Page {page_number}"), marker_text) if part
            )

    extracted = "\n\n".join(
        pages_by_index[index] for index in sorted(pages_by_index)
    ).strip()
    if not extracted:
        raise ValueError("No extractable text was found in this PDF.")
    return extracted


def extract_pdf_drawings(pdf_bytes: bytes, extraction_ai=None, options: dict | None = None) -> dict[int, list[str]]:
    if fitz is None:
        return {}
    maximum = max(0, int((options or {}).get("max_embedded_drawings") or os.environ.get("MAX_EMBEDDED_DRAWINGS", "20")))
    if maximum == 0:
        return {}
    results: dict[int, list[str]] = {}
    seen: set[int] = set()
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for page_index in range(document.page_count):
            for image_index, image in enumerate(document[page_index].get_images(full=True), 1):
                xref = int(image[0])
                if xref in seen or len(seen) >= maximum:
                    continue
                seen.add(xref)
                extracted = document.extract_image(xref)
                image_bytes = extracted.get("image") or b""
                extension = str(extracted.get("ext") or "png").lower()
                mime_type = "image/jpeg" if extension in {"jpg", "jpeg"} else f"image/{extension}"
                title = f"Page {page_index + 1} drawing {image_index}"
                description = describe_embedded_image(image_bytes, mime_type, title, extraction_ai, options)
                results.setdefault(page_index + 1, []).append(f"[Drawing: {title}]\n{description}")
            if len(seen) >= maximum:
                break
    finally:
        document.close()
    return results


def describe_embedded_image(
    image_bytes: bytes, mime_type: str, title: str, extraction_ai=None, options: dict | None = None
) -> str:
    if not image_bytes:
        return "Embedded drawing"
    if extraction_ai is not None and hasattr(extraction_ai, "extract_image_source_text"):
        try:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            return str(extraction_ai.extract_image_source_text(title, encoded, mime_type)).strip() or "Embedded drawing"
        except Exception:
            pass
    return ocr_image_bytes(image_bytes, title, (options or {}).get("tesseract_language")) or "Embedded drawing"


def extract_audio_text(payload: dict) -> str:
    mime_type = str(payload.get("mime_type") or "").lower()
    if mime_type and mime_type not in AUDIO_MIME_TYPES:
        raise ValueError("Unsupported audio type.")
    audio_bytes = validate_base64(str(payload.get("file_data") or ""), "Audio")
    suffix = audio_suffix(str(payload.get("name") or ""), mime_type)
    whisper_command = os.environ.get("WHISPER_COMMAND") or "whisper"
    model = str(payload.get("whisper_model") or os.environ.get("WHISPER_MODEL") or "base")
    with tempfile.TemporaryDirectory(prefix="nimbus-audio-") as tmp:
        audio_path = Path(tmp) / f"input{suffix}"
        output_dir = Path(tmp) / "out"
        output_dir.mkdir()
        audio_path.write_bytes(audio_bytes)
        resolved_whisper = shutil.which(whisper_command)
        if should_use_python_whisper(whisper_command, resolved_whisper):
            return transcribe_with_python_whisper(
                audio_path, model, str(payload.get("name") or "Uploaded audio"),
                str(payload.get("whisper_language") or os.environ.get("WHISPER_LANGUAGE") or "").strip() or None,
            )
        command = [
            whisper_command,
            str(audio_path),
            "--model",
            model,
            "--output_format",
            "txt",
            "--output_dir",
            str(output_dir),
        ]
        language = str(payload.get("whisper_language") or os.environ.get("WHISPER_LANGUAGE") or "").strip()
        if language:
            command.extend(["--language", language])
        completed = subprocess.run(command, capture_output=True, text=True, timeout=1800)
        if completed.returncode != 0:
            raise RuntimeError(f"Whisper transcription failed: {completed.stderr.strip() or completed.stdout.strip()}")
        transcript_path = output_dir / f"{audio_path.stem}.txt"
        if not transcript_path.exists():
            matches = list(output_dir.glob("*.txt"))
            if matches:
                transcript_path = matches[0]
            else:
                detail = (completed.stderr or completed.stdout or "").strip()
                suffix = f" Whisper output: {detail}" if detail else ""
                raise RuntimeError(
                    "Whisper transcription finished but did not produce a transcript file."
                    f"{suffix}"
                )
        transcript = transcript_path.read_text(encoding="utf-8", errors="replace").strip()
        if not transcript:
            raise ValueError("Whisper returned an empty transcript.")
        return f"Audio transcript: {payload.get('name') or 'Uploaded audio'}\n\n{transcript}"


def should_use_python_whisper(whisper_command: str, resolved_whisper: str | None) -> bool:
    if not resolved_whisper:
        return True
    command_name = Path(resolved_whisper).stem.lower()
    return command_name == "whisper" and not shutil.which("ffmpeg")


def transcribe_with_python_whisper(
    audio_path: Path, model_name: str, display_name: str | None = None, language: str | None = None
) -> str:
    try:
        import imageio_ffmpeg
        import whisper
    except ImportError as exc:
        raise RuntimeError(
            "Audio transcription requires Whisper. Install the optional audio dependencies with "
            "`uv sync --extra audio`, or install Whisper globally and set WHISPER_COMMAND."
        ) from exc

    ffmpeg_path = Path(imageio_ffmpeg.get_ffmpeg_exe())
    model = whisper.load_model(model_name)
    with bundled_ffmpeg_for_whisper(ffmpeg_path):
        result = model.transcribe(
            str(audio_path), fp16=False,
            language=language,
        )
    transcript = str(result.get("text") or "").strip()
    if not transcript:
        raise ValueError("Whisper returned an empty transcript.")
    return f"Audio transcript: {display_name or audio_path.name}\n\n{transcript}"


@contextmanager
def bundled_ffmpeg_for_whisper(ffmpeg_path: Path):
    import numpy as np
    import whisper.audio as whisper_audio

    original_load_audio = whisper_audio.load_audio

    def load_audio_with_bundled_ffmpeg(file: str, sr: int = whisper_audio.SAMPLE_RATE):
        command = [
            str(ffmpeg_path),
            "-nostdin",
            "-threads",
            "0",
            "-i",
            file,
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sr),
            "-",
        ]
        try:
            output = subprocess.run(command, capture_output=True, check=True).stdout
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed to load audio: {exc.stderr.decode(errors='replace')}") from exc
        return np.frombuffer(output, np.int16).flatten().astype(np.float32) / 32768.0

    whisper_audio.load_audio = load_audio_with_bundled_ffmpeg
    try:
        yield
    finally:
        whisper_audio.load_audio = original_load_audio


def partition_pages(page_numbers: list[int], workers: int) -> list[list[int]]:
    batch_size = max(1, (len(page_numbers) + workers - 1) // workers)
    return [
        page_numbers[start : start + batch_size]
        for start in range(0, len(page_numbers), batch_size)
    ]


def extract_pdf_page_batch(
    pdf_bytes: bytes, page_numbers: list[int], ocr_enabled: bool = True, language: str = "eng"
) -> list[tuple[int, str]]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    extracted = []
    for index in page_numbers:
        try:
            text = reader.pages[index - 1].extract_text() or ""
            if ocr_enabled and should_ocr_page(text):
                text = ocr_pdf_page_with_text_fallback(pdf_bytes, index, text, language)
        except Exception as exc:
            text = f"[Page {index} text extraction failed: {exc}]"
        extracted.append((index, text))
    return extracted


def should_ocr_page(text: str) -> bool:
    return len(str(text or "").split()) < 8


def ocr_pdf_page_with_text_fallback(
    pdf_bytes: bytes, page_number: int, existing_text: str, language: str = "eng"
) -> str:
    try:
        return ocr_pdf_page(pdf_bytes, page_number, language) or existing_text
    except Exception:
        if str(existing_text or "").strip():
            return existing_text
        raise


def ocr_pdf_page(pdf_bytes: bytes, page_number: int, language: str = "eng") -> str:
    if fitz is None:
        raise RuntimeError("PDF OCR fallback requires PyMuPDF. Run `uv sync` or install pymupdf.")
    tesseract = os.environ.get("TESSERACT_COMMAND") or "tesseract"
    if not shutil.which(tesseract):
        raise RuntimeError("PDF OCR fallback requires Tesseract on PATH or TESSERACT_COMMAND set in .env.")

    with tempfile.TemporaryDirectory(prefix="nimbus-ocr-") as tmp:
        image_path = Path(tmp) / f"page-{page_number}.png"
        output_base = Path(tmp) / "ocr"
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = document.load_page(page_number - 1)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        pixmap.save(str(image_path))
        completed = subprocess.run(
            [tesseract, str(image_path), str(output_base), "-l", language],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"Tesseract OCR failed on page {page_number}: {completed.stderr.strip()}")
        return output_base.with_suffix(".txt").read_text(encoding="utf-8", errors="replace").strip()


def audio_suffix(name: str, mime_type: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix:
        return suffix
    return {
        "audio/mpeg": ".mp3",
        "audio/mp3": ".mp3",
        "audio/mp4": ".m4a",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/webm": ".webm",
        "audio/ogg": ".ogg",
        "audio/flac": ".flac",
        "audio/aac": ".aac",
        "audio/m4a": ".m4a",
    }.get(mime_type, ".audio")


def validate_base64(encoded: str, label: str) -> bytes:
    if not encoded:
        raise ValueError(f"{label} file data is required.")
    try:
        return base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError(f"{label} file data is not valid base64.") from exc
