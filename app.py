import os
import io
import av
import math
import time
from dotenv import load_dotenv
import shutil
import tempfile
import subprocess
import base64
import binascii
from typing import List, Tuple
from PIL import Image, UnidentifiedImageError
import zipfile
import json
import img2pdf

from fastapi import FastAPI, HTTPException, Header, File, Form, UploadFile, Query, Request
from fastapi.responses import StreamingResponse, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
import yt_dlp

load_dotenv()

app = FastAPI(title="Self-hosted video downloader")

# Set this to a long random string as an environment variable on the server.
# n8n must send the same value in the x-api-key header on every request,
# or the request is rejected. Without this, anyone who finds your server's
# address could use it to download videos through your server/IP.
API_KEY = os.environ.get("DOWNLOADER_API_KEY", "")

# Optional: route yt-dlp's requests through a proxy (e.g. a residential
# proxy), in case the android-client fix alone isn't enough for a given
# video. Leave unset to make requests directly, same as before.
PROXY_URL = os.environ.get("PROXY_URL", "").strip()


class DownloadRequest(BaseModel):
    url: str


@app.post("/download")
def download(payload: DownloadRequest, x_api_key: str = Header(default=None)):
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid x-api-key header")

    url = payload.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="url is required")

    work_dir = tempfile.mkdtemp(prefix="dl_")
    outtmpl = os.path.join(work_dir, "%(id)s.%(ext)s")

    ydl_opts = {
        "outtmpl": outtmpl,
        # Prefer a single progressive mp4 (no merge needed). Fall back to
        # best video + best audio, merged with ffmpeg, for sites that only
        # offer split streams at higher quality (this is common on YouTube).
        "format": "mp4[vcodec!=none][acodec!=none]/bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
        "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
    }

    if PROXY_URL:
        ydl_opts["proxy"] = PROXY_URL

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filepath = ydl.prepare_filename(info)
            # merge_output_format can change the extension after download.
            if not os.path.exists(filepath):
                base, _ = os.path.splitext(filepath)
                candidate = base + ".mp4"
                if os.path.exists(candidate):
                    filepath = candidate
    except yt_dlp.utils.DownloadError as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Download failed: {e}")
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")

    if not os.path.exists(filepath):
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="Download finished but the output file was not found")

    filename = os.path.basename(filepath)

    def stream_and_cleanup():
        try:
            with open(filepath, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    yield chunk
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    return StreamingResponse(
        stream_and_cleanup(),
        #media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

@app.post("/extract-frame")
async def extract_frame(
    video: UploadFile = File(...),
    timestamp: float = Form(...),
):
    if timestamp != abs(timestamp):
        raise HTTPException(
            status_code=400, detail="Timestamp must be zero or positive"
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
        content = await video.read()
        temp_video.write(content)
        temp_video_path = temp_video.name

    output_image_path = temp_video_path + ".jpg"

    try:
        command = [
            "ffmpeg",
            "-ss",
            str(timestamp),
            "-i",
            temp_video_path,
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-y",
            output_image_path,
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, check=False
        )

        if result.returncode != 0 or not os.path.exists(output_image_path):
            raise HTTPException(
                status_code=500, detail="Could not extract frame at that timestamp"
            )

        with open(output_image_path, "rb") as image_file:
            image_bytes = image_file.read()

        return Response(content=image_bytes, media_type="image/jpeg")

    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        if os.path.exists(output_image_path):
            os.remove(output_image_path)

@app.get("/health")
def health():
    return {"status": "ok"}

def _extract_frame_bytes(raw_bytes: bytes, timestamp: float) -> tuple[bytes, float]:
    """
    Extracts a single JPEG frame at `timestamp` seconds from raw MP4 bytes in RAM.
    Returns (jpeg_bytes, elapsed_ms).
    """
    start_time = time.perf_counter()

    # 1. Validate that the timestamp is a valid, non-negative number
    if math.isnan(timestamp) or math.isinf(timestamp) or timestamp < 0:
        raise HTTPException(
            status_code=400,
            detail="Timestamp must be a valid zero or positive number.",
        )

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    size_mb = len(raw_bytes) / (1024 * 1024)
    print(f"    [1/3] Received {size_mb:.2f} MB video, timestamp={timestamp}s", flush=True)

    video_buffer = io.BytesIO(raw_bytes)

    try:
        # 2. Open the pure BytesIO MP4 stream with PyAV
        with av.open(video_buffer) as container:
            if not container.streams.video:
                raise HTTPException(
                    status_code=400, detail="No video stream found in uploaded file."
                )

            video_stream = container.streams.video[0]
            video_stream.thread_type = "SLICE"

            # 3. Validate timestamp against total video duration (when metadata is present)
            if container.duration is not None:
                duration_sec = float(container.duration / av.time_base)
                if timestamp > duration_sec:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Timestamp ({timestamp}s) exceeds video duration "
                            f"({duration_sec:.2f}s)."
                        ),
                    )

            # 4. Fast-seek to the nearest keyframe at or before the target timestamp
            target_pts = int(timestamp / video_stream.time_base)
            container.seek(
                target_pts,
                backward=True,
                any_frame=False,
                stream=video_stream,
            )

            # 5. Demux & decode forward, skipping non-reference frames until close to target
            target_frame = None
            last_decoded_frame = None
            codec_ctx = video_stream.codec_context
            codec_ctx.skip_frame = "NONREF"

            for packet in container.demux(video_stream):
                if packet.pts is None or (
                    packet.time_base is not None
                    and float(packet.pts * packet.time_base) >= timestamp - 0.25
                ):
                    codec_ctx.skip_frame = "DEFAULT"

                for frame in packet.decode():
                    last_decoded_frame = frame
                    if frame.time is not None and frame.time >= timestamp:
                        target_frame = frame
                        break

                if target_frame is not None:
                    break

            if target_frame is None:
                target_frame = last_decoded_frame

            if target_frame is None:
                raise HTTPException(
                    status_code=422,
                    detail="Could not decode any video frame at the requested timestamp.",
                )

            # 6. Convert the decoded PyAV VideoFrame to a PIL Image and encode as JPEG
            pil_image = target_frame.to_image()
            output_buffer = io.BytesIO()
            pil_image.save(output_buffer, format="JPEG", quality=85)

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            print(f"    [3/3] Frame extracted in {elapsed_ms:.1f} ms", flush=True)

            return output_buffer.getvalue(), elapsed_ms

    except HTTPException:
        raise
    except av.FFmpegError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or corrupted video data: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error processing video: {exc}",
        ) from exc


@app.post("/extract-frame-raw")
async def extract_frame_raw(
    request: Request,
    timestamp: float = Query(..., description="Target timestamp in seconds"),
    x_api_key: str = Header(default=None),
):
    """
    Raw Binary endpoint for n8n: bypasses multipart form-data completely.
    Send the binary MP4 as the raw HTTP body and pass ?timestamp=4.25 in the URL.
    """
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid x-api-key header")

    raw_bytes = await request.body()
    jpeg_bytes, elapsed_ms = await run_in_threadpool(
        _extract_frame_bytes, raw_bytes, timestamp
    )
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"X-Process-Time-Ms": f"{elapsed_ms:.1f}"},
    )


@app.post("/extract-frames-raw")
async def extract_frames_raw(
    request: Request,
    timestamp: List[str] = Query(
        ...,
        description="Target timestamps in seconds (comma-separated e.g. '1.5,4.25' or repeated query params)",
    ),
    x_api_key: str = Header(default=None),
):
    """
    Extracts multiple JPEG frames from a raw binary MP4 body in a single PyAV pass
    and returns them bundled in an in-memory ZIP archive ('frames.zip').
    """
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid x-api-key header")

    # Parse comma-separated and/or repeated timestamp query parameters
    parsed_timestamps: List[float] = []
    for entry in timestamp:
        for part in entry.split(","):
            cleaned = part.strip()
            if not cleaned:
                continue
            try:
                val = float(cleaned)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid timestamp value: {cleaned!r}. Must be a number in seconds.",
                ) from exc

            if math.isnan(val) or math.isinf(val) or val < 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Timestamp {val} must be a valid zero or positive number.",
                )
            parsed_timestamps.append(val)

    if not parsed_timestamps:
        raise HTTPException(
            status_code=400,
            detail="At least one valid timestamp in seconds must be provided.",
        )

    raw_bytes = await request.body()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    def _build_zip() -> Tuple[bytes, float]:
        start_time = time.perf_counter()
        video_buffer = io.BytesIO(raw_bytes)
        zip_buffer = io.BytesIO()

        try:
            with av.open(video_buffer) as container:
                if not container.streams.video:
                    raise HTTPException(
                        status_code=400, detail="No video stream found in uploaded file."
                    )

                video_stream = container.streams.video[0]
                video_stream.thread_type = "SLICE"
                codec_ctx = video_stream.codec_context

                duration_sec = (
                    float(container.duration / av.time_base)
                    if container.duration is not None
                    else None
                )

                # Use ZIP_STORED since JPEGs are already compressed
                with zipfile.ZipFile(
                    zip_buffer, mode="w", compression=zipfile.ZIP_STORED
                ) as zf:
                    for idx, ts in enumerate(parsed_timestamps, start=1):
                        if duration_sec is not None and ts > duration_sec:
                            raise HTTPException(
                                status_code=400,
                                detail=(
                                    f"Timestamp ({ts}s) exceeds video duration "
                                    f"({duration_sec:.2f}s)."
                                ),
                            )

                        target_pts = int(ts / video_stream.time_base)
                        container.seek(
                            target_pts,
                            backward=True,
                            any_frame=False,
                            stream=video_stream,
                        )

                        target_frame = None
                        last_decoded_frame = None
                        codec_ctx.skip_frame = "NONREF"

                        for packet in container.demux(video_stream):
                            if packet.pts is None or (
                                packet.time_base is not None
                                and float(packet.pts * packet.time_base) >= ts - 0.25
                            ):
                                codec_ctx.skip_frame = "DEFAULT"

                            for frame in packet.decode():
                                last_decoded_frame = frame
                                if frame.time is not None and frame.time >= ts:
                                    target_frame = frame
                                    break

                            if target_frame is not None:
                                break

                        # Reset skip_frame before seeking to the next timestamp
                        codec_ctx.skip_frame = "DEFAULT"

                        if target_frame is None:
                            target_frame = last_decoded_frame

                        if target_frame is None:
                            raise HTTPException(
                                status_code=422,
                                detail=f"Could not decode any video frame at timestamp {ts}s.",
                            )

                        pil_image = target_frame.to_image()
                        img_buf = io.BytesIO()
                        pil_image.save(img_buf, format="JPEG", quality=85)
                        zf.writestr(f"frame_{idx:03d}_{ts:.2f}s.jpg", img_buf.getvalue())

        except HTTPException:
            raise
        except av.FFmpegError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or corrupted video data: {exc}",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Unexpected error processing video: {exc}",
            ) from exc

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return zip_buffer.getvalue(), elapsed_ms

    zip_bytes, elapsed_ms = await run_in_threadpool(_build_zip)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="frames.zip"',
            "X-Process-Time-Ms": f"{elapsed_ms:.1f}",
            "X-Frame-Count": str(len(parsed_timestamps)),
        },
    )


@app.post("/merge-pdf")
async def merge_pdf(request: Request, x_api_key: str = Header(default=None)):
    """
    Merges multiple images into a single PDF file in memory using img2pdf.
    Accepts a raw binary ZIP archive ('frames.zip' from /extract-frames-raw),
    a JSON payload of Base64 images, multipart/form-data image files, or a single raw image.
    """
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid x-api-key header")

    content_type = request.headers.get("content-type", "").lower()
    image_bytes_list: List[bytes] = []

    if "multipart/form-data" in content_type:
        form = await request.form()
        for _, value in form.multi_items():
            if hasattr(value, "read"):
                file_bytes = await value.read()
                if file_bytes:
                    image_bytes_list.append(file_bytes)
    else:
        raw_body = await request.body()
        if not raw_body:
            raise HTTPException(status_code=400, detail="Request body is empty.")

        stripped_body = raw_body.lstrip()
        is_json = "application/json" in content_type or (
            ("text/plain" in content_type or not content_type)
            and stripped_body[:1] in (b"{", b"[")
        )

        if is_json:
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid JSON payload: {exc}"
                ) from exc

            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"JSON body decoded to a plain string: {payload[:40]!r}",
                    ) from exc

            if isinstance(payload, dict):
                raw_items = (
                    payload.get("frames")
                    if "frames" in payload
                    else payload.get("images")
                    if "images" in payload
                    else payload.get("data", [])
                )
                if isinstance(raw_items, str):
                    if raw_items.lstrip().startswith("["):
                        try:
                            raw_items = json.loads(raw_items)
                        except Exception:
                            raw_items = [raw_items]
                    else:
                        raw_items = [raw_items]
            elif isinstance(payload, list):
                raw_items = payload
            else:
                raw_items = []

            for idx, item in enumerate(raw_items):
                b64_str = (
                    item.get("data") or item.get("base64") or item.get("image")
                    if isinstance(item, dict)
                    else item
                )
                if not isinstance(b64_str, str) or not b64_str.strip():
                    continue

                cleaned = "".join(b64_str.split())
                if cleaned.startswith("data:") and "," in cleaned:
                    cleaned = cleaned.split(",", 1)[1]
                cleaned = cleaned.replace("-", "+").replace("_", "/")
                rem = len(cleaned) % 4
                if rem == 1:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Item #{idx + 1} is not valid Base64 image data.",
                    )
                if rem:
                    cleaned += "=" * (4 - rem)

                try:
                    image_bytes_list.append(base64.b64decode(cleaned, validate=True))
                except (binascii.Error, ValueError) as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Item #{idx + 1} is not valid Base64 image data.",
                    ) from exc
        else:
            raw_stream = io.BytesIO(raw_body)
            if zipfile.is_zipfile(raw_stream):
                raw_stream.seek(0)
                with zipfile.ZipFile(raw_stream, mode="r") as zf:
                    for name in sorted(zf.namelist()):
                        base_name = name.rsplit("/", 1)[-1]
                        if (
                            name.endswith("/")
                            or name.startswith("__MACOSX/")
                            or base_name.startswith(".")
                        ):
                            continue
                        image_bytes_list.append(zf.read(name))
            else:
                image_bytes_list.append(raw_body)

    valid_images = [img for img in image_bytes_list if img]
    if not valid_images:
        raise HTTPException(
            status_code=400, detail="No valid images provided to merge into PDF."
        )

    def _build_pdf() -> Tuple[bytes, float]:
        start_time = time.perf_counter()
        try:
            pdf_data = img2pdf.convert(valid_images)
        except img2pdf.AlphaChannelError:
            flattened: List[bytes] = []
            for idx, img_bytes in enumerate(valid_images):
                try:
                    with Image.open(io.BytesIO(img_bytes)) as img:
                        if img.mode in ("RGBA", "LA", "PA") or (
                            img.mode == "P" and "transparency" in img.info
                        ):
                            rgb_buf = io.BytesIO()
                            img.convert("RGB").save(rgb_buf, format="JPEG", quality=95)
                            flattened.append(rgb_buf.getvalue())
                        else:
                            flattened.append(img_bytes)
                except (UnidentifiedImageError, Exception) as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Item #{idx + 1} is not a valid image file: {exc}",
                    ) from exc
            pdf_data = img2pdf.convert(flattened)
        except Exception as exc:
            for idx, img_bytes in enumerate(valid_images):
                try:
                    img2pdf.convert([img_bytes])
                except Exception as item_exc:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Item #{idx + 1} ({len(img_bytes)} bytes) is not a valid image file: {item_exc}. "
                            f"Header preview: {img_bytes[:32]!r}"
                        ),
                    ) from item_exc
            raise HTTPException(
                status_code=400, detail=f"Failed to convert images to PDF: {exc}"
            ) from exc

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return pdf_data, elapsed_ms

    pdf_bytes, elapsed_ms = await run_in_threadpool(_build_pdf)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="merged_frames.pdf"',
            "X-Process-Time-Ms": f"{elapsed_ms:.1f}",
            "X-Page-Count": str(len(valid_images)),
        },
    )