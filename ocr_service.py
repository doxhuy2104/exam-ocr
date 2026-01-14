import os
import json
import re
import subprocess
import logging
import tempfile
import shutil
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException, BackgroundTasks
from pydantic import BaseModel
import httpx
import boto3
from botocore.exceptions import ClientError

from extract_figures_only import FigureExtractor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    force=True
)
logger = logging.getLogger(__name__)

app = FastAPI()

from dotenv import load_dotenv

load_dotenv()

WSL_SHARED_SECRET = os.getenv("WSL_SHARED_SECRET", "")
CALLBACK_URL = os.getenv("CALLBACK_URL", "http://DESKTOP-9GG0GM3.local:5000/admin/ocr/result")
S3_BUCKET = os.getenv("S3_BUCKET", "thpt")
S3_WORKSPACE = os.getenv("S3_WORKSPACE", "workspace")
S3_UPLOADS_PREFIX = os.getenv("S3_UPLOADS_PREFIX", "pdf")
S3_IMAGE_PREFIX = os.getenv("S3_IMAGE_PREFIX", "image")
OLMOCR_SERVER = os.getenv("OLMOCR_SERVER", "https://ai2endpoints.cirrascale.ai/api")
OLMOCR_API_KEY = os.getenv("OLMOCR_API_KEY", "")
OLMOCR_MODEL = os.getenv("OLMOCR_MODEL", "olmOCR-2-7B-1025")

s3_client = boto3.client('s3')

_figure_extractor = None

def get_figure_extractor():
    global _figure_extractor
    if _figure_extractor is None:
        logger.info("Initializing FigureExtractor...")
        _figure_extractor = FigureExtractor(device='cuda:0')
        logger.info("FigureExtractor initialized")
    return _figure_extractor


class OCRRequest(BaseModel):
    file_name: str
    subject_id: int


def extract_work_item_id(stdout: str) -> str | None:
    pattern = r"Worker \d+ processing work item ([a-f0-9]{40})"
    match = re.search(pattern, stdout)
    if match:
        return match.group(1)
    return None


def run_ocr_pipeline(file_name: str) -> tuple[bool, str, str, str | None]:
    s3_pdf_path = f"s3://{S3_BUCKET}/{S3_UPLOADS_PREFIX}/{file_name}"
    s3_workspace = f"s3://{S3_BUCKET}/{S3_WORKSPACE}"
    
    cmd = [
        "python", "-m", "olmocr.pipeline",
        s3_workspace,
        "--server", OLMOCR_SERVER,
        "--api_key", OLMOCR_API_KEY,
        "--workers", "1",
        "--max_concurrent_requests", "20",
        "--model", OLMOCR_MODEL,
        "--markdown",
        "--pdfs", s3_pdf_path,
    ]
    
    logger.info(f"Running OCR pipeline for: {s3_pdf_path}")
    logger.info(f"Command: {' '.join(cmd[:6])}... --pdfs {s3_pdf_path}")
    
    p = subprocess.run(cmd, capture_output=True, text=True)
    success = (p.returncode == 0)
    
    work_item_id = extract_work_item_id(p.stdout + p.stderr)
    
    logger.info(f"Pipeline completed - success: {success}, work_item_id: {work_item_id}")
    
    return success, p.stdout, p.stderr, work_item_id


def download_pdf_from_s3(file_name: str, local_path: str) -> bool:
    s3_key = f"{S3_UPLOADS_PREFIX}/{file_name}"
    try:
        logger.info(f"Downloading s3://{S3_BUCKET}/{s3_key} to {local_path}")
        s3_client.download_file(S3_BUCKET, s3_key, local_path)
        return True
    except ClientError as e:
        logger.error(f"Failed to download from S3: {e}")
        return False


def upload_figures_to_s3(local_dir: str, work_item_id: str) -> list[str]:

    figures_dir = Path(local_dir) / 'figures'
    uploaded_urls = []
    
    if not figures_dir.exists():
        logger.warning(f"Figures directory not found: {figures_dir}")
        return uploaded_urls
    
    for fig_file in figures_dir.glob('*.jpg'):
        s3_key = f"{S3_IMAGE_PREFIX}/{work_item_id}/{fig_file.name}"
        try:
            logger.info(f"Uploading {fig_file.name} to s3://{S3_BUCKET}/{s3_key}")
            s3_client.upload_file(
                str(fig_file), 
                S3_BUCKET, 
                s3_key,
                ExtraArgs={'ContentType': 'image/jpeg'}
            )
            s3_url = f"s3://{S3_BUCKET}/{s3_key}"
            uploaded_urls.append(s3_url)
        except ClientError as e:
            logger.error(f"Failed to upload {fig_file.name}: {e}")
    
    logger.info(f"Uploaded {len(uploaded_urls)} figures to S3")
    return uploaded_urls


def extract_and_upload_figures(file_name: str, work_item_id: str) -> tuple[bool, list[str], dict]:
    with tempfile.TemporaryDirectory() as temp_dir:
        local_pdf = os.path.join(temp_dir, file_name)
        if not download_pdf_from_s3(file_name, local_pdf):
            return False, [], {}
        
        output_dir = os.path.join(temp_dir, 'output')
        try:
            extractor = get_figure_extractor()
            results = extractor.extract_from_pdf(
                pdf_path=local_pdf,
                output_dir=output_dir,
            )
            logger.info(f"Extracted {len(results.get('extracted_elements', []))} figures")
        except Exception as e:
            logger.error(f"Figure extraction failed: {e}", exc_info=True)
            return False, [], {}
        
        uploaded_urls = upload_figures_to_s3(output_dir, work_item_id)
        
        return True, uploaded_urls, results


async def send_callback(payload: dict):
    try:
        async with httpx.AsyncClient(timeout=300) as client:
            response = await client.post(CALLBACK_URL, json=payload)
            response.raise_for_status()
            logger.info(f"Callback successful - Status: {response.status_code}")
            return True
    except httpx.ConnectError as e:
        logger.error(f"Callback connection error: {e}")
    except httpx.TimeoutException as e:
        logger.error(f"Callback timeout: {e}")
    except httpx.HTTPStatusError as e:
        logger.error(f"Callback HTTP error: {e.response.status_code} - {e.response.text[:500]}")
    except Exception as e:
        logger.error(f"Callback unexpected error: {type(e).__name__}: {e}", exc_info=True)
    return False


async def process_ocr_task(file_name: str, subject_id: int):
    """Background task to process OCR, extract figures, and send callback."""
    try:
        logger.info(f"Starting OCR task for file: {file_name}, subject_id: {subject_id}")
        
        ocr_success, stdout, stderr, work_item_id = run_ocr_pipeline(file_name)
        
        figure_success = False
        figure_urls = []
        figure_count = 0
        
        if ocr_success and work_item_id:
            logger.info(f"Starting figure extraction for work_item_id: {work_item_id}")
            figure_success, figure_urls, extraction_results = extract_and_upload_figures(file_name, work_item_id)
            figure_count = len(figure_urls)
        elif ocr_success:
            logger.warning("OCR succeeded but no work_item_id found, skipping figure extraction")
        
        payload = {
            "file_name": file_name,
            "subject_id": subject_id,
            "work_item_id": work_item_id,
            "status": "done" if ocr_success else "error",
            "figure_extraction": {
                "success": figure_success,
                "count": figure_count,
                "s3_prefix": f"s3://{S3_BUCKET}/{S3_IMAGE_PREFIX}/{work_item_id}/" if work_item_id else None,
                "urls": figure_urls,
            },
            "stdout_tail": stdout[-4000:] if stdout else "",
            "stderr_tail": stderr[-4000:] if stderr else "",
        }
        
        if ocr_success and work_item_id:
            payload["markdown_s3_path"] = f"s3://{S3_BUCKET}/{S3_WORKSPACE}/results/{work_item_id}/"
        
        logger.info(f"Sending callback for file: {file_name}, work_item_id: {work_item_id}, figures: {figure_count}")
        logger.info(f"Callback Payload: {json.dumps(payload, ensure_ascii=False)}")
        await send_callback(payload)
        
    except Exception as e:
        logger.error(f"Background task failed for {file_name}: {type(e).__name__}: {e}", exc_info=True)
        # Try to send error callback
        try:
            error_payload = {
                "file_name": file_name,
                "subject_id": subject_id,
                "work_item_id": None,
                "status": "error",
                "error": str(e),
            }
            await send_callback(error_payload)
        except Exception as cb_err:
            logger.error(f"Failed to send error callback: {cb_err}")


@app.post("/ocr")
async def ocr(
    request: OCRRequest,
    background_tasks: BackgroundTasks,
    x_api_key: str | None = Header(default=None),
):
    logger.info(f"Received OCR request for file: {request.file_name}, subject_id: {request.subject_id}")
    
    if WSL_SHARED_SECRET and x_api_key != WSL_SHARED_SECRET:
        logger.warning(f"Unauthorized request for file: {request.file_name}")
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    background_tasks.add_task(process_ocr_task, request.file_name, request.subject_id)
    
    return {
        "file_name": request.file_name,
        "subject_id": request.subject_id,
        "accepted": True,
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
