import logging
import re
from datetime import datetime, timezone
from pathlib import PurePath
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError

from common import auth
from common.dependencies import (
    get_document_recognition_service,
    get_minio_service,
    get_processing_request_service,
)
from components.services.document_recognition import (
    DocumentRecognitionError,
    DocumentRecognitionService,
    InactivePresetError,
    InvalidDocumentError,
    MAX_PDF_BYTES,
    ScenarioSelectionError,
)
from components.services.minio import MinioService
from components.services.processing_request import ProcessingRequestService
from schemas.document_recognition import DocumentRecognizeMetadata, DocumentRecognizeResponse
from schemas.processing_request import ProcessingRequestCreateSchema, ProcessingRequestStageSchema


router = APIRouter(prefix="/api/v1/documents", tags=["Document recognition"])
logger = logging.getLogger(__name__)


@router.post("/recognize-multipart", response_model=DocumentRecognizeResponse)
async def recognize_pdf_multipart(
    file: Annotated[UploadFile, File(description="PDF document")] = None,
    metadata: Annotated[
        str,
        Form(
            description="Scenario selector in JSON",
            example='{"scenario":"ttn_extraction","prompt_id":"1"}',
        ),
    ] = '{"scenario":"ttn_extraction","prompt_id":"1"}',
    document_recognition_service: Annotated[
        DocumentRecognitionService, Depends(get_document_recognition_service)
    ] = None,
    processing_request_service: Annotated[
        ProcessingRequestService, Depends(get_processing_request_service)
    ] = None,
    minio_service: Annotated[MinioService, Depends(get_minio_service)] = None,
    current_user=Depends(auth.get_current_user),
    http_request: Request = None,
):
    """Recognize a PDF with an existing scenario and return its JSON result.

    Pages with usable embedded text are processed as text. A scanned page is
    rendered and transcribed by the configured vision model before the scenario
    prompt is applied to the complete page-labelled document.
    """
    try:
        metadata_obj = DocumentRecognizeMetadata.model_validate_json(metadata)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=f"Invalid metadata JSON: {error}") from error

    if file is None:
        raise HTTPException(status_code=422, detail="PDF file is required")
    filename = file.filename or "document.pdf"
    if not (filename.lower().endswith(".pdf") or file.content_type == "application/pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF is larger than the allowed 50 MB")
    request_id = uuid4()
    started_at = datetime.now(timezone.utc)
    processing_request_service.create(
        ProcessingRequestCreateSchema(
            id=request_id,
            user_id=current_user.id,
            ip=http_request.client.host if http_request and http_request.client else None,
            stages=[
                ProcessingRequestStageSchema(
                    stage="document_received",
                    timestamp=started_at,
                    processing_result={
                        "filename": filename,
                        "content_type": file.content_type,
                        "size_bytes": len(pdf_bytes),
                        "metadata": metadata_obj.model_dump(mode="json"),
                    },
                )
            ],
        )
    )

    try:
        safe_filename = PurePath(filename.replace("\\", "/")).name
        safe_filename = re.sub(
            r"[^A-Za-z0-9А-Яа-яЁё._-]+",
            "_",
            safe_filename,
        ).strip("._") or "document.pdf"
        if not safe_filename.lower().endswith(".pdf"):
            safe_filename += ".pdf"

        scenario_folder = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            metadata_obj.scenario,
        ).strip("._-") or "unknown-scenario"
        object_key = (
            f"{minio_service.document_prefix}/"
            f"{scenario_folder}/"
            f"{started_at:%Y/%m/%d}/"
            f"{request_id}/"
            f"{safe_filename}"
        )
        file_id = minio_service.save_file(
            pdf_bytes,
            content_type="application/pdf",
            bucket=minio_service.document_bucket,
            object_name=object_key,
        )
        processing_request_service.append_stage(
            request_id,
            ProcessingRequestStageSchema(
                stage="document_uploaded",
                timestamp=datetime.now(timezone.utc),
                processing_result={
                    "file_id": file_id,
                    "file_storage": "minio",
                    "bucket": minio_service.document_bucket,
                    "object_key": file_id,
                },
            ),
        )
        scenario, pages, result = await document_recognition_service.recognize(
            pdf_bytes=pdf_bytes,
            metadata=metadata_obj,
            request_id=request_id,
        )
    except ScenarioSelectionError as error:
        _set_error_status(processing_request_service, request_id, "scenario_not_found")
        raise HTTPException(status_code=404, detail=str(error)) from error
    except InactivePresetError as error:
        _set_error_status(processing_request_service, request_id, "inactive_llm_preset")
        raise HTTPException(status_code=400, detail=str(error)) from error
    except InvalidDocumentError as error:
        _set_error_status(processing_request_service, request_id, "invalid_document")
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DocumentRecognitionError as error:
        _set_error_status(processing_request_service, request_id, "document_pipeline_error")
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.exception("PDF recognition failed for request %s", request_id)
        _set_error_status(processing_request_service, request_id, type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail="Document recognition failed; inspect web-api logs for details",
        ) from error

    finished_at = datetime.now(timezone.utc)
    processing_request_service.append_stage(
        request_id,
        ProcessingRequestStageSchema(
            stage="request_processed",
            timestamp=finished_at,
            metrics={"duration_ms": (finished_at - started_at).total_seconds() * 1000},
            processing_result={"pages_count": len(pages)},
            extra={"status": "success"},
        ),
    )
    processing_request_service.set_status(request_id, "success", finished_at=finished_at)
    return DocumentRecognizeResponse(
        request_id=request_id,
        scenario=scenario.name,
        version=scenario.version,
        pages=pages,
        result=result,
    )


def _set_error_status(
    processing_request_service: ProcessingRequestService,
    request_id,
    error_type: str,
) -> None:
    processing_request_service.append_stage(
        request_id,
        ProcessingRequestStageSchema(
            stage="document_recognition_failed",
            timestamp=datetime.now(timezone.utc),
            extra={"error_type": error_type},
        ),
    )
    processing_request_service.set_status(
        request_id,
        "error",
        finished_at=datetime.now(timezone.utc),
    )
