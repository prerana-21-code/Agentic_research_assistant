"""API routes for Report metadata records."""

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import get_report_repo
from app.database.repositories import ReportRepository
from app.schemas.report import ReportResponse, ReportUpdate

router = APIRouter(prefix="/api/v1/reports", tags=["Reports"])


@router.get(
    "/{report_id}",
    response_model=ReportResponse,
    summary="Get report metadata record",
)
def get_report(
    report_id: int,
    repo: ReportRepository = Depends(get_report_repo),
) -> ReportResponse:
    """Retrieve a Report metadata record by ID."""
    report = repo.get_by_id(report_id)
    return ReportResponse.model_validate(report)


@router.patch(
    "/{report_id}",
    response_model=ReportResponse,
    summary="Update report metadata record",
)
def update_report(
    report_id: int,
    payload: ReportUpdate,
    repo: ReportRepository = Depends(get_report_repo),
) -> ReportResponse:
    """Update Report status, file_path, paper_count, or error_message."""
    updates = payload.model_dump(exclude_unset=True)
    updated = repo.update(report_id, updates)
    return ReportResponse.model_validate(updated)


@router.delete(
    "/{report_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a report database record",
)
def delete_report_record(
    report_id: int,
    repo: ReportRepository = Depends(get_report_repo),
) -> Response:
    """Delete only the database Report record; does not delete any physical PDF file."""
    repo.delete_record(report_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
