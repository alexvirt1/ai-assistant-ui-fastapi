"""GET /api/cloud: which cloud models are available, and what they cost this month."""

from fastapi import APIRouter, Depends

from ..identity import current_user_id
from . import models, usage

router = APIRouter(prefix="/api/cloud", tags=["cloud"])


@router.get("")
async def cloud_status(user_id: str = Depends(current_user_id)) -> dict:
    spec = models.default_model()
    try:
        spent = await usage.month_total(user_id)
    except Exception:
        spent = None
    return {
        "configured": spec is not None,
        # The default (Auto mode escalates to it; a chat in Cloud mode uses it
        # unless it picked another), and every model a chat may pick.
        "model": spec.describe() if spec else None,
        "models": [m.describe() for m in models.available_models()],
        "budget_usd": usage.budget_usd(),
        "month_spent_usd": None if spent is None else round(spent, 4),
    }
