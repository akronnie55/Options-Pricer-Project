from dotenv import load_dotenv

load_dotenv()

from engines.model import ModelInputs  # noqa: E402

from .inputs import get_inputs  # noqa: E402

__all__ = ["ModelInputs", "get_inputs"]
