import os
from typing import Optional 
from src.io import init_csv_log



def get_session_dirs(session_id: str) -> tuple[str, str, str]:
    """
    Returns (session_dir, images_dir, csv_path) and ensures dirs exist.
    """
    LOG_ROOT = os.path.join("experiments")
    session_dir = os.path.join(LOG_ROOT, session_id)
    images_dir = os.path.join(session_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    csv_path = os.path.join(session_dir, "run.csv")
    if not os.path.exists(csv_path):
        init_csv_log(csv_path)

    return session_dir, images_dir, csv_path
