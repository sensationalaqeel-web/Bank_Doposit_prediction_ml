"""
Streamlit Web Application: Bank Marketing Subscription Prediction
Root launcher forwarding to Bank-Marketing-ML/app.py
"""

import os
import sys
from pathlib import Path

# Adjust path so Bank-Marketing-ML is primary
current_dir = Path(__file__).resolve().parent
target_dir = current_dir / "Bank-Marketing-ML"

if target_dir.exists():
    os.chdir(str(target_dir))
    if str(target_dir) not in sys.path:
        sys.path.insert(0, str(target_dir))

# Execute the main application
app_path = target_dir / "app.py" if target_dir.exists() else current_dir / "app.py"
with open(app_path, "r", encoding="utf-8") as f:
    code = f.read()

exec(code, {"__name__": "__main__", "__file__": str(app_path)})
