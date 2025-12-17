import json
import os
from datetime import datetime

class AuditLogger:
    def __init__(self, log_dir: str = "logs", filename_prefix: str = "run"):
        # Base directory is the parent of the current script (src folder)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
        # parent directory of the base directory (e.g. projects/intelligent-geoquery-expansion-using-geovectors-and-llms)
        parent_dir = os.path.abspath(os.path.join(base_dir, os.pardir))
        
        log_dir = os.path.join(parent_dir, log_dir.strip("./"))
        os.makedirs(log_dir, exist_ok=True)

        # One file per day (e.g., geoquery_run_20251109.jsonl)
        date_str = datetime.now().strftime("%Y%m%d")
        self.log_path = os.path.abspath(
            os.path.join(log_dir, f"{filename_prefix}_{date_str}.jsonl")
        )

        print(f"[AuditLogger] Daily log file: {self.log_path}")
    
    def log(self, record: dict):
        """Append one JSON record per line to the audit log."""
        record["timestamp"] = datetime.now().isoformat()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def info(self, message: str):
        """Optional simple console + log info."""
        record = {"event": "info", "message": message}
        self.log(record)
        print(f"[INFO] {message}")
