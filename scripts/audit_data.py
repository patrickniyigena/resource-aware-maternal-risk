"""Usage: python scripts/audit_data.py"""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from maternal_risk.audit import run_audit
if __name__ == "__main__": print(json.dumps(run_audit(),indent=2))
