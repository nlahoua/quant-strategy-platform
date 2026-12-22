import os
import tempfile

# Service modules read their configuration at import time.
_TMP = tempfile.mkdtemp(prefix="qsp-test-")
os.environ.setdefault("QSP_DATA_DIR", _TMP)
os.environ.setdefault("QSP_ADMIN_TOKEN", "test-admin-token")
os.environ.setdefault("QSP_VERIFY_LEASES", "false")
