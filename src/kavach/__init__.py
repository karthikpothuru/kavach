"""KAVACH synthetic insurance lifecycle POC."""

import os

# Generic provider/SDK switches may be inherited from the host. Only the
# separately configured, manually allowlisted AS-7 transport may export.
for _flag in ("LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
    os.environ[_flag] = "false"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
