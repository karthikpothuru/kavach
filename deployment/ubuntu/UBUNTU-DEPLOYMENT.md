# KAVACH v3.5.1 • Ubuntu MaaS
Use only synthetic data and simulated transactions on an authorized private host. Obtain all three ZIPs, RELEASE-MANIFEST.json, PACKAGING-VALIDATION.md and SHA256SUMS.txt together in a new private directory. Verify the checksum file against the trusted sender's digest before using it. Start Bash in that directory. Stop on any failed command. No GitHub, sudo, Docker or system package changes needed.

```bash
set -euo pipefail
umask 077
sha256sum SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
export KAVACH_PYTHON="$(command -v python3.13)"
"$KAVACH_PYTHON" -V
"$KAVACH_PYTHON" -m pip --version || "$KAVACH_PYTHON" -m ensurepip --version
uname -m
cat /etc/os-release
getconf GNU_LIBC_VERSION
df -h "$HOME" /tmp
free -h
command -v git || echo 'Git optional'
export B="$HOME/kavach351-maas"
mkdir -m 700 "$B"
"$KAVACH_PYTHON" -m zipfile -e KAVACH-v3.5.1-Ubuntu-MaaS-source.zip "$B/source"
"$KAVACH_PYTHON" -m zipfile -e KAVACH-v3.5.1-Ubuntu-MaaS-wheelhouse.zip "$B/wheels"
"$KAVACH_PYTHON" -m zipfile -e KAVACH-v3.5.1-Ubuntu-MaaS-deployment-kit.zip "$B/kit"
diff -qr "$B/kit/deployment/ubuntu" "$B/source/deployment/ubuntu"
```

The source root contains src, data, tests and deployment/ubuntu directly. The kit duplicates only deployment/ubuntu. Wheels sit under app and phoenix with a shared SHA256SUMS.txt. Keep the source unchanged. For repeat sessions start here, adjusting Python if an authorized interpreter uses another absolute path.

```bash
export B="$HOME/kavach351-maas"
export KAVACH_HOME="$B/state"
export KAVACH_PYTHON="$(command -v python3.13)"
cd "$B/source"
D=deployment/ubuntu
chmod u+x "$D"/*.sh
```

Target Ubuntu 22.04 x86_64, glibc 2.35, standard CPython 3.13.5 with ssl, sqlite, venv, ensurepip and working pidfds. Check pip 25.1 or compatible bundled pip. Confirm actual disk quota including temp space and backup capacity. Allow at least 6 GiB free as a planning estimate plus growth. Measure available RAM and CPU under load. Confirm the six-hour reset deadline, approved encrypted persistent destination, outbound gateway authorization, terminal access, local ports and background session policy with the operator. No assumption of persistent storage or internet. Start on a clean account with free ports.

```bash
bash "$D/preflight.sh" --wheelhouse "$B/wheels"
bash "$D/install.sh" --wheelhouse "$B/wheels"
bash "$D/run_regression.sh"
bash "$D/run_golden_eval.sh"
```

Run tests once per installation before live use. For repository-only installation omit the wheelhouse ZIP extraction and use `bash "$D/preflight.sh"` then `bash "$D/install.sh" --online` only with an approved pip repository and trusted CA. Verify the available files against the corresponding signed-off checksum entries individually if no wheelhouse was transferred. Installation requires binary distributions with matching hashes. Never put repository credentials in URLs. Stop if dependencies cannot be obtained.

### Configure and launch
Use a private interactive terminal. Obtain the approved HTTPS API prefix (without chat/completions), structured chat model ID, embedding provider and model ID, approved dimension, optional corporate CA PEM absolute path and csv or pdf. Never paste a token as a model, URL or command. Enable only approved synthetic content transfer to MaaS. The template uses development mode for verified TLS, Chroma memory, normalized embeddings, 5 s connect timeout, 55 s chat and 30 s embedding timeout with retry limits 1 and 2. The wrapper sets KAVACH_PROVIDER_MODE=live and KAVACH_PROVIDER_CONFIG. It uses MAAS_API_KEY_SOURCE=file and MAAS_API_KEY_FILE with a hidden prompt and mode 600. The existing MAAS_API_KEY environment alternative is deliberately unused.

```bash
bash "$D/configure.sh"
bash "$D/check_providers.sh"
```

If dimensions are unknown enter auto for discovery only. Confirm the result with the owner, run configure.sh again with the approved integer, type CHANGE when prompted, and rerun check_providers.sh. If MaaS embeddings are unavailable, the existing huggingface option requires a separately authorized compatible sentence-transformers and torch installation plus an approved complete local model directory. These extras are absent from the offline lock. Require a reviewed separate dependency set before using this option. No automatic download or substitution. Repeat ingestion after any model, dimension, source or vector configuration change. Replace local model files only under a new versioned path.

```bash
bash "$D/ingest.sh"
bash "$D/start_all.sh"
bash "$D/status.sh" --probe
```

Expect 60 products and successful document indexing. The ingestion stamp records verification. In-memory indexes rebuild when the customer application opens. Enter an independent strong synthetic reviewer credential at the hidden prompt. Background mode starts detached processes where permitted. Open http://127.0.0.1:8501 for customers, http://127.0.0.1:8502 for reviewers and http://127.0.0.1:6006 for Phoenix from the host or via approved private port forwarding. Never expose listeners publicly. Verify both UIs in a browser, since HTTP health alone cannot validate a Streamlit session. Both portals use KAVACH_RUNTIME under $KAVACH_HOME/data/runtime.

```bash
bash "$D/stop_all.sh"
```

For foreground mode after stopping, repeat the session exports and cd block in three terminals. Run one command per terminal in order.

```bash
bash "$D/start_phoenix.sh"
bash "$D/start_customer.sh"
bash "$D/start_reviewer.sh"
```

Each accepts --background separately. Use status.sh and stop_all.sh from another initialized shell. Use --help on each wrapper for syntax. Review UBUNTU-TESTING.md and the owner checklist before sign-off.
