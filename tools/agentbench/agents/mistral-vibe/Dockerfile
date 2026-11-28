# Mistral Vibe 3.0.3 (Apache-2.0, mistralai/mistral-vibe; PyPI mistral-vibe). Every package (from requirements.txt
# made by `uv pip compile --generate-hashes`) is installed from PyPI as a wheel checked against its hash, without
# resolving anything further (--no-deps). The venv is built on the same Python image as the task image
# (python:3.12-slim, 3.12.15), so it runs unchanged there.
ARG TASK_IMAGE
FROM python:3.12-slim@sha256:02108f5d322dd89f1c9e552442c25acb0543dfdbc455693a5599624f20d9155d AS install
COPY agentbench/agents/mistral-vibe/requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/agent \
 && /opt/agent/bin/pip install --no-cache-dir --disable-pip-version-check --no-deps --require-hashes \
      --only-binary :all: -r /tmp/requirements.txt \
 && test "$(/opt/agent/bin/python -c 'import importlib.metadata as m; print(m.version("mistral-vibe"))')" = 3.0.3

FROM ${TASK_IMAGE}
COPY --from=install /opt/agent /opt/agent
COPY agentbench/bridge.py agentbench/common/entry.sh agentbench/common/finalize.sh /opt/agentbench/
COPY agentbench/agents/mistral-vibe/run.sh /opt/agentbench/run.sh
COPY agentbench/agents/mistral-vibe/config.toml /opt/agentbench/vibe-config.toml
RUN sh /opt/agentbench/finalize.sh
LABEL agentbench.agent=mistral-vibe agentbench.agent.version="mistral-vibe 3.0.3 (PyPI wheel mistral_vibe-3.0.3-cp312-abi3-manylinux_2_28_x86_64.whl sha256:28a2b1f6ae8580853492f2d1aca883901fc4dc062ce484a6057acc0a0bf38521)"
# Vibe 3 uses the native CLI and app server. The benchmark settings live in config.toml.
ENV NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
