# Custom Strata Manager on top of the official Strata 0.2.33 CUDA 13 runtime.
# The upstream image supplies Control 0.1.83 and the matching NVIDIA engine.
FROM ghcr.io/niko1221/strata:0.2.33-cuda13

WORKDIR /app

COPY strata_manager.py /app/strata_manager.py
COPY strata_manager/ /app/strata_manager/

# Force CPU-only Vision reader, regardless of model configuration.
COPY docker/patch_strata_vision.py /tmp/patch_strata_vision.py
RUN /opt/strata/terminal/python/bin/python3.12 /tmp/patch_strata_vision.py \
    && rm -f /tmp/patch_strata_vision.py

# Qwen4 Vision is handled by the updated upstream engine.
# Do not overlay /opt/strata/components with a host directory: that would hide
# the engine shipped in this image and could leave the old q4-lite component active.

# llamAmpere lifecycle uses the Docker Engine HTTP API via Python stdlib; no pip required.

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/opt/strata/terminal/python/bin/python3.12", "/app/strata_manager.py"]
