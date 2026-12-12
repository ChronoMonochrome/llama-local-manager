FROM ghcr.io/niko1221/strata:0.2.29-cuda13

WORKDIR /app

COPY strata_manager.py /app/strata_manager.py
COPY strata_manager/ /app/strata_manager/

# Persist the Qwen4 custom-.strata Vision fixes in the image itself.
COPY docker/patch_strata_vision.py /tmp/patch_strata_vision.py
RUN /opt/strata/terminal/python/bin/python3.12 /tmp/patch_strata_vision.py \
    && rm -f /tmp/patch_strata_vision.py

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/opt/strata/terminal/python/bin/python3.12", "/app/strata_manager.py"]
