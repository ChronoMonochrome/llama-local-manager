FROM ghcr.io/niko1221/strata:0.2.29-cuda13

WORKDIR /app

COPY strata_manager.py /app/strata_manager.py
COPY strata_manager/ /app/strata_manager/

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/opt/strata/terminal/python/bin/python3.12", "/app/strata_manager.py"]
