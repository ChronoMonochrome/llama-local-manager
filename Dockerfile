FROM ghcr.io/niko1221/strata:0.2.23-cuda13

WORKDIR /app

COPY strata_manager.py /app/strata_manager.py

# Сохраняем tini для корректной обработки сигналов.
ENTRYPOINT ["/usr/bin/tini", "--"]

# Используем Python, встроенный в Strata.
CMD ["/opt/strata/terminal/python/bin/python3.12", "/app/strata_manager.py"]
