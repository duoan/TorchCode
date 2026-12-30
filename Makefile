COMPOSE ?= $(shell \
	if command -v docker >/dev/null 2>&1; then \
		echo "docker compose"; \
	elif command -v podman >/dev/null 2>&1; then \
		echo "podman compose"; \
	else \
		echo "docker compose"; \
	fi)
CONTAINER ?= $(shell \
	if command -v docker >/dev/null 2>&1; then \
		echo "docker"; \
	elif command -v podman >/dev/null 2>&1; then \
		echo "podman"; \
	else \
		echo "docker"; \
	fi)

# Jupyter requires a login token: wait for the server, then print the login URL.
PRINT_URL = \
	for _ in $$(seq 30); do \
		token="$$( $(COMPOSE) exec -T torchcode jupyter server list 2>/dev/null \
			| sed -n 's/.*[?&]token=\([^ &]*\).*/\1/p' | head -n 1 )"; \
		[ -z "$$token" ] || break; \
		sleep 1; \
	done; \
	if [ -n "$$token" ]; then \
		echo "   Open http://localhost:8888/?token=$$token"; \
	else \
		echo "   Find the login URL with: $(COMPOSE) logs torchcode"; \
	fi

.PHONY: run run-build stop clean setup-local badges

run:
	@echo "Using compose backend: $(COMPOSE)"
	@echo "Pulling prebuilt image (if available)..."
	@pull_status=0; \
	images="$$( $(COMPOSE) config --images 2>/dev/null )"; \
	$(COMPOSE) pull || pull_status=$$?; \
	missing_images=""; \
	for image in $$images; do \
		if ! $(CONTAINER) image inspect "$$image" >/dev/null 2>&1; then \
			missing_images="$$missing_images $$image"; \
		fi; \
	done; \
	if [ -n "$$images" ] && [ -z "$$missing_images" ]; then \
		if [ $$pull_status -ne 0 ]; then \
			echo "Prebuilt image pull failed, but local compose images are available. Reusing them."; \
		fi; \
		$(COMPOSE) up -d --no-build; \
	else \
		echo "Prebuilt image unavailable for this platform. Building locally instead..."; \
		$(COMPOSE) up --build -d; \
	fi
	@echo ""
	@echo "🔥 TorchCode is running!"
	@$(PRINT_URL)
	@echo ""

run-build:
	@echo "Using compose backend: $(COMPOSE)"
	$(COMPOSE) up --build -d
	@echo ""
	@echo "🔥 TorchCode is running (local build)!"
	@$(PRINT_URL)
	@echo ""

stop:
	@echo "Using compose backend: $(COMPOSE)"
	$(COMPOSE) down

clean:
	@echo "Using compose backend: $(COMPOSE)"
	$(COMPOSE) down -v
	rm -f data/progress.json

setup-local:
	@mkdir -p notebooks/_original_templates
	@cp templates/*.ipynb notebooks/_original_templates/
	@cp templates/*.ipynb notebooks/
	@cp solutions/*.ipynb notebooks/
	@echo "✅ Local notebooks ready in ./notebooks/"

badges:
	python scripts/add_colab_badges.py
