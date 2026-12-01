# =============================================================================
#  particle_system
#
#  Workspace layout:
#    engine/             reusable Vulkan engine (carried over from scop)
#      shaders/          GLSL sources; shaders/spv/ = committed SPIR-V fallback
#    particle_system/    the app: what the subject asks for
#    scripts/            deps.sh, check_learn.py, learn_issues.py
#    learn/              the learning plan (learn_es/ = Spanish mirror)
#
#  Cargo finds the sources itself: adding a .rs file only needs a `mod` line.
#  Shaders are compiled by engine/build.rs (falls back to shaders/spv/ when
#  glslc isn't installed).
# =============================================================================

NAME		:=	particle_system
BIN			:=	target/release/$(NAME)
N			?=	1000000
ARGS		?=

# ==========================
# Toolchain
# ==========================
# rustup and the LunarG SDK install into the home folder, so they must be found
# even in the same `make` run that installed them (no shell restart needed).
SDK_DIR		:=	$(HOME)/.local/vulkan-sdk
SDK_BIN		:=	$(firstword $(wildcard $(SDK_DIR)/*/x86_64/bin))
export PATH	:=	$(HOME)/.cargo/bin:$(if $(SDK_BIN),$(SDK_BIN):)$(PATH)

SHADERS		:=	$(wildcard engine/shaders/*.vert engine/shaders/*.frag engine/shaders/*.comp)
# § 5: the app's own shaders; they #include "particle.glsl" from the same folder.
APP_SHADERS	:=	$(wildcard $(NAME)/shaders/*.vert $(NAME)/shaders/*.frag $(NAME)/shaders/*.comp)
MAKEFLAGS	+=	--no-print-directory

# ==========================
# Colours
# ==========================
GREEN		= \033[0;32m
BLUE		= \033[0;34m
CYAN		= \033[0;36m
YELLOW		= \033[0;33m
RED			= \033[0;31m
MAGENTA		= \033[0;35m
BOLD		= \033[1m
RESET		= \033[0m

# ==========================
# Targets
# ==========================
# The subject's one-liner: check/install dependencies, then build.
all: deps $(NAME)

deps:
	@sh scripts/deps.sh

# Always hand over to cargo: it knows what changed (sources, shaders, Cargo.lock).
$(NAME):
	@printf "$(CYAN)$(BOLD)\n  Building $(NAME) (release)...$(RESET)\n\n"
	@cargo build --release
	@$(MAKE) banner
	@printf "$(GREEN)$(BOLD) [$(NAME) compiled successfully]$(RESET)\n\n"

# ==========================
# Run
# ==========================
# make run N=3m            particle count (also: 500k, 1e6, 2^20, pi, lots, max…)
# make run ARGS="--vsync"  extra flags
run: $(NAME)
	@printf "$(GREEN)$(BOLD)  Starting $(NAME) with $(N) particles...$(RESET)\n\n"
	@./$(BIN) $(N) $(ARGS)

# § 3: fill N values on the GPU and check every one.
compute-test: $(NAME)
	@./$(BIN) --compute-test $(N)

# § 5: check the init shader's sphere and cube on a test buffer.
init-test: $(NAME)
	@./$(BIN) --init-test

# Debug build: Vulkan validation layer on, no optimisation. Never measure fps here.
debug:
	@printf "$(RED)$(BOLD)  Debug build (validation layer on) — fps numbers are meaningless here$(RESET)\n\n"
	@cargo run -p $(NAME) -- $(N) $(ARGS)

# ==========================
# Tests and checks
# ==========================
test:
	@printf "$(YELLOW)$(BOLD)\n  Running unit tests...$(RESET)\n\n"
	@cargo test
	@printf "$(GREEN)$(BOLD)\n  [All tests passed]$(RESET)\n\n"

# Lint + formatting, warnings as errors.
check:
	@cargo clippy --all-targets -- -D warnings
	@cargo fmt --check
	@printf "$(MAGENTA)$(BOLD)  [clippy and fmt clean]$(RESET)\n\n"

fmt:
	@cargo fmt
	@printf "$(BLUE)  Formatted$(RESET)\n"

# ==========================
# Shaders
# ==========================
# Refresh the committed SPIR-V fallback (run after editing any shader).
spv:
	@command -v glslc >/dev/null || { printf "$(RED)  glslc not found: run 'make deps' (or 'make sdk')$(RESET)\n"; exit 1; }
	@mkdir -p engine/shaders/spv $(NAME)/shaders/spv
	@for s in $(SHADERS); do \
		glslc "$$s" -o "engine/shaders/spv/$$(basename $$s).spv" && printf "$(CYAN)  compiled$(RESET) %s\n" "$$s"; \
	done
	@for s in $(APP_SHADERS); do \
		glslc "$$s" -I $(NAME)/shaders -o "$(NAME)/shaders/spv/$$(basename $$s).spv" && printf "$(CYAN)  compiled$(RESET) %s\n" "$$s"; \
	done

# Download the LunarG Vulkan SDK (glslc) into the home folder — no admin rights.
sdk:
	@sh scripts/deps.sh --install-sdk

# ==========================
# Learning plan
# ==========================
learn:
	@python3 scripts/check_learn.py

# Mirror learn/PROGRESS.md into GitHub issues. Dry run first, then the real one.
issues:
	@python3 scripts/learn_issues.py sync --dry-run

issues-sync:
	@python3 scripts/learn_issues.py sync

# ==========================
# Toolchain report
# ==========================
# Run this first on any machine that won't build (e.g. a campus machine).
env:
	@printf "$(CYAN)$(BOLD)\n  Toolchain$(RESET)\n\n"
	@printf "    %-14s %s\n" "cargo"   "$$(cargo --version 2>/dev/null || echo '(not found — make deps)')"
	@printf "    %-14s %s\n" "rustc"   "$$(rustc --version 2>/dev/null || echo '(not found)')"
	@printf "    %-14s %s\n" "glslc"   "$$(command -v glslc 2>/dev/null || echo '(not found — committed SPIR-V will be used)')"
	@printf "    %-14s %s\n" "make"    "$$($(MAKE) --version 2>/dev/null | head -1)"
	@printf "    %-14s %s\n" "uname"   "$$(uname -srm)"
	@printf "$(CYAN)$(BOLD)\n  Vulkan$(RESET)\n\n"
	@if command -v vulkaninfo >/dev/null 2>&1; then \
		vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|apiVersion|driverName' | head -6 | sed 's/^/    /'; \
	else \
		printf "    $(YELLOW)-$(RESET) vulkaninfo not installed (the app prints the GPU at startup instead)\n"; \
	fi
	@printf "$(CYAN)$(BOLD)\n  Optional tools$(RESET)\n\n"
	@for t in python3 gh git vulkaninfo; do \
		p=$$(command -v $$t 2>/dev/null); \
		if [ -n "$$p" ]; then \
			printf "    $(GREEN)✓$(RESET) %-12s %s\n" "$$t" "$$p"; \
		else \
			printf "    $(YELLOW)-$(RESET) %-12s (not installed)\n" "$$t"; \
		fi; \
	done
	@printf "\n"

# ==========================
# Count lines of code
# ==========================
cloc:
	@printf "$(CYAN)$(BOLD)\n  Lines of code:$(RESET)\n\n"
	@find engine particle_system -path '*/target' -prune -o \
		\( -name '*.rs' -o -name '*.comp' -o -name '*.vert' -o -name '*.frag' \) -print | \
		xargs wc -l | sort -rn | head -30
	@printf "\n"

# ==========================
# Show the source tree
# ==========================
list:
	@printf "$(CYAN)$(BOLD)\n  engine/src:$(RESET)\n"
	@for f in engine/src/*.rs; do printf "    $(GREEN)→$(RESET) $$f\n"; done
	@printf "$(CYAN)$(BOLD)\n  particle_system/src:$(RESET)\n"
	@for f in particle_system/src/*.rs; do printf "    $(GREEN)→$(RESET) $$f\n"; done
	@printf "$(CYAN)$(BOLD)\n  Shaders:$(RESET)\n"
	@for f in $(SHADERS) $(APP_SHADERS); do printf "    $(YELLOW)→$(RESET) $$f\n"; done
	@printf "\n"

# ==========================
# Push to GitHub
# ==========================
# Usage: make push MSG="commit message"
MSG			?=	update: $(shell date "+%Y-%m-%d %H:%M")
BRANCH		:=	$(shell git rev-parse --abbrev-ref HEAD 2>/dev/null)

push:
	@printf "$(YELLOW)$(BOLD)\n  Pushing to GitHub ($(BRANCH))...$(RESET)\n\n"
	@git add -A
	@if git diff --cached --quiet; then \
		printf "$(CYAN)  Nothing to commit, pushing anyway...$(RESET)\n"; \
	else \
		git commit -m "$(MSG)"; \
	fi
	@git push origin $(BRANCH)
	@printf "$(GREEN)$(BOLD)\n  [Pushed to $(BRANCH)]$(RESET)\n\n"

# ==========================
# Banner
# ==========================
banner:
	@# `clear` lives in ncurses-bin, which a minimal VM may not have: skip it
	@# rather than fail the build for a cosmetic reason.
	@if [ -t 1 ] && [ -n "$$TERM" ] && command -v clear >/dev/null 2>&1; then clear; fi
	@printf "\n$(CYAN)"
	@sleep 0.08
	@printf "%s\n" "                      __  _      __                          __               "
	@sleep 0.08
	@printf "%s\n" "    ____  ____ ______/ /_(_)____/ /__       _______  _______/ /____  ____ ___ "
	@sleep 0.08
	@printf "%s\n" "   / __ \\/ __ \`/ ___/ __/ / ___/ / _ \\     / ___/ / / / ___/ __/ _ \\/ __ \`__ \\"
	@sleep 0.08
	@printf "%s\n" "  / /_/ / /_/ / /  / /_/ / /__/ /  __/    (__  ) /_/ (__  ) /_/  __/ / / / / /"
	@sleep 0.08
	@printf "%s\n" " / .___/\\__,_/_/   \\__/_/\\___/_/\\___/____/____/\\__, /____/\\__/\\___/_/ /_/ /_/ "
	@sleep 0.08
	@printf "%s\n" "/_/                                /_____/    /____/                          "
	@printf "$(RESET)\n"

# ==========================
# Clean
# ==========================
clean:
	@cargo clean -p $(NAME) -p engine
	@printf "$(BLUE)\n  Cleansed$(RESET)\n"

fclean:
	@cargo clean
	@printf "$(BLUE)  More Cleansed$(RESET)\n\n"

re: fclean all

# ==========================
# Help
# ==========================
help:
	@printf "\n$(CYAN)$(BOLD)  particle_system — available commands$(RESET)\n\n"
	@printf "  $(GREEN)make$(RESET)                  — check/install dependencies, then build (release)\n"
	@printf "  $(GREEN)make run$(RESET)              — build and run (N=1m, N=3m, N=lots…; ARGS=\"--vsync\")\n"
	@printf "  $(GREEN)make compute-test$(RESET)     — GPU compute self-test on N values\n"
	@printf "  $(GREEN)make init-test$(RESET)        — check the init shader (sphere + cube) on a test buffer\n"
	@printf "  $(GREEN)make debug$(RESET)            — debug build + run with the validation layer\n"
	@printf "  $(GREEN)make test$(RESET)             — unit tests\n"
	@printf "  $(GREEN)make check$(RESET)            — clippy (warnings as errors) + fmt check\n"
	@printf "  $(GREEN)make fmt$(RESET)              — format the code\n"
	@printf "  $(GREEN)make spv$(RESET)              — recompile the committed SPIR-V fallback\n"
	@printf "  $(GREEN)make deps$(RESET)             — check for (and install) Rust, glslc, Vulkan\n"
	@printf "  $(GREEN)make sdk$(RESET)              — download the Vulkan SDK (glslc) into ~ (no admin)\n"
	@printf "  $(GREEN)make env$(RESET)              — report the toolchain and GPU (run this if the build fails)\n"
	@printf "  $(GREEN)make learn$(RESET)            — check the learning plan files\n"
	@printf "  $(GREEN)make issues$(RESET)           — preview the GitHub issues sync (issues-sync applies it)\n"
	@printf "  $(GREEN)make cloc$(RESET)             — count lines of code per file\n"
	@printf "  $(GREEN)make list$(RESET)             — list sources and shaders\n"
	@printf "  $(GREEN)make push$(RESET)             — commit and push to GitHub (MSG=\"...\")\n"
	@printf "  $(GREEN)make clean / fclean / re$(RESET)\n"
	@printf "\n$(CYAN)  Usage:$(RESET)\n"
	@printf "  $(YELLOW)./$(BIN) [count] [--vsync] [--compute-test | --init-test]$(RESET)\n\n"

.PHONY: all deps $(NAME) run compute-test init-test debug test check fmt spv sdk learn issues issues-sync env cloc list push banner clean fclean re help