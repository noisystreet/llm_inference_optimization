# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= python3 -m sphinx
SOURCEDIR     = source
BUILDDIR      = _build
PORT          ?= 8000

# Put it first so that "make" without argument is like "make html".
.DEFAULT_GOAL := html

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile clean check check-rst check-spacing check-glossary check-markdown check-lint serve

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# 统一质量入口：RST 语法、CJK 间距、术语覆盖率、Markdown 行宽、sphinx-lint、ruff
check: check-rst check-spacing check-glossary check-markdown check-lint

check-rst:
	@bash scripts/check-rst.sh

check-spacing:
	@python3 scripts/check-cjk-spacing.py

check-glossary:
	@python3 scripts/validate-glossary.py

check-markdown:
	@python3 tools/check_markdown_width.py

check-lint:
	@sphinx-lint source
	@ruff check scripts tools
	@ruff format --check scripts tools

# 本地预览服务器（默认 8000 端口）
serve: html
	@echo "Open http://localhost:$(PORT)/ in your browser"
	@cd $(BUILDDIR)/html && python3 -m http.server $(PORT)

# 增强 clean
clean:
	rm -rf $(BUILDDIR)
