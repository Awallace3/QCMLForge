SPHINXBUILD ?= sphinx-build
SPHINXOPTS ?= -W

.PHONY: help Makefile
help:
	$(SPHINXBUILD) -M help . _build

%: Makefile
	$(SPHINXBUILD) -M $@ . _build $(SPHINXOPTS)
