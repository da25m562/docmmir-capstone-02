.PHONY: install test prefetch all laptop prepare features train evaluate demo docker-build docker-all docker-demo clean
PRESET ?= medium
README ?= README.md

install:
	pip install -e ".[dev]"
test:
	pytest -q
prefetch:
	docmmir prefetch
# full pipeline: stream images -> features -> train (+ ablations) -> evaluate; writes workdir/results and updates the README
all:
	docmmir all --preset $(PRESET) --update-readme $(README)
laptop:
	$(MAKE) all PRESET=laptop
prepare:
	docmmir prepare --preset $(PRESET)
features:
	docmmir features
train:
	docmmir train
evaluate:
	docmmir evaluate --update-readme $(README)
demo:
	docmmir demo
docker-build:
	docker build -t docmmir-capstone .
docker-all:
	docker run --rm -it -v $(PWD)/workdir:/data/workdir -v docmmir-hf:/opt/hf docmmir-capstone all --preset $(PRESET)
docker-demo:
	docker run --rm -it -v $(PWD)/workdir:/data/workdir -v docmmir-hf:/opt/hf docmmir-capstone demo
clean:
	rm -rf workdir .pytest_cache
