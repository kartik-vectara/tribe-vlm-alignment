PY := uv run python

.PHONY: all stimuli deploy tribe vlm analyze paper test clean-paper

all: stimuli tribe vlm analyze paper

test:
	uv run pytest -q

stimuli:
	$(PY) src/stimuli.py build
	$(PY) src/transcribe.py

deploy:
	cd deploy/truss_tribev2 && baseten model push --deployment-name ablation-v1 --tail --wait --deploy-timeout 60m

tribe:
	$(PY) src/tribe_client.py --batch data/clips/manifest.csv

vlm:
	$(PY) src/vlm_run.py

analyze:
	$(PY) src/features.py
	$(PY) src/analysis/e1_zero_shot.py
	$(PY) src/analysis/e2_mapping.py
	$(PY) src/analysis/e3_rsa.py
	$(PY) src/analysis/e4_localizer.py
	$(PY) src/analysis/transcript_compare.py
	$(PY) src/figures.py
	$(PY) src/paper_numbers.py

paper:
	cd paper && tectonic -X compile main.tex

clean-paper:
	rm -f paper/main.pdf paper/*.aux paper/*.log paper/*.bbl paper/*.blg
