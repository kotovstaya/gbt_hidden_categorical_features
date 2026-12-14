# ── Как запускать по шагам ────────────────────────────────────────────
#
#   1. make install                   -- создать venv, поставить зависимости
#   2. make prep                      -- скачать 55 датасетов, детектировать hidden cats
#
#   3. Обучение (всё параллельно: make -jN train-all):
#
#      GBT бейзлайны:
#        make train-gbt               -- CatBoost / XGBoost / LightGBM
#
#      MLP варианты (каждый размер × baseline / emb / emb_matched; PLR только base):
#        make train-mlp               -- MLP [256,256,256] + emb + emb_matched + PLR
#        make train-mlp-small         -- MLP [128,128]     + emb + emb_matched
#        make train-mlp-large         -- MLP [512,512,512] + emb + emb_matched
#        make train-mlp-deep          -- MLP [256,256,256,256] + emb + emb_matched
#
#      Другие DL архитектуры (каждая × baseline / emb / PLR):
#        make train-resnet            -- ResNet + ResNet+emb + ResNet+PLR
#        make train-tabnet            -- TabNet + TabNet+emb + TabNet+PLR
#        make train-ft-transformer    -- FT-Transformer + FT-Transformer+emb + FT-Transformer+PLR
#
#      Дополнительно:
#        make train-noise             -- GBT+noise (train+test и train only)
#        make train-importance        -- GBT feature importance
#
#   4. make combine                   -- мержит всё, gaps, paired t-test
#   5. make analyze                   -- таблицы + графики + CSV
#
#   Быстрые команды:
#     make run                        -- всё последовательно
#     make run-quick                  -- 1 датасет, catboost, без PLR
#     make run-thresholds             -- sweep threshold=[5,10,20,50]
#
# ──────────────────────────────────────────────────────────────────────

PYTHON := .venv/bin/python
UV     := uv

# Fix libomp segfault on macOS (xgboost / lightgbm)
export OMP_NUM_THREADS := 1

.PHONY: venv install prep \
        train-gbt train-mlp train-mlp-small train-mlp-large train-mlp-deep \
        train-resnet train-ft-transformer train-tabnet \
        train-noise train-importance train-all \
        combine analyze run run-quick run-thresholds analysis-all clean

# ── Setup ──────────────────────────────────────────────────────────────

venv:
	$(UV) venv --python 3.12 .venv

install: venv
	$(UV) pip install --python .venv/bin/python -r requirements.txt

# ── Pipeline stages ───────────────────────────────────────────────────

prep: install
	$(PYTHON) run.py --stage prep

# GBT baselines
train-gbt: prep
	$(PYTHON) run.py --stage gbt

# MLP variants (by architecture size)
train-mlp: prep
	$(PYTHON) run.py --stage mlp

train-mlp-small: prep
	$(PYTHON) run.py --stage mlp --mlp-arch small

train-mlp-large: prep
	$(PYTHON) run.py --stage mlp --mlp-arch large

train-mlp-deep: prep
	$(PYTHON) run.py --stage mlp --mlp-arch deep

# Other DL architectures
train-resnet: prep
	$(PYTHON) run.py --stage dl --dl-models resnet

train-ft-transformer: prep
	$(PYTHON) run.py --stage dl --dl-models ft_transformer

train-tabnet: prep
	$(PYTHON) run.py --stage dl --dl-models tabnet

# Noise & importance
train-noise: prep
	$(PYTHON) run.py --stage noise

train-importance: prep
	$(PYTHON) run.py --stage importance

# All training targets
train-all: train-gbt train-mlp train-mlp-small train-mlp-large train-mlp-deep \
           train-resnet train-ft-transformer train-tabnet \
           train-noise train-importance

# Combine & analyze
combine: train-all
	$(PYTHON) run.py --stage combine

analyze: combine
	$(PYTHON) analysis.py

# ── Convenience targets ───────────────────────────────────────────────

# All stages sequentially
run: install
	$(PYTHON) run.py

# 1 dataset quick test
DS ?= adult
run-quick: install
	$(PYTHON) run.py --datasets $(DS) --folds 3 --gbt catboost --no-plr

# Threshold sweep
run-thresholds: install
	$(PYTHON) run.py --threshold 5
	$(PYTHON) run.py --threshold 10
	$(PYTHON) run.py --threshold 20
	$(PYTHON) run.py --threshold 50

# Analyse all thresholds
analysis-all: install
	$(PYTHON) analysis.py --thresholds 5 10 20 50

# ── Cleanup ───────────────────────────────────────────────────────────

clean:
	rm -rf .venv results __pycache__ mini_example/__pycache__
