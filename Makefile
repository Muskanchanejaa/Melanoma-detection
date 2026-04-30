.PHONY: install train serve test clean

install:
	pip install -r requirements.txt
	pip install pytest black flake8

train:
	python -m src.train

serve:
	docker-compose up --build -d

stop:
	docker-compose down

test:
	pytest tests/ -v

lint:
	black src/ api/ tests/
	flake8 src/ api/ tests/

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete