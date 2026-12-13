docker build -t ml-trainer .
docker run --rm -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out" ml-trainer