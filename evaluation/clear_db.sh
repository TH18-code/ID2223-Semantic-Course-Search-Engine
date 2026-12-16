docker compose stop eval_api
rm -f ../sqlite_data/app.db
docker compose up -d eval_api