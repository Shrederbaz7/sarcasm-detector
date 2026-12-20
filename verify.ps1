docker compose up -d
Invoke-RestMethod -Uri http://localhost:1234/health
Invoke-RestMethod -Uri http://localhost:1234/predict -Method Post -ContentType "application/json" -Body '{"text":"Oh great, another meeting that could have been an email"}'
Invoke-RestMethod -Uri http://localhost:1234/predict -Method Post -ContentType "application/json" -Body '{"text":"Scientists discover new species in deep ocean"}'
Invoke-RestMethod -Uri http://localhost:1234/predict -Method Post -ContentType "application/json" -Body '{"text":""}'