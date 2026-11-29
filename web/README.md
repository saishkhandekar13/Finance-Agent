# Finance Agent website

The Next.js frontend is a separate client for the FastAPI service. It does not
connect directly to PostgreSQL or call agent code.

## Run locally

Install the Python dependencies and configure database and agent settings in
the root `.env`. Start the API from the project root on port 8000:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r api\requirements.txt
python -m uvicorn api.main:app --reload --port 8000
```

For an existing `.env`, set `FRONTEND_ORIGIN` to
`http://localhost:3001,http://127.0.0.1:3001` before starting the API.

In another PowerShell terminal:

```powershell
Set-Location .\web
npm ci
npm run dev
```

Copy `web\.env.local.example` to `web\.env.local` if you need to override the
API URL. The default is `http://127.0.0.1:8000`. Open
http://localhost:3001 (not `127.0.0.1` or port 3000).

## Checks

From the project root:

```powershell
python -m pytest tests\test_api.py -q
Set-Location .\web
npm run lint
npm run build
npm run test:e2e
```

The browser tests use the repository's existing evaluation results and mock API
responses; they do not run agents or write to the real document collection.
