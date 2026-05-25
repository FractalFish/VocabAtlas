# Frontend

React 19 + Three.js frontend for VocabAtlas. Renders the 3D vocabulary space, trajectory paths, and control panels.

## Structure

```
frontend/src/
├── components/     # React components (pipeline steps, 3D scene, controls)
├── constants/      # UI constants
├── hooks/          # Zustand store (all application state)
├── services/       # Axios API client and SSE connections
├── types/          # TypeScript types matching backend Pydantic models
└── utils/          # Helpers
```

## Running

Via Docker (recommended — see root README):

```bash
docker compose --profile cpu up --build
```

Locally:

```bash
npm install
npm run dev       # dev server at http://localhost:5173
npm run build     # production build
npm run lint      # eslint
npm run test:run  # vitest (single run)
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `VITE_API_URL` | `http://backend:8000` | Backend URL (set to `http://localhost:8000` for local dev outside Docker) |
